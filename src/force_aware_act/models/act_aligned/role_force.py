"""Sensor-axis role features and coupled endpoint/interval prediction heads.

Roles name fixed sensor channels, not inferred contact-state labels. Physical
lateral/axial interpretation requires an insertion-aligned measurement frame.
"""
from __future__ import annotations

import torch
from torch import nn

from .high_rate_force import ACTAlignedHighRateForceEncoder


WRENCH_ROLES = (("lateral", 0, 2), ("axial", 2, 3), ("moment", 3, 6))
ROLE_NAMES = tuple(name for name, _, _ in WRENCH_ROLES)


class RoleForceEncoder(nn.Module):
    """Three independent local encoders, shared between history and future.

    [B,I,S,6] -> three [B,I,local_force_dim] -> [B,I,d_model].
    The existing online/posterior Transformers consume the fused interval tokens.
    """

    def __init__(self, config):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role encoding requires six sensor wrench channels")
        self.config = config
        self.branches = nn.ModuleDict({
            name: ACTAlignedHighRateForceEncoder(
                config, input_dim=end-start, output_dim=config.local_force_dim,
                activate_output=True,
            ) for name, start, end in WRENCH_ROLES
        })
        self.fusion = nn.Sequential(
            nn.Linear(3 * config.local_force_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )

    def encode_roles(self, force_intervals, relative_times, sample_padding_mask,
                     interval_padding_mask, *, sample_capacity=None):
        if force_intervals.ndim != 4 or force_intervals.shape[-1] != 6:
            raise ValueError("role force input must have shape [B,I,S,6]")
        return {
            name: self.branches[name](
                force_intervals[..., start:end], relative_times, sample_padding_mask,
                interval_padding_mask, sample_capacity=sample_capacity,
            ) for name, start, end in WRENCH_ROLES
        }

    def forward(self, force_intervals, relative_times, sample_padding_mask,
                interval_padding_mask, *, sample_capacity=None):
        features = self.encode_roles(
            force_intervals, relative_times, sample_padding_mask,
            interval_padding_mask, sample_capacity=sample_capacity,
        )
        tokens = self.fusion(torch.cat(tuple(features.values()), dim=-1))
        # A learned fusion bias must never revive an entirely padded interval.
        return tokens.masked_fill(interval_padding_mask.unsqueeze(-1), 0.0)


class RoleForceHeads(nn.Module):
    """Independent nonlinear role adapters; each feeds both force resolutions."""

    def __init__(self, config):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role prediction requires six sensor wrench channels")
        self.config = config
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(config.d_model, config.local_force_dim), nn.ReLU())
            for name, _, _ in WRENCH_ROLES
        })
        self.endpoint_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, end-start)
            for name, start, end in WRENCH_ROLES
        })
        self.interval_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, config.max_force_samples_per_interval * (end-start))
            for name, start, end in WRENCH_ROLES
        })

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d_model:
            raise ValueError("role head input must have shape [B,K,d_model]")
        endpoints, intervals = [], []
        for name, start, end in WRENCH_ROLES:
            feature = self.adapters[name](hidden)
            endpoints.append(self.endpoint_heads[name](feature))
            intervals.append(self.interval_heads[name](feature).reshape(
                *hidden.shape[:2], self.config.max_force_samples_per_interval, end-start,
            ))
        return {"pred_force": torch.cat(endpoints, dim=-1),
                "pred_force_highrate": torch.cat(intervals, dim=-1)}


class RoleForceHeadsV3(nn.Module):
    """Orthogonal dual-granularity role heads: coarse interval mean + zero-mean residual.

    Every interval k decomposes into:
    - ``pred_force``: steady coarse contact state mean over interval k (shape ``[B, K_f, 6]``)
    - ``pred_force_residual``: zero-mean intra-interval dynamic deviation across nominal
      high-rate slots (shape ``[B, K_f, S_f, 6]``, strictly ``residual.mean(dim=2) == 0``)
    - ``pred_force_highrate``: ``pred_force.unsqueeze(2) + pred_force_residual``
    """

    def __init__(self, config):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role-v3 prediction requires six sensor wrench channels")
        self.config = config
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(config.d_model, config.local_force_dim), nn.GELU())
            for name, _, _ in WRENCH_ROLES
        })
        self.state_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, end - start)
            for name, start, end in WRENCH_ROLES
        })
        self.residual_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, config.max_force_samples_per_interval * (end - start))
            for name, start, end in WRENCH_ROLES
        })

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d_model:
            raise ValueError("role head input must have shape [B,K,d_model]")
        states, residuals, highrates = [], [], []
        slots = self.config.max_force_samples_per_interval
        for name, start, end in WRENCH_ROLES:
            feature = self.adapters[name](hidden)
            state = self.state_heads[name](feature)
            raw_res = self.residual_heads[name](feature).reshape(
                *hidden.shape[:2], slots, end - start,
            )
            residual = raw_res - raw_res.mean(dim=2, keepdim=True)
            highrate = state.unsqueeze(2) + residual
            states.append(state)
            residuals.append(residual)
            highrates.append(highrate)
        return {
            "pred_force": torch.cat(states, dim=-1),
            "pred_force_residual": torch.cat(residuals, dim=-1),
            "pred_force_highrate": torch.cat(highrates, dim=-1),
        }


class RoleForceEncoderV2(nn.Module):
    """Role-preserving local encoder for wrench_roles_v2.

    Each mechanical role runs an independent GELU dilated temporal encoder with
    learnable time-encoding scaling (preventing 1D axial signal swamping).
    Online forward preserves three distinct role token streams ``[B, 3, I, D]``
    rather than collapsing them before Stage 2; Contact posterior mode fuses
    the shared local role features into ``[B, I, D]`` to match action steps.
    """

    def __init__(self, config, *, include_posterior_fusion: bool = True):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role-v2 encoding requires six sensor wrench channels")
        self.config = config
        self.include_posterior_fusion = bool(include_posterior_fusion)
        self.branches = nn.ModuleDict({
            name: ACTAlignedHighRateForceEncoder(
                config,
                input_dim=(3 if (name == "lateral" and config.lateral_magnitude_feature) else end - start),
                output_dim=config.local_force_dim,
                activate_output=True,
                activation="gelu",
                learnable_time_scale=0.25,
            ) for name, start, end in WRENCH_ROLES
        })
        self.role_projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(config.local_force_dim, config.d_model),
                nn.LayerNorm(config.d_model),
            ) for name, _, _ in WRENCH_ROLES
        })
        if self.include_posterior_fusion:
            self.posterior_fusion = nn.Sequential(
                nn.Linear(3 * config.local_force_dim, config.d_model),
                nn.LayerNorm(config.d_model),
            )
        else:
            self.posterior_fusion = None

    def _slice_role_input(self, name: str, start: int, end: int, force_intervals: torch.Tensor,
                          sample_padding_mask: torch.Tensor) -> torch.Tensor:
        raw = force_intervals[..., start:end]
        if name == "lateral" and self.config.lateral_magnitude_feature:
            valid = ~sample_padding_mask.unsqueeze(-1)
            safe_xy = raw.masked_fill(~valid, 0.0)
            magnitude = torch.sqrt(safe_xy.square().sum(dim=-1, keepdim=True) + 1.0e-6)
            magnitude = magnitude.masked_fill(~valid, 0.0)
            # Preserve nonfinite validation on valid slots by passing original values there.
            return torch.cat((torch.where(valid, raw, safe_xy), magnitude), dim=-1)
        return raw

    def encode_local_roles(self, force_intervals, relative_times, sample_padding_mask,
                           interval_padding_mask, *, sample_capacity=None):
        if force_intervals.ndim != 4 or force_intervals.shape[-1] != 6:
            raise ValueError("role-v2 force input must have shape [B,I,S,6]")
        return {
            name: self.branches[name](
                self._slice_role_input(name, start, end, force_intervals, sample_padding_mask),
                relative_times,
                sample_padding_mask,
                interval_padding_mask,
                sample_capacity=sample_capacity,
            ) for name, start, end in WRENCH_ROLES
        }

    def encode_roles(self, force_intervals, relative_times, sample_padding_mask,
                     interval_padding_mask, *, sample_capacity=None):
        local = self.encode_local_roles(
            force_intervals, relative_times, sample_padding_mask,
            interval_padding_mask, sample_capacity=sample_capacity,
        )
        mask = interval_padding_mask.unsqueeze(-1)
        return {
            name: self.role_projections[name](local[name]).masked_fill(mask, 0.0)
            for name in ROLE_NAMES
        }

    def forward(self, force_intervals, relative_times, sample_padding_mask,
                interval_padding_mask, *, sample_capacity=None, output_mode: str = "roles"):
        if output_mode not in {"roles", "posterior"}:
            raise ValueError("output_mode must be 'roles' or 'posterior'")
        local = self.encode_local_roles(
            force_intervals, relative_times, sample_padding_mask,
            interval_padding_mask, sample_capacity=sample_capacity,
        )
        mask = interval_padding_mask.unsqueeze(-1)
        if output_mode == "posterior":
            if self.posterior_fusion is None:
                raise RuntimeError("posterior output_mode requires include_posterior_fusion=True")
            fused = self.posterior_fusion(torch.cat(tuple(local[name] for name in ROLE_NAMES), dim=-1))
            return fused.masked_fill(mask, 0.0)
        projected = [
            self.role_projections[name](local[name]).masked_fill(mask, 0.0)
            for name in ROLE_NAMES
        ]
        # [B, 3, I, d_model]
        return torch.stack(projected, dim=1)


class RoleAdaptiveGate(nn.Module):
    """Per-role scalar phase gate compensating for LayerNorm energy equalization.

    Maps each role feature ``z_F^r`` to a bounded scalar ``gamma_r in (0, 1)``:
    - Visual-force tokens are scaled directly by ``gamma_r`` so unloaded roles
      do not inject spurious visual queries.
    - Force tokens keep a residual floor ``beta_0 + (1 - beta_0) * gamma_r`` so
      unloaded roles remain distinguishable as zero-contact states while active
      contact roles gain prominence.
    """

    def __init__(
        self,
        config,
        *,
        hidden_dim: int | None = None,
        init_bias: float = 1.0,
        residual_floor: float | None = None,
    ):
        super().__init__()
        self.config = config
        self.residual_floor = (
            float(config.role_gate_residual_floor)
            if residual_floor is None
            else float(residual_floor)
        )
        if not 0.0 <= self.residual_floor <= 1.0:
            raise ValueError("residual_floor must be in [0, 1]")
        gate_hidden = min(32, config.d_model) if hidden_dim is None else hidden_dim
        self.gates = nn.ModuleDict()
        for name in ROLE_NAMES:
            fc1 = nn.Linear(config.d_model, gate_hidden)
            fc2 = nn.Linear(gate_hidden, 1)
            nn.init.constant_(fc2.bias, float(init_bias))
            self.gates[name] = nn.Sequential(fc1, nn.GELU(), fc2)

    def compute_gates(self, role_force_features: torch.Tensor) -> torch.Tensor:
        if role_force_features.ndim == 3 and tuple(role_force_features.shape[1:]) == (3, self.config.d_model):
            logits = [
                self.gates[name](role_force_features[:, idx])
                for idx, name in enumerate(ROLE_NAMES)
            ]
            return torch.sigmoid(torch.cat(logits, dim=-1))
        if (
            role_force_features.ndim == 4
            and role_force_features.shape[1] == 3
            and role_force_features.shape[-1] == self.config.d_model
        ):
            logits = [
                self.gates[name](role_force_features[:, idx]).squeeze(-1)
                for idx, name in enumerate(ROLE_NAMES)
            ]
            return torch.sigmoid(torch.stack(logits, dim=1))
        raise ValueError(
            f"role_force_features must have shape [B, 3, {self.config.d_model}] "
            f"or [B, 3, I, {self.config.d_model}]"
        )

    def gate_tokens(self, role_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale a single role feature tensor [B, 3, D] or [B, 3, I, D] with residual floor."""
        gates = self.compute_gates(role_features)
        scale = self.residual_floor + (1.0 - self.residual_floor) * gates.unsqueeze(-1)
        return scale * role_features, gates

    def forward(
        self,
        role_force_features: torch.Tensor,
        role_force_vision_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if role_force_vision_features.shape != role_force_features.shape:
            raise ValueError("role_force_vision_features must match role_force_features shape")
        gates = self.compute_gates(role_force_features)
        gate_scale = gates.unsqueeze(-1)
        force_scale = self.residual_floor + (1.0 - self.residual_floor) * gate_scale
        gated_force = force_scale * role_force_features
        gated_vision = gate_scale * role_force_vision_features
        return gated_force, gated_vision, gates


class RoleForceHeadsV2(nn.Module):
    """Independent nonlinear GELU role adapters for endpoint and high-rate force."""

    def __init__(self, config):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role-v2 prediction requires six sensor wrench channels")
        self.config = config
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(config.d_model, config.local_force_dim), nn.GELU())
            for name, _, _ in WRENCH_ROLES
        })
        self.endpoint_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, end - start)
            for name, start, end in WRENCH_ROLES
        })
        self.interval_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, config.max_force_samples_per_interval * (end - start))
            for name, start, end in WRENCH_ROLES
        })

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d_model:
            raise ValueError("role head input must have shape [B,K,d_model]")
        endpoints, intervals = [], []
        for name, start, end in WRENCH_ROLES:
            feature = self.adapters[name](hidden)
            endpoints.append(self.endpoint_heads[name](feature))
            intervals.append(self.interval_heads[name](feature).reshape(
                *hidden.shape[:2], self.config.max_force_samples_per_interval, end - start,
            ))
        return {"pred_force": torch.cat(endpoints, dim=-1),
                "pred_force_highrate": torch.cat(intervals, dim=-1)}


class RoleForceHeadsV3(nn.Module):
    """Orthogonal dual-granularity role heads: coarse interval mean + zero-mean residual.

    Every interval k decomposes into:
    - ``pred_force``: steady coarse contact state mean over interval k (shape ``[B, K_f, 6]``)
    - ``pred_force_residual``: zero-mean intra-interval dynamic deviation across nominal
      high-rate slots (shape ``[B, K_f, S_f, 6]``, strictly ``residual.mean(dim=2) == 0``)
    - ``pred_force_highrate``: ``pred_force.unsqueeze(2) + pred_force_residual``
    """

    def __init__(self, config):
        super().__init__()
        if config.force_dim != 6:
            raise ValueError("role-v3 prediction requires six sensor wrench channels")
        self.config = config
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(config.d_model, config.local_force_dim), nn.GELU())
            for name, _, _ in WRENCH_ROLES
        })
        self.state_heads = nn.ModuleDict({
            name: nn.Linear(config.local_force_dim, end - start)
            for name, start, end in WRENCH_ROLES
        })
        self.delta_baseline = bool(getattr(config, "force_delta_baseline", False))
        if self.delta_baseline:
            # Start exactly at the hold baseline: prediction = last observed wrench + 0.
            for head in self.state_heads.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        self.coarse_only = bool(getattr(config, "coarse_only_force", False))
        if not self.coarse_only:
            self.residual_heads = nn.ModuleDict({
                name: nn.Linear(config.local_force_dim, config.max_force_samples_per_interval * (end - start))
                for name, start, end in WRENCH_ROLES
            })

    def forward(self, hidden, force_last=None):
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d_model:
            raise ValueError("role head input must have shape [B,K,d_model]")
        if self.delta_baseline:
            if force_last is None or force_last.shape != (hidden.shape[0], self.config.force_dim):
                raise ValueError("force_delta_baseline requires force_last with shape [B, force_dim]")
        states, residuals, highrates = [], [], []
        slots = self.config.max_force_samples_per_interval
        for name, start, end in WRENCH_ROLES:
            feature = self.adapters[name](hidden)
            state = self.state_heads[name](feature)
            if self.delta_baseline:
                state = state + force_last[:, None, start:end]
            if self.coarse_only:
                # No fine-grained head: residual is exactly zero, highrate is piecewise-constant.
                residual = state.new_zeros(*hidden.shape[:2], slots, end - start)
                states.append(state)
                residuals.append(residual)
                highrates.append(state.unsqueeze(2) + residual)
                continue
            raw_res = self.residual_heads[name](feature).reshape(
                *hidden.shape[:2], slots, end - start,
            )
            residual = raw_res - raw_res.mean(dim=2, keepdim=True)
            highrate = state.unsqueeze(2) + residual
            states.append(state)
            residuals.append(residual)
            highrates.append(highrate)
        return {
            "pred_force": torch.cat(states, dim=-1),
            "pred_force_residual": torch.cat(residuals, dim=-1),
            "pred_force_highrate": torch.cat(highrates, dim=-1),
        }
