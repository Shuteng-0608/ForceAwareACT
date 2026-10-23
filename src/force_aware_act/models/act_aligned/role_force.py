"""Sensor-axis role features and coupled endpoint/interval prediction heads.

Roles name fixed sensor channels, not inferred contact-state labels. Physical
lateral/axial interpretation requires an insertion-aligned measurement frame.
"""
from __future__ import annotations

import torch
from torch import nn

from .high_rate_force import ACTAlignedHighRateForceEncoder


WRENCH_ROLES = (("lateral", 0, 2), ("axial", 2, 3), ("moment", 3, 6))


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
