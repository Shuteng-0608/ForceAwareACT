"""Stage-3 offline loaded-anchor counterfactual and force-sensitivity audit.

Strictly causal: evaluates deployment-mode predictions under the observed causal
online force history versus physical-zero force history (normalized with the
checkpoint's exact training statistics, keeping images, qpos, timestamps, and
validity masks unchanged). Future actions and future forces never enter
inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Iterable

import numpy as np
import torch

from .training import deployment_predictions
from .wrench_metrics import last_observed_wrench


COUNTERFACTUAL_AUDIT_VERSION = "real_robot_loaded_counterfactual_audit_v1"


@dataclass(frozen=True)
class CounterfactualGuardrailConfig:
    """Acceptance criteria for Stage-3 offline loaded-anchor verification."""

    loaded_force_threshold_n: float = 1.5
    free_force_threshold_n: float = 0.5
    min_counterfactual_gain_rad: float = 0.0
    min_loaded_win_rate: float = 0.50
    min_loaded_response_l1_rad: float = 0.0005
    compute_jacobian: bool = False
    jacobian_max_windows: int = 64
    jacobian_probes: int = 4
    jacobian_seed: int = 0

    def __post_init__(self):
        for name in ("loaded_force_threshold_n", "free_force_threshold_n", "min_loaded_response_l1_rad"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite nonnegative")
        if self.free_force_threshold_n > self.loaded_force_threshold_n:
            raise ValueError("free_force_threshold_n must not exceed loaded_force_threshold_n")
        if (isinstance(self.min_counterfactual_gain_rad, bool)
                or not isinstance(self.min_counterfactual_gain_rad, (int, float))
                or not math.isfinite(self.min_counterfactual_gain_rad)):
            raise ValueError("min_counterfactual_gain_rad must be finite")
        if (isinstance(self.min_loaded_win_rate, bool)
                or not isinstance(self.min_loaded_win_rate, (int, float))
                or not 0.0 <= self.min_loaded_win_rate <= 1.0):
            raise ValueError("min_loaded_win_rate must be in [0, 1]")
        if type(self.jacobian_max_windows) is not int or self.jacobian_max_windows <= 0:
            raise ValueError("jacobian_max_windows must be a positive integer")
        if type(self.jacobian_probes) is not int or self.jacobian_probes <= 0:
            raise ValueError("jacobian_probes must be a positive integer")
        if type(self.jacobian_seed) is not int:
            raise ValueError("jacobian_seed must be an integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def physical_zero_online_force(batch, normalization) -> torch.Tensor:
    """Replace valid causal online force entries with normalized physical zero.

    Symmetric deadbands map physical zero to physical zero, so normalized
    physical zero is always ``-force_mean / force_std`` on valid samples while
    padded entries remain zero under the identical padding masks.
    """
    dim = batch.online_force_intervals.shape[-1]
    zero_norm = normalization.normalize_force(
        torch.zeros(dim, device=batch.online_force_intervals.device, dtype=batch.online_force_intervals.dtype)
    )
    zero_online = zero_norm.view(1, 1, 1, dim).expand_as(batch.online_force_intervals).clone()
    zero_online[batch.online_force_sample_padding_mask] = 0.0
    return zero_online


def causal_last_force_norm_n(batch, normalization) -> torch.Tensor:
    """Causal L2 norm of the latest valid physical force vector (first 3 axes, N)."""
    hold = last_observed_wrench(batch)
    f_std = hold.new_tensor(normalization.force_std[:3])
    f_mean = hold.new_tensor(normalization.force_mean[:3])
    phys_force = hold[..., :3] * f_std + f_mean
    return torch.linalg.vector_norm(phys_force, dim=-1)


def _hutchinson_force_jacobian_fro(
    kind: str,
    model,
    batch,
    *,
    contact_latent_mode: str,
    num_probes: int,
    generator: torch.Generator,
) -> float:
    """Estimate Frobenius norm ||d pred_action / d online_force_intervals||_F per window."""
    if kind == "act":
        raise ValueError("ACT has no online force input")
    online = batch.online_force_intervals.detach().clone().requires_grad_(True)
    probe_batch = replace(batch, online_force_intervals=online)
    with torch.enable_grad():
        if kind == "contact":
            outputs = model(
                probe_batch.images,
                probe_batch.qpos,
                probe_batch.online_force_intervals,
                probe_batch.online_force_relative_time,
                probe_batch.online_force_sample_padding_mask,
                probe_batch.online_force_interval_padding_mask,
                contact_latent_mode="prior" if contact_latent_mode == "prior_mean" else "zero",
                deterministic_prior=True,
            )
        else:
            outputs = model(
                probe_batch.images,
                probe_batch.qpos,
                probe_batch.online_force_intervals,
                probe_batch.online_force_relative_time,
                probe_batch.online_force_sample_padding_mask,
                probe_batch.online_force_interval_padding_mask,
            )
        pred_action = outputs["pred_action"]
        valid_mask = (~probe_batch.action_padding_mask).unsqueeze(-1).to(pred_action.dtype)
        valid_force_mask = (~probe_batch.online_force_sample_padding_mask).unsqueeze(-1).to(online.dtype)
        sq_est = torch.zeros(pred_action.shape[0], device=pred_action.device, dtype=torch.float64)
        for p in range(num_probes):
            rademacher = torch.randint(
                0, 2, pred_action.shape, generator=generator, device=pred_action.device, dtype=torch.int64
            ).to(pred_action.dtype) * 2.0 - 1.0
            scalar = (pred_action * valid_mask * rademacher).sum()
            grad = torch.autograd.grad(scalar, online, retain_graph=(p + 1 < num_probes))[0]
            grad_valid = grad * valid_force_mask
            sq_est += grad_valid.double().square().flatten(1).sum(dim=1)
        fro_per_window = (sq_est / float(num_probes)).clamp_min(0.0).sqrt()
        return float(fro_per_window.mean().item())


def evaluate_guardrail(metrics: dict[str, Any], config: CounterfactualGuardrailConfig) -> dict[str, Any]:
    """Apply Stage-3 acceptance checks to counterfactual audit summary metrics."""
    reasons: list[str] = []
    loaded_windows = int(metrics.get("loaded_windows", 0))
    if loaded_windows <= 0:
        reasons.append("no_loaded_validation_windows")
        return {"passed": False, "reasons": reasons}
    gain = metrics.get("loaded_counterfactual_gain_rad")
    win_rate = metrics.get("loaded_win_rate")
    resp = metrics.get("loaded_response_l1_rad")
    if gain is None or gain <= config.min_counterfactual_gain_rad:
        reasons.append(f"counterfactual_gain_below_threshold({gain})")
    if win_rate is None or win_rate < config.min_loaded_win_rate:
        reasons.append(f"loaded_win_rate_below_threshold({win_rate})")
    if resp is None or resp < config.min_loaded_response_l1_rad:
        reasons.append(f"loaded_response_below_threshold({resp})")
    return {"passed": not reasons, "reasons": reasons}


@torch.no_grad()
def audit_models_counterfactual(
    models_by_key: dict[str, tuple[str, torch.nn.Module]],
    batches: Iterable,
    normalization,
    device,
    *,
    contact_latent_mode: str = "zero",
    guardrail: CounterfactualGuardrailConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Run causal real-vs-zero counterfactual audit across multiple models in a single data pass."""
    if not models_by_key:
        return {}
    for key, (kind, _) in models_by_key.items():
        if kind == "act":
            raise ValueError(f"counterfactual force audit requires a force-aware model (got act for {key})")
    cfg = guardrail or CounterfactualGuardrailConfig()
    prev_modes = {key: model.training for key, (_, model) in models_by_key.items()}
    for _, model in models_by_key.values():
        model.eval()

    horizon_slots = (9, 49, 99)
    stats_by_key = {}
    for key in models_by_key:
        jac_gen = torch.Generator(device=torch.device(device))
        jac_gen.manual_seed(cfg.jacobian_seed)
        stats_by_key[key] = {
            "total_windows": 0,
            "loaded_windows": 0,
            "free_windows": 0,
            "sums": {
                "global_real": 0.0, "global_zero": 0.0,
                "loaded_real": 0.0, "loaded_zero": 0.0,
                "loaded_resp_l1": 0.0, "loaded_resp_l2_sq": 0.0,
                "free_real": 0.0, "free_zero": 0.0, "free_resp_l1": 0.0,
            },
            "counts": {"global": 0, "loaded": 0, "free": 0},
            "horizon_sums": {slot: 0.0 for slot in horizon_slots},
            "horizon_counts": {slot: 0 for slot in horizon_slots},
            "loaded_wins": 0,
            "jacobian_values": [],
            "jacobian_window_weights": [],
            "jacobian_seen": 0,
            "jac_gen": jac_gen,
        }

    action_std_cache = None
    try:
        for batch in batches:
            batch = batch.to(device)
            if action_std_cache is None:
                action_std_cache = batch.action_chunk.new_tensor(normalization.action_std)
            force_norm_n = causal_last_force_norm_n(batch, normalization)
            is_loaded = force_norm_n >= cfg.loaded_force_threshold_n
            is_free = force_norm_n < cfg.free_force_threshold_n
            has_loaded = bool(is_loaded.any())
            has_free = bool(is_free.any())
            loaded_idx_list = torch.nonzero(is_loaded, as_tuple=False).flatten().tolist() if has_loaded else []
            loaded_indices_t = torch.nonzero(is_loaded, as_tuple=False).flatten() if has_loaded else None

            zero_online = physical_zero_online_force(batch, normalization)
            zero_batch = replace(batch, online_force_intervals=zero_online)
            valid = ~batch.action_padding_mask
            loaded_mask = (valid & is_loaded[:, None]) if has_loaded else None
            free_mask = (valid & is_free[:, None]) if has_free else None

            for key, (kind, model) in models_by_key.items():
                st = stats_by_key[key]
                pred_real = deployment_predictions(kind, model, batch, contact_latent_mode=contact_latent_mode)["pred_action"]
                pred_zero = deployment_predictions(kind, model, zero_batch, contact_latent_mode=contact_latent_mode)["pred_action"]
                err_real = ((pred_real - batch.action_chunk) * action_std_cache).abs()
                err_zero = ((pred_zero - batch.action_chunk) * action_std_cache).abs()
                diff = ((pred_real - pred_zero) * action_std_cache).abs()
                if not (torch.isfinite(err_real[valid]).all() and torch.isfinite(err_zero[valid]).all()):
                    raise FloatingPointError(f"non-finite counterfactual predictions for {key}")

                st["total_windows"] += batch.batch_size
                st["sums"]["global_real"] += float(err_real[valid].double().sum())
                st["sums"]["global_zero"] += float(err_zero[valid].double().sum())
                st["counts"]["global"] += int(err_real[valid].numel())

                if has_loaded and loaded_mask is not None:
                    st["loaded_windows"] += len(loaded_idx_list)
                    st["sums"]["loaded_real"] += float(err_real[loaded_mask].double().sum())
                    st["sums"]["loaded_zero"] += float(err_zero[loaded_mask].double().sum())
                    st["sums"]["loaded_resp_l1"] += float(diff[loaded_mask].double().sum())
                    st["sums"]["loaded_resp_l2_sq"] += float(diff[loaded_mask].double().square().sum())
                    st["counts"]["loaded"] += int(err_real[loaded_mask].numel())

                    for b_idx in loaded_idx_list:
                        w_valid = valid[b_idx]
                        if bool(w_valid.any()):
                            if float(err_real[b_idx][w_valid].double().mean()) < float(err_zero[b_idx][w_valid].double().mean()):
                                st["loaded_wins"] += 1

                    for slot in horizon_slots:
                        if slot < diff.shape[1]:
                            slot_mask = valid[:, slot] & is_loaded
                            if bool(slot_mask.any()):
                                vals = diff[:, slot][slot_mask]
                                st["horizon_sums"][slot] += float(vals.double().sum())
                                st["horizon_counts"][slot] += int(vals.numel())

                    if cfg.compute_jacobian and st["jacobian_seen"] < cfg.jacobian_max_windows and loaded_indices_t is not None:
                        take = min(len(loaded_indices_t), cfg.jacobian_max_windows - st["jacobian_seen"])
                        sub_idx = loaded_indices_t[:take]
                        sub_batch = replace(
                            batch,
                            images=batch.images[sub_idx],
                            qpos=batch.qpos[sub_idx],
                            action_chunk=batch.action_chunk[sub_idx],
                            action_padding_mask=batch.action_padding_mask[sub_idx],
                            online_force_intervals=batch.online_force_intervals[sub_idx],
                            online_force_relative_time=batch.online_force_relative_time[sub_idx],
                            online_force_sample_padding_mask=batch.online_force_sample_padding_mask[sub_idx],
                            online_force_interval_padding_mask=batch.online_force_interval_padding_mask[sub_idx],
                        )
                        jac_val = _hutchinson_force_jacobian_fro(
                            kind,
                            model,
                            sub_batch,
                            contact_latent_mode=contact_latent_mode,
                            num_probes=cfg.jacobian_probes,
                            generator=st["jac_gen"],
                        )
                        st["jacobian_values"].append(jac_val)
                        st["jacobian_window_weights"].append(int(take))
                        st["jacobian_seen"] += int(take)

                if has_free and free_mask is not None:
                    st["free_windows"] += int(is_free.sum().item())
                    st["sums"]["free_real"] += float(err_real[free_mask].double().sum())
                    st["sums"]["free_zero"] += float(err_zero[free_mask].double().sum())
                    st["sums"]["free_resp_l1"] += float(diff[free_mask].double().sum())
                    st["counts"]["free"] += int(err_real[free_mask].numel())
    finally:
        for key, (_, model) in models_by_key.items():
            model.train(prev_modes[key])

    results: dict[str, dict[str, Any]] = {}
    for key, st in stats_by_key.items():
        sums, counts = st["sums"], st["counts"]
        loaded_real_mae = sums["loaded_real"] / counts["loaded"] if counts["loaded"] else None
        loaded_zero_mae = sums["loaded_zero"] / counts["loaded"] if counts["loaded"] else None
        loaded_gain = (loaded_zero_mae - loaded_real_mae) if (loaded_real_mae is not None and loaded_zero_mae is not None) else None
        res: dict[str, Any] = {
            "version": COUNTERFACTUAL_AUDIT_VERSION,
            "contact_latent_mode": contact_latent_mode,
            "guardrail_config": cfg.to_dict(),
            "total_windows": st["total_windows"],
            "loaded_windows": st["loaded_windows"],
            "free_windows": st["free_windows"],
            "global_action_mae_real_rad": sums["global_real"] / counts["global"] if counts["global"] else None,
            "global_action_mae_zero_rad": sums["global_zero"] / counts["global"] if counts["global"] else None,
            "loaded_action_mae_real_rad": loaded_real_mae,
            "loaded_action_mae_zero_rad": loaded_zero_mae,
            "loaded_counterfactual_gain_rad": loaded_gain,
            "loaded_win_rate": (st["loaded_wins"] / st["loaded_windows"]) if st["loaded_windows"] else None,
            "loaded_response_l1_rad": sums["loaded_resp_l1"] / counts["loaded"] if counts["loaded"] else None,
            "loaded_response_rms_rad": math.sqrt(sums["loaded_resp_l2_sq"] / counts["loaded"]) if counts["loaded"] else None,
            "loaded_response_horizon_l1_rad": {
                f"step_{slot + 1}": (st["horizon_sums"][slot] / st["horizon_counts"][slot] if st["horizon_counts"][slot] else None)
                for slot in horizon_slots
            },
            "free_action_mae_real_rad": sums["free_real"] / counts["free"] if counts["free"] else None,
            "free_action_mae_zero_rad": sums["free_zero"] / counts["free"] if counts["free"] else None,
            "free_response_l1_rad": sums["free_resp_l1"] / counts["free"] if counts["free"] else None,
        }
        if cfg.compute_jacobian:
            total_w = sum(st["jacobian_window_weights"])
            res["jacobian_loaded_windows"] = total_w
            res["jacobian_action_wrt_force_fro"] = (
                float(np.average(st["jacobian_values"], weights=st["jacobian_window_weights"])) if total_w > 0 else None
            )
        res["guardrail"] = evaluate_guardrail(res, cfg)
        results[key] = res
    return results


@torch.no_grad()
def audit_model_counterfactual(
    kind: str,
    model,
    batches: Iterable,
    normalization,
    device,
    *,
    contact_latent_mode: str = "zero",
    guardrail: CounterfactualGuardrailConfig | None = None,
) -> dict[str, Any]:
    """Run causal real-vs-zero force counterfactual evaluation for a single model."""
    return audit_models_counterfactual(
        {"single": (kind, model)},
        batches,
        normalization,
        device,
        contact_latent_mode=contact_latent_mode,
        guardrail=guardrail,
    )["single"]
