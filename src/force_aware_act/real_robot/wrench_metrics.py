"""Measured sensor force diagnostics with explicit channel selection and SI units."""

import math

import numpy as np
import torch

from force_aware_act.act_aligned_training.high_rate_losses import (
    masked_optional_l1_loss, masked_interval_balanced_high_rate_l1_loss,
    role_weighted_temporal_diff_l1_loss,
)


@torch.no_grad()
def training_components(outputs, batch, *, include_roles=False):
    """Use exactly the existing reductions; these detached values only add logging."""
    result = {}
    groups = (("force", slice(0, 3)), ("moment", slice(3, 6)))
    if include_roles:
        groups += (("lateral_force", slice(0, 2)), ("axial_force", slice(2, 3)))
    has_dual_gran = "pred_force_residual" in outputs
    if has_dual_gran:
        valid = ~batch.future_force_sample_padding_mask
        valid_f = valid.unsqueeze(-1).to(dtype=batch.future_force_intervals.dtype)
        counts = valid_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        interval_mean = (
            batch.future_force_intervals.masked_fill(~valid.unsqueeze(-1), 0.0) * valid_f
        ).sum(dim=2, keepdim=True) / counts
        target_residual = (batch.future_force_intervals - interval_mean).masked_fill(
            ~valid.unsqueeze(-1), 0.0
        )
    for label, section in groups:
        result[f"loss_{label}_xyz"] = masked_optional_l1_loss(
            outputs["pred_force"][..., section], batch.future_force_target[..., section],
            batch.force_target_padding_mask, name=label)
        result[f"loss_{label}_highrate_xyz"] = masked_interval_balanced_high_rate_l1_loss(
            outputs["pred_force_highrate"][..., section], batch.future_force_intervals[..., section],
            batch.future_force_sample_padding_mask, batch.future_force_interval_padding_mask, name=label)
        if has_dual_gran:
            result[f"loss_{label}_residual_xyz"] = masked_interval_balanced_high_rate_l1_loss(
                outputs["pred_force_residual"][..., section], target_residual[..., section],
                batch.future_force_sample_padding_mask, batch.future_force_interval_padding_mask,
                name=f"{label}_residual")
            result[f"loss_{label}_diff_xyz"] = role_weighted_temporal_diff_l1_loss(
                outputs["pred_force_highrate"][..., section], batch.future_force_intervals[..., section],
                batch.future_force_sample_padding_mask, role_weights=None, name=f"{label}_diff")
    return result


def last_observed_wrench(batch):
    values = batch.online_force_intervals.flatten(1, 2)
    valid = ~batch.online_force_sample_padding_mask.flatten(1, 2)
    positions = torch.arange(values.shape[1], device=values.device).expand(valid.shape)
    last = positions.masked_fill(~valid, -1).amax(1)
    if bool((last < 0).any()):
        raise ValueError("wrench hold baseline requires a valid causal observation")
    return values[torch.arange(len(values), device=values.device), last]


def _summarize(sums):
    result = {}
    for key, (total, count) in sums.items():
        result[key] = float(total.sum() / (count * len(total))) if count else None
        result[key + "_valid_scalars"] = count * len(total)
        result[key + "_per_axis"] = (total / count).tolist() if count else None
    return result


@torch.no_grad()
def evaluate_sensor_force(kind, model, batches, normalization, device, *, force_representation,
                          detailed=False, force_evaluation_steps=None, contact_latent_mode="zero",
                          contact_force_threshold_n=None):
    from .training import deployment_predictions
    dimension = {"end_effector_wrench6": 6, "end_effector_force3": 3}[force_representation]
    if len(normalization.force_std) != dimension:
        raise ValueError("sensor representation and normalization dimensions disagree")
    groups = (("force", slice(0, 3), "n"),)
    if dimension == 6:
        groups += (("moment", slice(3, 6), "nm"),)
    from force_aware_act.models.act_aligned.config import ROLE_FORCE_ARCHITECTURE_VERSIONS
    if getattr(model.config, "architecture_version", None) in ROLE_FORCE_ARCHITECTURE_VERSIONS:
        groups += (("lateral_force", slice(0, 2), "n"), ("axial_force", slice(2, 3), "n"))
    if contact_force_threshold_n is not None:
        if (isinstance(contact_force_threshold_n, bool)
                or not isinstance(contact_force_threshold_n, (int, float))
                or not math.isfinite(contact_force_threshold_n)
                or contact_force_threshold_n <= 0):
            raise ValueError("contact_force_threshold_n must be a finite positive number")
    sums = {}
    windows = 0
    gate_sum = None
    gate_windows = 0
    contact_windows = 0
    free_windows = 0

    def add(key, prediction, target, padding, std):
        error = ((prediction - target) * prediction.new_tensor(std)).abs()[~padding]
        if not torch.isfinite(error).all():
            raise FloatingPointError("nonfinite unmasked wrench evaluation: " + key)
        total = error.double().sum(0).cpu().numpy()
        previous, count = sums.get(key, (np.zeros_like(total), 0))
        sums[key] = (previous + total, count + len(error))

    previous = model.training
    model.eval()
    try:
        for batch in batches:
            batch = batch.to(device)
            outputs = deployment_predictions(kind, model, batch, contact_latent_mode=contact_latent_mode)
            windows += batch.batch_size
            if "role_gates" in outputs:
                batch_gate_sum = outputs["role_gates"].detach().double().sum(dim=0).cpu().numpy()
                gate_sum = batch_gate_sum if gate_sum is None else gate_sum + batch_gate_sum
                gate_windows += batch.batch_size
            add("action_mae_rad", outputs["pred_action"], batch.action_chunk,
                batch.action_padding_mask, normalization.action_std)
            current = batch.qpos * batch.qpos.new_tensor(normalization.qpos_std) + batch.qpos.new_tensor(normalization.qpos_mean)
            hold_q = (current - current.new_tensor(normalization.action_mean)) / current.new_tensor(normalization.action_std)
            add("hold_current_qpos_mae_rad", hold_q[:, None].expand_as(batch.action_chunk), batch.action_chunk,
                batch.action_padding_mask, normalization.action_std)
            if detailed:
                for prefix in (10, 50, 100):
                    add(f"action_prefix{prefix}_mae_rad", outputs["pred_action"][:, :prefix],
                        batch.action_chunk[:, :prefix], batch.action_padding_mask[:, :prefix],
                        normalization.action_std)
                for slot in (0, 10, 19, 50, 99):
                    if slot < batch.action_chunk.shape[1]:
                        add(f"action_step{slot}_mae_rad", outputs["pred_action"][:, slot:slot+1],
                            batch.action_chunk[:, slot:slot+1], batch.action_padding_mask[:, slot:slot+1], normalization.action_std)
            if kind == "act":
                continue
            hold = last_observed_wrench(batch)
            if contact_force_threshold_n is not None:
                phys_force = (
                    hold[..., :3] * hold.new_tensor(normalization.force_std[:3])
                    + hold.new_tensor(normalization.force_mean[:3])
                )
                force_norm_n = torch.linalg.vector_norm(phys_force, dim=-1)
                is_contact = force_norm_n >= float(contact_force_threshold_n)
                contact_windows += int(is_contact.sum().item())
                free_windows += int((~is_contact).sum().item())
                add("action_contact_mae_rad", outputs["pred_action"], batch.action_chunk,
                    batch.action_padding_mask | (~is_contact)[:, None], normalization.action_std)
                add("action_free_mae_rad", outputs["pred_action"], batch.action_chunk,
                    batch.action_padding_mask | is_contact[:, None], normalization.action_std)
            count = force_evaluation_steps or model.config.force_prediction_len
            has_dual_gran = "pred_force_residual" in outputs
            coarse_suffix = "_state" if has_dual_gran else "_endpoint"
            pairs = [
                ("", outputs["pred_force_highrate"], batch.future_force_intervals, batch.future_force_sample_padding_mask),
                (coarse_suffix, outputs["pred_force"], batch.future_force_target, batch.force_target_padding_mask),
            ]
            if has_dual_gran:
                fut_sliced = batch.future_force_intervals[:, :count]
                mask_sliced = batch.future_force_sample_padding_mask[:, :count]
                valid = ~mask_sliced
                valid_f = valid.unsqueeze(-1).to(dtype=fut_sliced.dtype)
                counts = valid_f.sum(dim=2, keepdim=True).clamp_min(1.0)
                fut_mean = (fut_sliced.masked_fill(~valid.unsqueeze(-1), 0.0) * valid_f).sum(dim=2, keepdim=True) / counts
                res_target = (fut_sliced - fut_mean).masked_fill(~valid.unsqueeze(-1), 0.0)
                pairs.append(("_residual", outputs["pred_force_residual"], res_target, mask_sliced))

                pred_hr = outputs["pred_force_highrate"][:, :count]
                pred_flat = pred_hr.reshape(pred_hr.shape[0], -1, dimension)
                targ_flat = fut_sliced.reshape(fut_sliced.shape[0], -1, dimension)
                mask_flat = mask_sliced.reshape(mask_sliced.shape[0], -1)
                if pred_flat.shape[1] >= 2:
                    diff_pred = pred_flat[:, 1:] - pred_flat[:, :-1]
                    diff_targ = targ_flat[:, 1:] - targ_flat[:, :-1]
                    diff_mask = mask_flat[:, :-1] | mask_flat[:, 1:]
                    diff_hold = torch.zeros_like(diff_pred)
                    if dimension == 6:
                        add("wrench_diff_normalized_mae", diff_pred, diff_targ, diff_mask, [1.] * 6)
                    for label, section, unit in groups:
                        std = normalization.force_std[section]
                        add(f"{label}_diff_mae_{unit}", diff_pred[..., section], diff_targ[..., section], diff_mask, std)
                        add(f"{label}_hold_diff_mae_{unit}", diff_hold[..., section], diff_targ[..., section], diff_mask, std)
                        add(f"{label}_diff_normalized_mae", diff_pred[..., section], diff_targ[..., section], diff_mask, [1.] * len(std))

            for suffix, prediction, target, padding in pairs:
                prediction, target, padding = prediction[:, :count], target[:, :count], padding[:, :count]
                if prediction.shape != target.shape:
                    raise ValueError("wrench predictions and labels disagree")
                if suffix == "_residual":
                    hold_target = torch.zeros_like(target)
                else:
                    hold_target = hold.view(len(hold), *([1] * (target.ndim - 2)), dimension).expand_as(target)
                if dimension == 6:
                    add(f"wrench{suffix}_normalized_mae", prediction, target, padding, [1.] * 6)
                for label, section, unit in groups:
                    std = normalization.force_std[section]
                    add(f"{label}{suffix}_mae_{unit}", prediction[..., section], target[..., section], padding, std)
                    add(f"{label}_hold{suffix}_mae_{unit}", hold_target[..., section], target[..., section], padding, std)
                    add(f"{label}{suffix}_normalized_mae", prediction[..., section], target[..., section], padding, [1.] * len(std))
    finally:
        model.train(previous)
    result = {"windows": windows, "force_representation": force_representation,
              "force_component_units": (["N"] * 3 + ["N*m"] * 3)[:dimension], **_summarize(sums)}
    # Keep the action count key shared with legacy evaluation consumers.
    result["action_valid_scalars"] = result["action_mae_rad_valid_scalars"]
    if kind != "act":
        result.update(force_evaluation_steps=count, force_evaluation_duration_s=count * getattr(
            model.config, "future_force_interval_s", 1.0 / model.config.policy_sample_rate_hz))
        if contact_force_threshold_n is not None:
            result.update(contact_windows=contact_windows, free_windows=free_windows,
                          contact_force_threshold_n=float(contact_force_threshold_n))
    if gate_sum is not None and gate_windows > 0:
        from force_aware_act.models.act_aligned.role_force import ROLE_NAMES
        for idx, role_name in enumerate(ROLE_NAMES):
            result[f"role_gate_{role_name}_mean"] = float(gate_sum[idx] / gate_windows)
    return result


def evaluate_wrench6(kind, model, batches, normalization, device, *, detailed=False, force_evaluation_steps=None,
                    contact_latent_mode="zero"):
    """Compatibility entry point for existing six-axis evaluations."""
    return evaluate_sensor_force(kind, model, batches, normalization, device,
                                 force_representation="end_effector_wrench6", detailed=detailed,
                                 force_evaluation_steps=force_evaluation_steps, contact_latent_mode=contact_latent_mode)


def aggregate_sensor_force_metrics(per_episode):
    rows = list(per_episode.values())
    representation = rows[0].get("force_representation")
    if representation not in {"end_effector_wrench6", "end_effector_force3"} or any(
            r.get("force_representation") != representation for r in rows):
        raise ValueError("mixed force representations in episode evaluation")
    result = {"windows": sum(r["windows"] for r in rows), "per_episode": per_episode,
              "force_representation": representation, "force_component_units": rows[0]["force_component_units"]}
    keys = [key for key in rows[0] if key + "_valid_scalars" in rows[0]]
    for key in keys:
        counts = [r[key + "_valid_scalars"] for r in rows]
        total = sum(counts)
        result[key + "_valid_scalars"] = total
        result[key] = sum(r[key] * c for r, c in zip(rows, counts) if c) / total if total else None
        values = [r[key] for r in rows if r[key] is not None]
        result["episode_macro_" + key] = sum(values) / len(values) if values else None
        valid = [(r[key + "_per_axis"], c) for r, c in zip(rows, counts) if c]
        result[key + "_per_axis"] = (sum(np.asarray(v) * c for v, c in valid) / total).tolist() if total else None
    result["action_valid_scalars"] = result["action_mae_rad_valid_scalars"]
    for key in ("force_evaluation_steps", "force_evaluation_duration_s"):
        if key in rows[0]:
            if any(r.get(key) != rows[0][key] for r in rows):
                raise ValueError("episodes must use the same force evaluation horizon")
            result[key] = rows[0][key]
    for role_name in ("lateral", "axial", "moment"):
        gate_key = f"role_gate_{role_name}_mean"
        if all(gate_key in r for r in rows):
            total_windows = sum(r["windows"] for r in rows)
            result[gate_key] = (
                sum(r[gate_key] * r["windows"] for r in rows) / total_windows
                if total_windows else None
            )
            result["episode_macro_" + gate_key] = sum(r[gate_key] for r in rows) / len(rows)
    if "contact_windows" in rows[0]:
        if any("contact_windows" not in r or "free_windows" not in r for r in rows):
            raise ValueError("episodes disagree on phase-split action metrics")
        if any(r.get("contact_force_threshold_n") != rows[0].get("contact_force_threshold_n") for r in rows):
            raise ValueError("episodes must use the same contact force threshold")
        result["contact_windows"] = sum(int(r["contact_windows"]) for r in rows)
        result["free_windows"] = sum(int(r["free_windows"]) for r in rows)
        result["contact_force_threshold_n"] = rows[0]["contact_force_threshold_n"]
    return result


def aggregate_wrench6_metrics(per_episode):
    """Compatibility entry point retaining the six-axis-only contract."""
    if any(row.get("force_representation") != "end_effector_wrench6" for row in per_episode.values()):
        raise ValueError("mixed force representations in episode evaluation")
    return aggregate_sensor_force_metrics(per_episode)
