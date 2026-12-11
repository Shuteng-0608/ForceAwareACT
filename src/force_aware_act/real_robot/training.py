"""Shared real-robot training profile; the existing simulation recipes stay intact."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from force_aware_act.act_aligned_training.high_rate_config import ACTAlignedHighRateTrainingConfig
from force_aware_act.act_aligned_training.high_rate_control_losses import (
    ACTAlignedHighRateDualZeroCriterion, ACTAlignedHighRateMotionCriterion,
)
from force_aware_act.act_aligned_training.high_rate_dual_zero_config import ACTAlignedHighRateDualZeroTrainingConfig
from force_aware_act.act_aligned_training.high_rate_losses import (
    ACTAlignedHighRateCriterion, DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS,
)
from force_aware_act.act_aligned_training.high_rate_motion_config import ACTAlignedHighRateMotionTrainingConfig
from force_aware_act.act_aligned_training.losses import masked_l1_loss, standard_normal_kl
from force_aware_act.models.act_aligned import (
    ACTAlignedHighRateConfig, ACTAlignedHighRateContactCVAEPolicy,
    ACTAlignedHighRateDualZeroPolicy, ACTAlignedHighRateMotionCVAEPolicy,
)
from force_aware_act.models.official_act import OfficialACTConfig, OfficialACTPolicy
from .contact_latent_mode import validate_contact_latent_mode
from force_aware_act.models.act_aligned.config import (
    ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
    ROLE_FORCE_ARCHITECTURE_VERSIONS,
)
from force_aware_act.models.act_aligned.role_force import ROLE_NAMES


MODEL_KINDS = ("contact", "motion", "dual-zero", "act")


@dataclass(frozen=True)
class RealRobotOptimizationConfig:
    """Optimizer/loss settings only; the runner owns the explicit step budget."""

    learning_rate: float = 1e-5
    backbone_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    action_loss_weight: float = 1.0
    force_loss_weight: float = 1.0
    high_rate_force_loss_weight: float = 0.5
    posterior_kl_weight: float = 10.0
    prior_match_weight: float = 1.0
    gradient_clip_norm: float = 1.0
    # Optional (lateral, axial, moment) loss weights; None preserves legacy 6-axis mean.
    force_role_loss_weights: tuple[float, float, float] | None = None
    # Optional weight on 1st-order temporal diff in roles_v3; None preserves legacy.
    force_process_diff_weight: float | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "force_role_loss_weights":
                if value is not None:
                    if (not isinstance(value, (tuple, list)) or len(value) != 3
                            or any(isinstance(w, bool) or not isinstance(w, (int, float))
                                   or not math.isfinite(w) or w < 0 for w in value)
                            or sum(value) <= 0):
                        raise ValueError("force_role_loss_weights must be 3 finite nonnegative numbers with positive sum")
                    object.__setattr__(self, "force_role_loss_weights", tuple(float(w) for w in value))
                continue
            if name == "force_process_diff_weight":
                if value is not None:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError("force_process_diff_weight must be finite and non-negative")
                    object.__setattr__(self, "force_process_diff_weight", float(value))
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric")
            if value < 0 or (name in ("learning_rate", "backbone_learning_rate", "action_loss_weight", "gradient_clip_norm") and value == 0):
                raise ValueError(f"invalid {name}")
        if self.backbone_learning_rate > self.learning_rate:
            raise ValueError("backbone learning rate must not exceed main learning rate")

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for key in ("force_role_loss_weights", "force_process_diff_weight"):
            if values.get(key) is None:
                values.pop(key, None)
        return values


def canonical_training_config(values: dict[str, Any]) -> dict[str, Any]:
    """Compare legacy and role-weighted real-robot training configs."""
    result = dict(values)
    for key in ("force_role_loss_weights", "force_process_diff_weight"):
        if result.get(key) is None:
            result.pop(key, None)
    return result


def make_model_config(kind, data_config, *, compact=False, chunk_len=100, pretrained=True,
                      force_prediction_steps=None, strict_force_horizon=False,
                      force_architecture="joint", lateral_magnitude_feature=None,
                      coarse_only_force=False, force_delta_baseline=False,
                      decoupled_force_queries=False, force_delta_bias=True,
                      force_delta_init_std=0.0):
    if force_architecture not in {"joint", "roles", "roles_v2", "roles_v3"}:
        raise ValueError("force architecture must be joint, roles, roles_v2, or roles_v3")
    if force_architecture in {"roles", "roles_v2", "roles_v3"} and (kind not in {"contact", "motion"} or data_config.force_representation != "end_effector_wrench6"):
        raise ValueError("role architecture requires contact/motion and sensor wrench6")
    if lateral_magnitude_feature is not None and force_architecture not in {"roles_v2", "roles_v3"}:
        raise ValueError("lateral_magnitude_feature is only supported for roles_v2 and roles_v3")
    if coarse_only_force and (force_architecture != "roles_v3" or kind != "contact"):
        raise ValueError("coarse_only_force requires contact + roles_v3")
    if force_delta_baseline and (force_architecture != "roles_v3" or kind != "contact"):
        raise ValueError("force_delta_baseline requires contact + roles_v3")
    if decoupled_force_queries and (force_architecture != "roles_v3" or kind != "contact"):
        raise ValueError("decoupled_force_queries requires contact + roles_v3")
    if (not force_delta_bias or float(force_delta_init_std) > 0.0) and not force_delta_baseline:
        raise ValueError("force_delta_bias=False and force_delta_init_std>0 require force_delta_baseline=True")
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind: {kind}")
    if kind == "act" and (force_prediction_steps is not None or strict_force_horizon):
        raise ValueError("ACT has no force prediction horizon")
    values = dict(
        q_dim=7, action_dim=7, num_cameras=len(data_config.camera_names),
        image_height=data_config.image_height, image_width=data_config.image_width,
        chunk_len=chunk_len, pretrained_backbone=pretrained and not compact,
        imagenet_normalize=pretrained and not compact,
    )
    if compact:
        # Keep the actual 640x480 inputs; reduce network width/depth for smoke runs.
        values.update(d_model=32, nhead=4, dim_feedforward=64,
                      encoder_layers=1, decoder_layers=1, dropout=0.0)
    if kind == "act":
        return OfficialACTConfig(**values)
    values.update(
        force_dim=data_config.force_dim, force_sample_rate_hz=data_config.torque_rate_hz,
        policy_sample_rate_hz=data_config.action_rate_hz,
        online_force_window_len=round(data_config.history_duration_s * data_config.torque_rate_hz),
        max_online_force_intervals=data_config.history_intervals,
        max_force_samples_per_interval=data_config.future_force_sample_capacity,
        max_online_force_samples_per_interval=(data_config.history_sample_capacity
            if data_config.future_force_sample_capacity != data_config.max_samples_per_interval
            else data_config.history_max_samples_per_interval),
        online_force_interval_duration_s=(data_config.history_period_ns / 1e9
                                         if data_config.history_interval_ms is not None else None),
        future_force_interval_duration_s=(data_config.future_force_period_ns / 1e9
                                         if data_config.future_force_interval_ms is not None else None),
    )
    if force_architecture == "roles":
        values["architecture_version"] = (ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION if kind == "contact"
                                           else ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION)
    elif force_architecture in {"roles_v2", "roles_v3"}:
        if force_architecture == "roles_v2":
            values["architecture_version"] = (ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION if kind == "contact"
                                               else ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION)
        else:
            values["architecture_version"] = (ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION if kind == "contact"
                                               else ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION)
        values["local_force_dim"] = 64
        if lateral_magnitude_feature is None:
            values["lateral_magnitude_feature"] = (
                data_config.force_normalization_mode == "role_zero_preserving_isotropic"
            )
        else:
            values["lateral_magnitude_feature"] = bool(lateral_magnitude_feature)
    if coarse_only_force:
        values["coarse_only_force"] = True
    if force_delta_baseline:
        values["force_delta_baseline"] = True
        values["force_delta_bias"] = bool(force_delta_bias)
        values["force_delta_init_std"] = float(force_delta_init_std)
    if decoupled_force_queries:
        values["decoupled_force_queries"] = True
    if compact:
        values.update(local_force_dim=16, local_force_encoder_layers=1)
    values["force_prediction_steps"] = force_prediction_steps
    values["strict_force_horizon"] = strict_force_horizon
    factory = {"contact": ACTAlignedHighRateConfig,
               "motion": ACTAlignedHighRateConfig.motion_control,
               "dual-zero": ACTAlignedHighRateConfig.dual_zero}[kind]
    return factory(**values)


def build_model(kind: str, model_config: dict[str, Any], *, initialize_pretrained=True):
    """Loading a complete checkpoint must not download unrelated backbone weights."""
    config_type = OfficialACTConfig if kind == "act" else ACTAlignedHighRateConfig
    config = config_type(**model_config)
    if config.architecture_version in {
        ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
        ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION,
        ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION,
    } and kind != "contact":
        raise ValueError("role architecture is only supported for contact")
    if config.architecture_version in {
        ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
        ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
        ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
    } and kind != "motion":
        raise ValueError("motion role architecture is only supported for motion")
    classes = {"contact": ACTAlignedHighRateContactCVAEPolicy,
               "motion": ACTAlignedHighRateMotionCVAEPolicy,
               "dual-zero": ACTAlignedHighRateDualZeroPolicy, "act": OfficialACTPolicy}
    if kind not in classes:
        raise ValueError(f"unknown model kind: {kind}")
    if initialize_pretrained or not config.pretrained_backbone:
        return classes[kind](config)
    # The backbone only uses this flag during construction; restore the saved config
    # on every module that kept the temporary dataclass, including preprocessing flags.
    from dataclasses import replace
    temporary = replace(config, pretrained_backbone=False, imagenet_normalize=False)
    model = classes[kind](temporary)
    for module in model.modules():
        if getattr(module, "config", None) is temporary:
            module.config = config
    return model


class RealRobotACTCriterion(nn.Module):
    """ACT network with versioned valid-element loss for missing real labels."""

    def __init__(self, config: RealRobotOptimizationConfig):
        super().__init__()
        self.config = config

    def forward(self, outputs, target, mask):
        l1 = masked_l1_loss(outputs["pred_action"], target, mask, name="real_robot_action")
        kl = standard_normal_kl(outputs["mu_motion"], outputs["logvar_motion"])
        return {"loss_action": l1, "loss_posterior_kl": kl,
                "loss_total": self.config.action_loss_weight * l1 + self.config.posterior_kl_weight * kl}


def build_criterion(kind, settings):
    if kind == "act":
        return RealRobotACTCriterion(settings)
    values = {name: getattr(settings, name) for name in (
        "action_loss_weight", "force_loss_weight", "high_rate_force_loss_weight")}
    if kind != "dual-zero":
        values["posterior_kl_weight"] = settings.posterior_kl_weight
        if settings.force_role_loss_weights is not None:
            values["force_role_loss_weights"] = settings.force_role_loss_weights
        if settings.force_process_diff_weight is not None:
            values["force_process_diff_weight"] = settings.force_process_diff_weight
    if kind == "contact":
        values["prior_match_weight"] = settings.prior_match_weight
    config_type, criterion_type = {
        "contact": (ACTAlignedHighRateTrainingConfig, ACTAlignedHighRateCriterion),
        "motion": (ACTAlignedHighRateMotionTrainingConfig, ACTAlignedHighRateMotionCriterion),
        "dual-zero": (ACTAlignedHighRateDualZeroTrainingConfig, ACTAlignedHighRateDualZeroCriterion),
    }[kind]
    return criterion_type(config_type(**values))


def build_optimizer(model, settings):
    backbone = model.backbone if isinstance(model, OfficialACTPolicy) else model.vision_backbone
    backbone_parameters = [p for p in backbone.body.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_parameters}
    main = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    return torch.optim.AdamW([
        {"name": "main", "params": main, "lr": settings.learning_rate},
        {"name": "backbone", "params": backbone_parameters, "lr": settings.backbone_learning_rate},
    ], lr=settings.learning_rate, weight_decay=settings.weight_decay)


def online_inputs(batch):
    return (batch.images, batch.qpos, batch.online_force_intervals,
            batch.online_force_relative_time, batch.online_force_sample_padding_mask,
            batch.online_force_interval_padding_mask)


def forward_training(kind, model, criterion, batch, *, sample_posterior=True, posterior_kl_weight=None):
    if posterior_kl_weight is not None and kind != "contact":
        raise ValueError("runtime posterior KL weight is only supported for contact")
    if kind == "act":
        # Intentionally pass no torque tensor to the ACT baseline.
        outputs = model.forward_train(batch.images, batch.qpos, batch.action_chunk,
                                      batch.action_padding_mask, sample_posterior=sample_posterior)
        return outputs, criterion(outputs, batch.action_chunk, batch.action_padding_mask)
    batch.validate(model.config)
    if kind == "contact":
        outputs = model.forward_train(
            *online_inputs(batch), batch.action_chunk, batch.future_force_intervals,
            batch.future_force_relative_time, batch.future_force_sample_padding_mask,
            batch.future_force_interval_padding_mask,
            action_padding_mask=batch.action_padding_mask, sample_posterior=sample_posterior)
    elif kind == "motion":
        outputs = model.forward_train(*online_inputs(batch), batch.action_chunk,
                                     action_padding_mask=batch.action_padding_mask,
                                     sample_posterior=sample_posterior)
    else:
        outputs = model(*online_inputs(batch))
    losses = criterion(
        outputs, batch.action_chunk, batch.future_force_target, batch.future_force_intervals,
        batch.action_padding_mask, batch.future_force_interval_padding_mask,
        batch.future_force_sample_padding_mask,
        force_target_padding_mask=batch.force_target_padding_mask,
        **({"posterior_kl_weight": posterior_kl_weight} if kind == "contact" else {}))
    if model.config.force_dim == 6:
        from .wrench_metrics import training_components
        losses.update(training_components(outputs, batch, include_roles=(
            model.config.architecture_version in ROLE_FORCE_ARCHITECTURE_VERSIONS)))
    return outputs, losses


def train_step(kind, model, criterion, optimizer, batch, settings, *, posterior_kl_weight=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs, losses = forward_training(kind, model, criterion, batch, posterior_kl_weight=posterior_kl_weight)
    if not torch.isfinite(losses["loss_total"]):
        raise FloatingPointError("non-finite training loss")
    losses["loss_total"].backward()
    parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not parameters:
        raise RuntimeError("no model gradients")
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, settings.gradient_clip_norm,
                                                  error_if_nonfinite=True)
    optimizer.step()
    metrics = {**{name: float(value.detach()) for name, value in losses.items()},
               "gradient_norm": float(gradient_norm)}
    if "role_gates" in outputs:
        gate_means = outputs["role_gates"].detach().mean(dim=0)
        for idx, role_name in enumerate(ROLE_NAMES):
            metrics[f"train_role_gate_{role_name}_mean"] = float(gate_means[idx])
    if "posterior_role_gates" in outputs:
        valid_intervals = ~batch.future_force_interval_padding_mask  # [B, K_f]
        if bool(valid_intervals.any()):
            valid_f = valid_intervals.unsqueeze(1).to(dtype=outputs["posterior_role_gates"].dtype)
            denom = valid_f.sum(dim=(0, 2)).clamp_min(1.0)
            post_gate_means = (outputs["posterior_role_gates"].detach() * valid_f).sum(dim=(0, 2)) / denom
            for idx, role_name in enumerate(ROLE_NAMES):
                metrics[f"train_posterior_role_gate_{role_name}_mean"] = float(post_gate_means[idx])
    if kind == "contact":
        beta = settings.posterior_kl_weight if posterior_kl_weight is None else posterior_kl_weight
        metrics.update(posterior_kl_beta=float(beta),
                       loss_posterior_kl_weighted=beta * metrics["loss_posterior_kl"],
                       loss_reconstruction=(settings.action_loss_weight * metrics["loss_action"]
                                            + settings.force_loss_weight * metrics["loss_force"]
                                            + settings.high_rate_force_loss_weight * metrics["loss_force_highrate"]))
        # Reuse this training forward (dropout active); no additional sampling/RNG use.
        with torch.no_grad():
            for label, suffix in (("posterior", ""), ("prior", "_prior")):
                mu = outputs["mu_contact" + suffix].detach()
                sigma = (0.5 * outputs["logvar_contact" + suffix].detach()).exp()
                metrics[f"train_{label}_mu_rms"] = float(mu.square().mean().sqrt())
                metrics[f"train_{label}_mu_centered_rms"] = float((mu - mu.mean(dim=0)).square().mean().sqrt())
                metrics[f"train_{label}_sigma_mean"] = float(sigma.mean())
    return metrics


@torch.no_grad()
def deployment_predictions(kind, model, batch, *, contact_latent_mode="zero"):
    validate_contact_latent_mode(kind, contact_latent_mode)
    if kind == "act":
        return model(batch.images, batch.qpos)
    if kind == "contact":
        return model(*online_inputs(batch),
                     contact_latent_mode="prior" if contact_latent_mode == "prior_mean" else "zero",
                     deterministic_prior=True)
    return model(*online_inputs(batch))


@torch.no_grad()
def evaluate(kind, model, batches, normalization, device, *, detailed=False, force_evaluation_steps=None,
             force_representation=None, contact_latent_mode="zero", contact_force_threshold_n=None):
    """Global valid-scalar deployment errors, never posterior-assisted validation."""
    validate_contact_latent_mode(kind, contact_latent_mode)
    if force_evaluation_steps is not None:
        if kind == "act" or type(force_evaluation_steps) is not int or not 1 <= force_evaluation_steps <= model.config.force_prediction_len:
            raise ValueError("force_evaluation_steps must fit the model force prediction horizon")
    # Historical callers infer the old representations; dataset-aware callers supply provenance.
    if force_representation is None:
        force_representation = {3: "flange_force3", 6: "end_effector_wrench6", 7: "joint_torque7"}[len(normalization.force_std)]
    if force_representation in {"end_effector_wrench6", "end_effector_force3"}:
        from .wrench_metrics import evaluate_sensor_force
        return evaluate_sensor_force(kind, model, batches, normalization, device,
                                     force_representation=force_representation,
                                     detailed=detailed, force_evaluation_steps=force_evaluation_steps,
                                     contact_latent_mode=contact_latent_mode,
                                     contact_force_threshold_n=contact_force_threshold_n)
    previous = model.training
    model.eval()
    force3 = len(normalization.force_std) == 3
    force_name = "force" if force3 else "torque"
    sums = {"action": 0.0, force_name: 0.0, force_name + "_endpoint": 0.0}
    counts = dict.fromkeys(sums, 0)
    component_sums = {}
    windows = 0
    action_errors = []
    hold_sum, hold_count = 0.0, 0
    horizon_sums, horizon_counts = {}, {}
    try:
        for batch in batches:
            batch = batch.to(device)
            outputs = deployment_predictions(kind, model, batch, contact_latent_mode=contact_latent_mode)
            windows += batch.batch_size
            if detailed:
                error = ((outputs["pred_action"] - batch.action_chunk) * batch.action_chunk.new_tensor(normalization.action_std)).abs()
                action_errors.append(error[~batch.action_padding_mask].cpu().numpy())
                current_q = batch.qpos * batch.qpos.new_tensor(normalization.qpos_std) + batch.qpos.new_tensor(normalization.qpos_mean)
                target_q = normalization.denormalize_action(batch.action_chunk)
                hold = (current_q[:, None] - target_q).abs()[~batch.action_padding_mask]
                hold_sum += float(hold.double().sum())
                hold_count += hold.numel()
                for slot in (0, 10, 50, 99):
                    if slot < error.shape[1]:
                        valid = error[:, slot][~batch.action_padding_mask[:, slot]]
                        horizon_sums[slot] = horizon_sums.get(slot, 0.0) + float(valid.double().sum())
                        horizon_counts[slot] = horizon_counts.get(slot, 0) + valid.numel()
            entries = [("action", outputs["pred_action"], batch.action_chunk,
                        batch.action_padding_mask, normalization.action_std)]
            if kind != "act":
                entries.extend([
                    (force_name, outputs["pred_force_highrate"], batch.future_force_intervals,
                     batch.future_force_sample_padding_mask, normalization.force_std),
                    (force_name + "_endpoint", outputs["pred_force"], batch.future_force_target,
                     batch.force_target_padding_mask, normalization.force_std),
                ])
            for name, predicted, target, mask, std in entries:
                if name != "action" and force_evaluation_steps is not None:
                    predicted = predicted[:, :force_evaluation_steps]
                    target = target[:, :force_evaluation_steps]
                    mask = mask[:, :force_evaluation_steps]
                    if predicted.shape != target.shape:
                        raise ValueError("force evaluation targets do not cover the requested horizon")
                error = ((predicted - target) * predicted.new_tensor(std)).abs()[~mask]
                if not torch.isfinite(error).all():
                    raise FloatingPointError(f"non-finite validation {name}")
                sums[name] += float(error.double().sum())
                counts[name] += error.numel()
                if force3 and name != "action":
                    total = error.double().sum(dim=0)
                    component_sums[name] = total + component_sums.get(name, torch.zeros_like(total))
    finally:
        model.train(previous)
    result = {"windows": windows,
            **{f"{name}_mae_{'rad' if name == 'action' else ('n' if force3 else 'nm')}":
               sums[name] / counts[name] if counts[name] else None for name in sums},
            **{f"{name}_valid_scalars": count for name, count in counts.items()}}
    if force3:
        result.update(force_representation="flange_force3", force_unit="N")
        for name, total in component_sums.items():
            result[f"{name}_mae_per_axis_n"] = (total / (counts[name] / 3)).cpu().tolist() if counts[name] else None
    if kind != "act":
        result["force_evaluation_steps"] = force_evaluation_steps or model.config.force_prediction_len
        result["force_evaluation_duration_s"] = result["force_evaluation_steps"] * getattr(
            model.config, "future_force_interval_s", 1.0 / model.config.policy_sample_rate_hz)
    if detailed:
        import numpy as np
        errors = np.concatenate(action_errors)
        result.update(action_mae_per_joint_rad=errors.mean(axis=0, dtype=np.float64).tolist(),
                      action_p95_per_joint_rad=np.quantile(errors, .95, axis=0).tolist(),
                      hold_current_qpos_mae_rad=hold_sum / hold_count,
                      horizon_action_mae_rad={str(slot): horizon_sums[slot] / horizon_counts[slot]
                                              if horizon_counts[slot] else None for slot in horizon_sums})
    return result
