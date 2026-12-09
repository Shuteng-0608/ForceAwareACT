"""End-to-end contracts for wrench_roles_v2: role-preserving Stage2, 3-query visual
cross-attention, adaptive phase gating, role-balanced loss, and zero-preserving
role-isotropic normalization.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pytest
import torch

from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples
from force_aware_act.act_aligned_training.high_rate_losses import (
    DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS,
    masked_interval_balanced_high_rate_l1_loss,
    masked_optional_l1_loss,
    role_weighted_interval_balanced_high_rate_l1_loss,
    role_weighted_optional_l1_loss,
)
from force_aware_act.models.act_aligned.config import (
    ACT_ALIGNED_HIGH_RATE_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
    ACTAlignedHighRateConfig,
)
from force_aware_act.models.act_aligned.fusion import ACTAlignedRoleForceVisionFusion
from force_aware_act.models.act_aligned.high_rate_force import ACTAlignedHighRateForceEncoder
from force_aware_act.models.act_aligned.online_force import ACTAlignedRoleOnlineForceIntervalEncoder
from force_aware_act.models.act_aligned.role_force import (
    ROLE_NAMES,
    WRENCH_ROLES,
    RoleAdaptiveGate,
    RoleForceEncoder,
    RoleForceEncoderV2,
    RoleForceHeadsV2,
)
from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.evaluation import evaluate_episodes
from force_aware_act.real_robot.normalization import compute_real_robot_normalization_stats
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.training import (
    RealRobotOptimizationConfig,
    build_criterion,
    build_model,
    build_optimizer,
    deployment_predictions,
    forward_training,
    make_model_config,
    train_step,
)


def fixture_module():
    spec = importlib.util.spec_from_file_location(
        "role_v2_raw_fixture",
        Path(__file__).with_name("test_real_robot_wrench6.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def role_v2_config(*, history_ms=10, future_ms=None, isotropic=True, compact=True, kind="contact"):
    cfg = fixture_module().config()
    if history_ms == 50:
        cfg = replace(cfg, history_interval_ms=50, history_max_samples_per_interval=20)
    if future_ms is not None:
        cfg = replace(cfg, future_force_interval_ms=future_ms, future_force_max_samples_per_interval=20)
    if isotropic:
        cfg = replace(cfg, force_normalization_mode="role_zero_preserving_isotropic")
    prediction_steps = 4 if future_ms == 50 else 20
    return make_model_config(
        kind,
        cfg,
        compact=compact,
        chunk_len=20,
        pretrained=False,
        force_prediction_steps=prediction_steps,
        strict_force_horizon=True,
        force_architecture="roles_v2",
    ), cfg


def test_role_zero_preserving_isotropic_normalization_preserves_zero_and_planar_angles(tmp_path):
    fixture = fixture_module()
    ep_path = fixture.episode(tmp_path)
    # Overwrite ee_wrench with deliberately asymmetric Fx vs Fy scale and biased Fz (wiping-like).
    with h5py.File(ep_path, "r+") as handle:
        n = handle["observations/ee_wrench"].shape[0]
        t = np.linspace(0.0, 2.0 * np.pi, n, dtype=np.float64)
        wrench = np.zeros((n, 6), dtype=np.float64)
        wrench[:, 0] = 4.0 * np.sin(t)           # Fx ~ 4x larger than Fy
        wrench[:, 1] = 1.0 * np.cos(t)           # Fy smaller
        wrench[:, 2] = -12.0 + 2.0 * np.sin(t)   # Fz strongly biased negative (pressing down)
        wrench[:, 3] = 0.6 * np.sin(2.0 * t)     # Tx larger than Ty
        wrench[:, 4] = 0.15 * np.cos(2.0 * t)
        wrench[:, 5] = 0.02 * np.sin(3.0 * t)
        handle["observations/ee_wrench"][...] = wrench

    zscore_cfg = fixture.config()
    iso_cfg = replace(zscore_cfg, force_normalization_mode="role_zero_preserving_isotropic")
    records = discover_real_robot_episodes(tmp_path, iso_cfg)
    zscore_stats = compute_real_robot_normalization_stats(tmp_path, records, zscore_cfg)
    iso_stats = compute_real_robot_normalization_stats(tmp_path, records, iso_cfg)

    # Zero-preserving: exact zero mean, so 0 N / 0 N*m maps to exact 0.
    assert iso_stats.force_mean == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    zero_vec = torch.zeros(1, 6)
    torch.testing.assert_close(iso_stats.normalize_force(zero_vec), zero_vec, rtol=0, atol=0)
    assert abs(float(zscore_stats.normalize_force(zero_vec)[0, 2])) > 5.0

    # Role-isotropic scaling: Fx/Fy share scale, Tx/Ty share scale, Fz & Tz independent.
    assert iso_stats.force_std[0] == pytest.approx(iso_stats.force_std[1], rel=1e-6)
    assert iso_stats.force_std[3] == pytest.approx(iso_stats.force_std[4], rel=1e-6)
    assert iso_stats.force_std[2] > 10.0  # captures -12 N RMS directly
    assert iso_stats.force_std[5] < iso_stats.force_std[3]

    # Planar 45-degree force vector keeps exact 45 degrees under isotropic scaling (unlike z-score).
    diag_force = torch.tensor([[2.0, 2.0, -5.0, 0.3, 0.3, 0.01]], dtype=torch.float32)
    iso_norm = iso_stats.normalize_force(diag_force)
    iso_angle = math.degrees(math.atan2(float(iso_norm[0, 1]), float(iso_norm[0, 0])))
    assert iso_angle == pytest.approx(45.0, abs=1e-4)
    z_norm = zscore_stats.normalize_force(diag_force)
    z_angle = math.degrees(math.atan2(float(z_norm[0, 1]), float(z_norm[0, 0])))
    assert abs(z_angle - 45.0) > 20.0
    torch.testing.assert_close(iso_stats.denormalize_force(iso_norm), diag_force, rtol=1e-5, atol=1e-5)

    # Backward-compatible serialization: None omits the new field; invalid representation rejected.
    assert "force_normalization_mode" not in zscore_cfg.to_dict()
    assert iso_cfg.to_dict()["force_normalization_mode"] == "role_zero_preserving_isotropic"
    assert iso_cfg.contract_dict()["force_normalization_mode"] == "role_zero_preserving_isotropic"
    with pytest.raises(ValueError, match="end_effector_wrench6"):
        RealRobotDataConfig(
            force_representation="end_effector_force3",
            wrench_component_units=("N", "N", "N"),
            wrench_frame="right_ft_measurement",
            force_std_floor=(0.01, 0.01, 0.01),
            force_normalization_mode="role_zero_preserving_isotropic",
        )


@pytest.mark.parametrize("history_ms", [10, 50])
@pytest.mark.parametrize("lateral_mag", [False, True])
def test_role_v2_encoder_isolation_nan_safety_and_time_scale(history_ms, lateral_mag):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    cfg, _ = role_v2_config(history_ms=history_ms, isotropic=lateral_mag)
    assert cfg.lateral_magnitude_feature is lateral_mag
    encoder = RoleForceEncoderV2(cfg, include_posterior_fusion=True).eval()
    for branch in encoder.branches.values():
        assert float(branch.time_scale.item()) == pytest.approx(0.25)

    h, s = cfg.max_online_force_intervals, cfg.online_force_sample_capacity
    values = torch.randn(2, h, s, 6)
    # Place exact zero deadband readings on valid slots to verify finite sqrt gradient.
    values[:, 1, 0, :2] = 0.0
    times = torch.arange(s).float().expand(2, h, s) / 300.0
    mask = torch.zeros(2, h, s, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1, 1::2] = True  # non-suffix gap
    intervals = mask.all(-1)

    roles = encoder(values, times, mask, intervals, sample_capacity=s, output_mode="roles")
    assert roles.shape == (2, 3, h, cfg.d_model)
    assert roles[:, :, 0].count_nonzero() == 0

    # NaN in padded slots must not alter output or produce nonfinite gradients.
    damaged = values.masked_fill(mask.unsqueeze(-1), float("nan"))
    missing_times = times.masked_fill(mask, float("nan"))
    roles_damaged = encoder(damaged, missing_times, mask, intervals, sample_capacity=s, output_mode="roles")
    torch.testing.assert_close(roles, roles_damaged, rtol=0, atol=0)

    # Strict Stage 1 isolation across roles.
    before = encoder.encode_roles(values, times, mask, intervals, sample_capacity=s)
    perturbed = values.clone()
    perturbed[..., 2] += 9.0
    after = encoder.encode_roles(perturbed, times, mask, intervals, sample_capacity=s)
    for untouched in ("lateral", "moment"):
        torch.testing.assert_close(before[untouched], after[untouched], rtol=0, atol=0)
    assert not torch.equal(before["axial"], after["axial"])

    # Posterior mode uses shared local branches and fuses cleanly into [B, K_f, D].
    future = torch.randn(2, 20, cfg.max_force_samples_per_interval, 6)
    fmask = torch.zeros(future.shape[:3], dtype=torch.bool)
    fmask[:, -1] = True
    posterior_tokens = encoder(
        future, torch.zeros_like(fmask, dtype=torch.float32), fmask, fmask.all(-1), output_mode="posterior"
    )
    assert posterior_tokens.shape == (2, 20, cfg.d_model)
    assert posterior_tokens[:, -1].count_nonzero() == 0

    (roles.square().mean() + posterior_tokens.square().mean()).backward()
    for name in ROLE_NAMES:
        assert encoder.branches[name].time_scale.grad is not None
        assert torch.isfinite(encoder.branches[name].time_scale.grad)
        assert float(encoder.branches[name].time_scale.grad.abs()) > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.role_projections[name].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.posterior_fusion.parameters())


def test_role_v2_stage1_conv_parameter_budget_is_lighter_than_flat6d_and_v1():
    base_kwargs = dict(
        q_dim=7, action_dim=7, force_dim=6, chunk_len=20,
        force_sample_rate_hz=300.0, policy_sample_rate_hz=100.0,
        online_force_window_len=60, max_online_force_intervals=20,
        max_force_samples_per_interval=8, pretrained_backbone=False, imagenet_normalize=False,
    )
    flat_cfg = ACTAlignedHighRateConfig(
        architecture_version=ACT_ALIGNED_HIGH_RATE_ARCHITECTURE_VERSION, local_force_dim=128, **base_kwargs
    )
    v1_cfg = ACTAlignedHighRateConfig(
        architecture_version=ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION, local_force_dim=128, **base_kwargs
    )
    v2_cfg = ACTAlignedHighRateConfig.role_v2(lateral_magnitude_feature=True, **base_kwargs)
    assert v2_cfg.local_force_dim == 64

    flat_conv_params = sum(p.numel() for p in ACTAlignedHighRateForceEncoder(flat_cfg).blocks.parameters())
    v1_conv_params = sum(p.numel() for b in RoleForceEncoder(v1_cfg).branches.values() for p in b.blocks.parameters())
    v2_conv_params = sum(p.numel() for b in RoleForceEncoderV2(v2_cfg).branches.values() for p in b.blocks.parameters())

    assert v2_conv_params < flat_conv_params
    assert v2_conv_params < 0.3 * v1_conv_params


def test_role_stage2_fusion_and_adaptive_gate_contracts():
    torch.set_num_threads(1)
    torch.manual_seed(5)
    cfg, _ = role_v2_config(history_ms=10, isotropic=True)
    stage2 = ACTAlignedRoleOnlineForceIntervalEncoder(cfg).eval()
    fusion = ACTAlignedRoleForceVisionFusion(cfg).eval()
    gate = RoleAdaptiveGate(cfg).eval()

    b, h, d = 2, cfg.max_online_force_intervals, cfg.d_model
    role_intervals = torch.randn(b, 3, h, d)
    mask = torch.zeros(b, h, dtype=torch.bool)
    mask[:, 0] = True
    z_roles = stage2(role_intervals, interval_padding_mask=mask)
    assert z_roles.shape == (b, 3, d)

    # Masked intervals must have zero influence.
    altered_masked = role_intervals.clone()
    altered_masked[:, :, 0] += 100.0
    torch.testing.assert_close(z_roles, stage2(altered_masked, interval_padding_mask=mask), rtol=0, atol=0)

    # Cross-role interaction: perturbing valid axial interval tokens influences lateral/moment CLS outputs.
    altered_axial = role_intervals.clone()
    altered_axial[:, 1, 1:] += 5.0
    z_roles_after = stage2(altered_axial, interval_padding_mask=mask)
    assert not torch.equal(z_roles[:, 0], z_roles_after[:, 0])
    assert not torch.equal(z_roles[:, 2], z_roles_after[:, 2])

    # 3-Query visual cross-attention returns [B, 3, D] and per-role attention summing to 1.
    visual_tokens = torch.randn(b, cfg.visual_token_count, d)
    visual_pos = torch.randn(b, cfg.visual_token_count, d)
    z_vf, attn = fusion(z_roles, visual_tokens, visual_position=visual_pos, return_attention=True)
    assert z_vf.shape == (b, 3, d)
    assert attn.shape == (b, 3, cfg.visual_token_count)
    torch.testing.assert_close(attn.sum(dim=-1), torch.ones(b, 3), rtol=1e-5, atol=1e-5)

    # Adaptive gate initializes near sigmoid(1.0) ~ 0.731 and obeys exact residual-safe scaling.
    gated_f, gated_vf, gates = gate(z_roles, z_vf)
    assert gates.shape == (b, 3)
    assert bool(((gates > 0.0) & (gates < 1.0)).all())
    assert 0.55 < float(gates.detach().mean()) < 0.90
    floor = cfg.role_gate_residual_floor
    torch.testing.assert_close(gated_vf, gates.unsqueeze(-1) * z_vf)
    torch.testing.assert_close(gated_f, (floor + (1.0 - floor) * gates.unsqueeze(-1)) * z_roles)


@pytest.mark.parametrize("highrate", [False, True])
def test_role_balanced_loss_gradient_weights_and_legacy_equivalence(highrate):
    torch.manual_seed(19)
    shape = (2, 4, 8, 6) if highrate else (2, 4, 6)
    pred = torch.randn(shape, requires_grad=True)
    target = torch.randn(shape)
    mask = torch.rand(shape[:-1]) < 0.35
    mask[0, 0] = True
    target = target.masked_fill(mask.unsqueeze(-1), float("nan"))

    def run_loss(p, weights):
        if highrate:
            return role_weighted_interval_balanced_high_rate_l1_loss(
                p, target, mask, mask.all(-1), role_weights=weights, name="hr"
            )
        return role_weighted_optional_l1_loss(p, target, mask, role_weights=weights, name="end")

    # Legacy 6-axis mean equals weights = (2/6, 1/6, 3/6).
    legacy = run_loss(pred, None)
    equiv = run_loss(pred, (2.0 / 6.0, 1.0 / 6.0, 3.0 / 6.0))
    torch.testing.assert_close(legacy, equiv)
    grad_legacy = torch.autograd.grad(legacy, pred, retain_graph=True)[0]
    grad_equiv = torch.autograd.grad(equiv, pred, retain_graph=True)[0]
    torch.testing.assert_close(grad_legacy, grad_equiv)

    # Equal role weighting (1/3, 1/3, 1/3) doubles axial gradient and scales moment by 2/3.
    equal = run_loss(pred, DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS)
    grad_equal = torch.autograd.grad(equal, pred)[0]
    valid = ~mask
    # Lateral: weight stays 1/3 == 2/6 -> exact 1.0x per-element gradient.
    torch.testing.assert_close(grad_equal[valid][..., 0:2], grad_legacy[valid][..., 0:2])
    # Axial: weight doubles from 1/6 -> 1/3 -> exact 2.0x per-element gradient.
    torch.testing.assert_close(grad_equal[valid][..., 2:3], 2.0 * grad_legacy[valid][..., 2:3])
    # Moment: weight reduces from 3/6 -> 1/3 -> exact 2/3x per-element gradient.
    torch.testing.assert_close(grad_equal[valid][..., 3:6], (2.0 / 3.0) * grad_legacy[valid][..., 3:6])


@pytest.mark.parametrize("history_ms,future_ms", [(10, None), (50, None), (50, 50)])
def test_contact_roles_v2_end_to_end_gradients_causality_and_reload(tmp_path, history_ms, future_ms):
    torch.set_num_threads(1)
    torch.manual_seed(23)
    fixture = fixture_module()
    fixture.episode(tmp_path)
    cfg, data_cfg = role_v2_config(history_ms=history_ms, future_ms=future_ms, isotropic=True, kind="contact")
    assert cfg.architecture_version == ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION
    assert cfg.policy_memory_token_count == cfg.visual_token_count + 8
    assert cfg.lateral_magnitude_feature is True

    records = discover_real_robot_episodes(tmp_path, data_cfg)
    stats = compute_real_robot_normalization_stats(tmp_path, records, data_cfg)
    dataset = RealRobotHighRateDataset(tmp_path, records, stats, cfg, data_cfg)
    batch = collate_high_rate_samples([dataset[10], dataset[-1]])
    model = build_model("contact", asdict(cfg))
    settings = RealRobotOptimizationConfig(force_role_loss_weights=DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS)
    criterion = build_criterion("contact", settings)
    optimizer = build_optimizer(model, settings)

    calls = []
    handle = model.high_rate_force_encoder.register_forward_hook(lambda *args: calls.append(id(args[0])))
    outputs, losses = forward_training("contact", model, criterion, batch)
    handle.remove()

    assert calls == [id(model.high_rate_force_encoder)] * 2
    assert outputs["policy_tokens"].shape == (2, cfg.visual_token_count + 8, cfg.d_model)
    assert outputs["z_F_roles"].shape == (2, 3, cfg.d_model)
    assert outputs["z_VF_roles"].shape == (2, 3, cfg.d_model)
    assert outputs["role_gates"].shape == (2, 3)
    assert outputs["role_visual_attention"].shape == (2, 3, cfg.visual_token_count)
    assert outputs["pred_force"].shape == (2, cfg.force_prediction_len, 6)
    assert outputs["pred_force_highrate"].shape == (2, cfg.force_prediction_len, cfg.max_force_samples_per_interval, 6)

    # Prior matching must remain strictly isolated from shared encoders.
    losses["loss_prior_match"].backward(retain_graph=True)
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("contact_prior."))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.contact_prior.parameters())
    model.zero_grad(set_to_none=True)

    # Full loss produces finite, nonzero gradients across every v2 role component.
    losses["loss_total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for role in ROLE_NAMES:
        for module in (
            model.high_rate_force_encoder.branches[role],
            model.high_rate_force_encoder.role_projections[role],
            model.role_gate.gates[role],
            model.force_head.adapters[role],
            model.force_head.endpoint_heads[role],
            model.force_head.interval_heads[role],
        ):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert model.online_force_encoder.role_cls_tokens.grad is not None
    assert float(model.online_force_encoder.role_cls_tokens.grad.abs().sum()) > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.force_vision_fusion.parameters())

    # train_step logs training gate means.
    step_metrics = train_step("contact", model, criterion, optimizer, batch, settings)
    for role in ROLE_NAMES:
        assert 0.0 < step_metrics[f"train_role_gate_{role}_mean"] < 1.0

    # Strict causality and reload fidelity.
    model.eval()
    predicted = deployment_predictions("contact", model, batch, contact_latent_mode="prior_mean")
    corrupted = replace(
        batch,
        action_chunk=torch.full_like(batch.action_chunk, float("nan")),
        future_force_intervals=torch.full_like(batch.future_force_intervals, float("nan")),
        future_force_target=torch.full_like(batch.future_force_target, float("nan")),
    )
    repeated = deployment_predictions("contact", model, corrupted, contact_latent_mode="prior_mean")
    restored = build_model("contact", asdict(cfg), initialize_pretrained=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    reloaded = deployment_predictions("contact", restored, batch, contact_latent_mode="prior_mean")
    for key in ("pred_action", "pred_force", "pred_force_highrate", "role_gates", "role_visual_attention"):
        torch.testing.assert_close(predicted[key], repeated[key], rtol=0, atol=0)
        torch.testing.assert_close(predicted[key], reloaded[key], rtol=0, atol=0)

    # Episode evaluation reports per-role physical MAE and gate summaries.
    evaluated = evaluate_episodes(
        "contact",
        model,
        dataset,
        {dataset.episodes[0].episode_id: [10, len(dataset) - 1]},
        stats,
        "cpu",
        2,
        contact_latent_mode="prior_mean",
    )
    for role in ROLE_NAMES:
        assert 0.0 < evaluated[f"role_gate_{role}_mean"] < 1.0
        assert 0.0 < evaluated[f"episode_macro_role_gate_{role}_mean"] < 1.0
    assert evaluated["lateral_force_mae_n"] >= 0.0
    assert evaluated["axial_force_mae_n"] >= 0.0
    assert evaluated["moment_mae_nm"] >= 0.0


def test_motion_roles_v2_action_only_posterior_zero_dead_params_and_reload(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    fixture = fixture_module()
    fixture.episode(tmp_path)
    cfg, data_cfg = role_v2_config(history_ms=50, isotropic=True, kind="motion")
    assert cfg.architecture_version == ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION

    dataset, _, _ = fixture.dataset(tmp_path, data_cfg)
    batch = collate_high_rate_samples([dataset[10], dataset[-1]])
    model = build_model("motion", asdict(cfg)).eval()
    assert not hasattr(model, "contact_prior")
    assert model.high_rate_force_encoder.posterior_fusion is None

    settings = RealRobotOptimizationConfig(force_role_loss_weights=DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS)
    criterion = build_criterion("motion", settings)
    calls = []
    handle = model.high_rate_force_encoder.register_forward_hook(lambda *args: calls.append(1))
    outputs, losses = forward_training("motion", model, criterion, batch, sample_posterior=False)
    handle.remove()

    assert calls == [1]  # Future force never enters motion posterior.
    assert "loss_prior_match" not in losses
    assert outputs["policy_tokens"].shape == (2, cfg.visual_token_count + 8, cfg.d_model)
    assert outputs["role_gates"].shape == (2, 3)

    losses["loss_total"].backward()
    for role in ROLE_NAMES:
        for module in (
            model.high_rate_force_encoder.branches[role],
            model.high_rate_force_encoder.role_projections[role],
            model.role_gate.gates[role],
            model.force_head.adapters[role],
            model.force_head.endpoint_heads[role],
            model.force_head.interval_heads[role],
        ):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Perturbing future force leaves forward predictions untouched and only raises force loss.
    changed = replace(
        batch,
        future_force_intervals=batch.future_force_intervals + 50.0,
        future_force_target=batch.future_force_target + 50.0,
    )
    again, changed_losses = forward_training("motion", model, criterion, changed, sample_posterior=False)
    assert changed_losses["loss_force"] > losses["loss_force"]
    for key in ("mu_motion", "logvar_motion", "pred_action", "pred_force", "pred_force_highrate", "role_gates"):
        torch.testing.assert_close(outputs[key], again[key], rtol=0, atol=0)

    actual = deployment_predictions("motion", model, batch)
    assert actual["z_motion"].count_nonzero() == 0
    restored = build_model("motion", asdict(cfg), initialize_pretrained=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    reloaded = deployment_predictions("motion", restored, batch)
    for key in ("pred_action", "pred_force", "pred_force_highrate", "role_gates", "role_visual_attention"):
        torch.testing.assert_close(actual[key], reloaded[key], rtol=0, atol=0)


def test_cli_roles_v2_normalization_role_loss_and_resume_identity(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "role_v2_cli_fixture",
        Path(__file__).with_name("test_real_robot_multi_metric_cli.py"),
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    runner, args = helper.setup(tmp_path, monkeypatch, "contact", 6)
    output = tmp_path / "run_v2"

    runner.main(
        args(output, 2)
        + [
            "--force-architecture", "roles_v2",
            "--force-normalization-mode", "role_zero_preserving_isotropic",
            "--contact-latent-mode", "prior_mean",
        ]
    )
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["model_config"]["architecture_version"] == ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION
    assert manifest["model_config"]["lateral_magnitude_feature"] is True
    assert manifest["data_config"]["force_normalization_mode"] == "role_zero_preserving_isotropic"
    assert manifest["normalization"]["force_mean"] == [0.0] * 6
    assert manifest["normalization"]["force_std"][0] == pytest.approx(manifest["normalization"]["force_std"][1])
    assert manifest["training_config"]["force_role_loss_weights"] == pytest.approx(list(DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS))

    # Resume inherits roles_v2, normalization mode, and role loss weights without re-passing flags.
    resumed = runner.main(args(output, 3, explicit=False) + ["--resume", str(output / "last.pt")])
    assert resumed["completed_steps"] == 3
    resumed_manifest = json.loads((output / "run_manifest.json").read_text())
    assert resumed_manifest["model_config"]["architecture_version"] == ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION
    assert resumed_manifest["data_config"]["force_normalization_mode"] == "role_zero_preserving_isotropic"
    assert resumed_manifest["training_config"]["force_role_loss_weights"] == pytest.approx(
        list(DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS)
    )

    # Reject incompatible overrides on resume.
    with pytest.raises(ValueError, match="model_config"):
        runner.main(args(output, 4) + ["--resume", str(output / "last.pt"), "--force-architecture", "roles"])
    with pytest.raises(ValueError, match="model_config|data_config"):
        runner.main(
            args(output, 4)
            + ["--resume", str(output / "last.pt"), "--force-normalization-mode", "per_axis_zscore"]
        )
    with pytest.raises(ValueError, match="training_config"):
        runner.main(
            args(output, 4)
            + ["--resume", str(output / "last.pt"), "--force-role-loss-weights", "0.5", "0.25", "0.25"]
        )
    capsys.readouterr()


def test_roles_v2_validation_guards():
    fixture = fixture_module()
    for kind in ("act", "dual-zero"):
        with pytest.raises(ValueError, match="requires contact"):
            make_model_config(kind, fixture.config(), force_architecture="roles_v2")
    cfg, _ = role_v2_config(kind="contact")
    with pytest.raises(ValueError, match="only supported for contact"):
        build_model("motion", asdict(cfg))
    mcfg, _ = role_v2_config(kind="motion")
    with pytest.raises(ValueError, match="only supported for motion"):
        build_model("contact", asdict(mcfg))
    with pytest.raises(ValueError, match="role-v2"):
        ACTAlignedHighRateConfig(
            architecture_version=ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
            lateral_magnitude_feature=True,
        )


def test_roles_v2_launchers_default_to_bounded_test_and_forward_flags(tmp_path):
    root = Path(__file__).parents[1]
    contact_script = root / "scripts/training/train_x14y08_wrench_roles_v2.sh"
    motion_script = root / "scripts/training/train_x14y08_wrench_roles_v2_motion.sh"
    for script in (contact_script, motion_script):
        subprocess.run(["bash", "-n", str(script)], check=True)
    stub = tmp_path / "bash"
    stub.write_text("#!/usr/bin/env python3\nimport json,sys,os\nprint(json.dumps([sys.argv[1:],os.environ.get('FORCEACT_OUTPUT_ROOT','')]))\n")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    env.pop("FORCEACT_OUTPUT_ROOT", None)

    args, out = json.loads(subprocess.check_output(["/bin/bash", str(contact_script)], env=env, text=True))
    assert args[0].endswith("train_x14y08_contact_prior.sh")
    assert args[1:4] == ["wrench6", "10", "test"]
    assert args[4:] == ["--force-architecture", "roles_v2", "--force-normalization-mode", "role_zero_preserving_isotropic"]
    assert "wrench_roles_v2_prior" in out

    margs, _ = json.loads(subprocess.check_output(["/bin/bash", str(motion_script), "train", "50"], env=env, text=True))
    assert margs[0].endswith("train_x14y08_history50ms.sh")
    assert margs[-4:] == ["--force-architecture", "roles_v2", "--force-normalization-mode", "role_zero_preserving_isotropic"]
    assert "wrench_roles_v2_motion" in margs[margs.index("--output-dir") + 1]


def test_roles_v2_end_to_end_joint_selection_and_stage3_audit(tmp_path, capsys):
    repo = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("train_cli_v2_js", repo / "scripts/train_real_robot.py")
    train_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_cli)

    spec_sel = importlib.util.spec_from_file_location("select_cli_v2_js", repo / "scripts/select_contact_checkpoint.py")
    select_cli = importlib.util.module_from_spec(spec_sel)
    spec_sel.loader.exec_module(select_cli)

    fixture = fixture_module()
    root = tmp_path / "data"
    for name in ("ep_a", "ep_b", "ep_c"):
        fixture.episode(root, name)
    cfg_path = tmp_path / "data_config.json"
    cfg_path.write_text(json.dumps(fixture.config().to_dict()))
    run_dir = tmp_path / "run_roles_v2_js"
    report_path = tmp_path / "joint_selection_report.json"

    summary = train_cli.main([
        "--data-root", str(root),
        "--data-config", str(cfg_path),
        "--output-dir", str(run_dir),
        "--mode", "train",
        "--model", "contact",
        "--force-architecture", "roles_v2",
        "--force-normalization-mode", "role_zero_preserving_isotropic",
        "--contact-latent-mode", "zero",
        "--compact",
        "--no-pretrained",
        "--device", "cpu",
        "--threads", "1",
        "--seed", "0",
        "--chunk-len", "4",
        "--force-prediction-steps", "4",
        "--strict-force-horizon",
        "--batch-size", "2",
        "--steps", "2",
        "--train-sampling-mode", "episodic_uniform",
        "--validation-interval", "1",
        "--checkpoint-interval", "1",
        "--validation-anchor-stride", "5",
        "--selection-metric", "episode_macro_action_mae_rad",
        "--early-stop-metrics", "multi",
        "--early-stop-patience", "0",
        "--joint-selection",
        "--joint-selection-min-step", "1",
        "--joint-selection-max-force-degradation", "0.20",
        "--joint-selection-max-moment-degradation", "0.20",
        "--joint-selection-contact-force-threshold-n", "0.5",
        "--joint-selection-top-k", "2",
        "--joint-selection-min-step-gap", "1",
    ])
    assert summary["completed_steps"] == 2
    assert (run_dir / "best_contact_joint.pt").is_file()
    assert (run_dir / "joint_candidates" / "manifest.json").is_file()
    metrics_rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    val_row = metrics_rows[-1]["held_out_validation"]
    for key in ("role_gate_lateral_mean", "role_gate_axial_mean", "role_gate_moment_mean",
                "action_contact_mae_rad", "action_free_mae_rad"):
        assert key in val_row

    report = select_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(root),
        "--batch-size", "2",
        "--contact-force-threshold-n", "0.5",
        "--free-force-threshold-n", "0.4",
        "--compute-jacobian",
        "--jacobian-max-windows", "4",
        "--device", "cpu",
        "--threads", "1",
        "--output", str(report_path),
    ])
    assert report_path.is_file()
    assert report["discovery"]["mode"] == "online_joint_candidates_manifest"
    assert len(report["candidates"]) >= 1
    cf = report["candidates"][0]["counterfactual_audit"]
    assert cf["total_windows"] > 0
    assert cf["loaded_windows"] > 0
    assert cf["jacobian_action_wrt_force_fro"] is not None
    assert cf["jacobian_action_wrt_force_fro"] >= 0.0
    capsys.readouterr()
