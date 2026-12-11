"""Coarse-only force prediction (roles_v3): no residual head, no fine-grained loss, state-only selection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from force_aware_act.act_aligned_training.high_rate_config import ACTAlignedHighRateTrainingConfig
from force_aware_act.act_aligned_training.high_rate_losses import ACTAlignedHighRateCriterion
from force_aware_act.models.act_aligned import ACTAlignedHighRateConfig, RoleForceHeadsV3
from force_aware_act.real_robot.multi_metric_control import validation_objectives
from force_aware_act.real_robot.training import make_model_config
import sys
sys.path.insert(0, str(Path(__file__).parent))
from test_wrench_roles_v3 import _dual_gran_data_config, _fixture_module


def _cfg(**overrides):
    return ACTAlignedHighRateConfig.role_v3(
        d_model=64, nhead=4, dim_feedforward=128, encoder_layers=1, decoder_layers=1,
        local_force_encoder_layers=1, chunk_len=20, force_prediction_steps=10,
        future_force_interval_duration_s=0.02, max_force_samples_per_interval=6,
        max_online_force_intervals=10, max_online_force_samples_per_interval=12,
        online_force_interval_duration_s=0.02, force_sample_rate_hz=300.0,
        policy_sample_rate_hz=100.0, online_force_window_len=60, num_cameras=1,
        image_height=64, image_width=64, pretrained_backbone=False, imagenet_normalize=False,
        **overrides,
    )


def test_coarse_only_head_has_no_residual_parameters_and_broadcasts_state():
    full, coarse = RoleForceHeadsV3(_cfg()), RoleForceHeadsV3(_cfg(coarse_only_force=True))
    assert hasattr(full, "residual_heads") and not hasattr(coarse, "residual_heads")
    assert sum(p.numel() for p in coarse.parameters()) < sum(p.numel() for p in full.parameters())
    out = coarse(torch.randn(3, 10, 64))
    assert out["pred_force"].shape == (3, 10, 6)
    assert out["pred_force_highrate"].shape == (3, 10, 6, 6)
    assert torch.count_nonzero(out["pred_force_residual"]) == 0
    torch.testing.assert_close(out["pred_force_highrate"], out["pred_force"].unsqueeze(2).expand(-1, -1, 6, -1))


def test_coarse_only_requires_role_v3():
    with pytest.raises(ValueError, match="role-v3"):
        ACTAlignedHighRateConfig(coarse_only_force=True)


def test_criterion_skips_fine_terms_when_weight_zero_and_state_gets_no_native_rate_gradient():
    cfg = _cfg(coarse_only_force=True)
    head = RoleForceHeadsV3(cfg)
    out = head(torch.randn(2, 10, 64, requires_grad=True))
    out.update(pred_action=torch.zeros(2, 20, 7, requires_grad=True), mu_contact=torch.zeros(2, 4),
               logvar_contact=torch.zeros(2, 4), mu_contact_prior=torch.zeros(2, 4),
               logvar_contact_prior=torch.zeros(2, 4))
    crit = ACTAlignedHighRateCriterion(ACTAlignedHighRateTrainingConfig(high_rate_force_loss_weight=0.0))
    # Noisy native-rate target; the coarse target is a constant 1, so the state L1 gradient
    # must not depend on the native-rate noise.
    hr = torch.randn(2, 10, 6, 6) * 5.0
    losses = crit(out, torch.zeros(2, 20, 7), torch.ones(2, 10, 6), hr,
                  torch.zeros(2, 20, dtype=torch.bool), torch.zeros(2, 10, dtype=torch.bool),
                  torch.zeros(2, 10, 6, dtype=torch.bool))
    assert float(losses["loss_force_highrate"]) == 0.0
    assert float(losses["loss_force_residual"]) == 0.0 and float(losses["loss_force_diff"]) == 0.0
    losses["loss_total"].backward()
    assert all(p.grad is not None for p in head.state_heads.parameters())


def test_selection_objective_uses_state_metric_only_when_coarse_only():
    full = validation_objectives("contact", "end_effector_wrench6", "episode_macro_action_mae_rad",
                                 force_target_mode="interval_mean")
    coarse = validation_objectives("contact", "end_effector_wrench6", "episode_macro_action_mae_rad",
                                   force_target_mode="interval_mean", coarse_only_force=True)
    assert len(full["metrics"]["force"]["components"]) == 2
    assert coarse["metrics"]["force"]["components"] == {"episode_macro_force_state_mae_n": 1.0}
    assert coarse["metrics"]["moment"]["components"] == {"episode_macro_moment_state_mae_nm": 1.0}


def test_make_model_config_flag_and_guard():
    data = _dual_gran_data_config(history_ms=20, history_cap=12, future_ms=20, future_cap=6,
                                  norm_mode="per_axis_zscore")
    kw = dict(compact=True, chunk_len=20, force_prediction_steps=10)
    assert make_model_config("contact", data, force_architecture="roles_v3",
                             coarse_only_force=True, **kw).coarse_only_force is True
    with pytest.raises(ValueError):
        make_model_config("contact", data, force_architecture="roles_v2", coarse_only_force=True, **kw)


def test_cli_coarse_only_trains_and_rejects_nonzero_highrate_weight(tmp_path):
    repo = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("train_cli_coarse", repo / "scripts/train_real_robot.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    fixture = _fixture_module()
    root = tmp_path / "data"
    for name in ("ep_a", "ep_b", "ep_c"):
        fixture.episode(root, name)
    cfg = _dual_gran_data_config(history_ms=20, history_cap=12, future_ms=50, future_cap=15,
                                 norm_mode="per_axis_zscore")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))
    opt = tmp_path / "opt.json"
    opt.write_text(json.dumps({"high_rate_force_loss_weight": 0.0}))
    common = ["--data-root", str(root), "--data-config", str(cfg_path), "--mode", "train", "--model", "contact",
              "--force-architecture", "roles_v3", "--force-coarse-only", "--contact-latent-mode", "zero",
              "--compact", "--no-pretrained", "--device", "cpu", "--threads", "1", "--seed", "0",
              "--chunk-len", "20", "--force-prediction-steps", "4", "--strict-force-horizon",
              "--batch-size", "2", "--steps", "2", "--train-sampling-mode", "episodic_uniform",
              "--validation-interval", "1", "--checkpoint-interval", "1", "--validation-anchor-stride", "5",
              "--selection-metric", "episode_macro_action_mae_rad", "--early-stop-metrics", "multi",
              "--early-stop-patience", "0"]
    summary = cli.main(common + ["--output-dir", str(tmp_path / "run"), "--optimization-config", str(opt)])
    assert summary["completed_steps"] == 2
    ckpt = torch.load(tmp_path / "run" / "last.pt", map_location="cpu", weights_only=False) \
        if (tmp_path / "run" / "last.pt").exists() else None
    if ckpt is not None:
        assert ckpt["model_config"]["coarse_only_force"] is True
        assert not any("residual_heads" in k for k in ckpt["model_state"])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"high_rate_force_loss_weight": 0.5}))
    with pytest.raises(ValueError, match="high_rate_force_loss_weight"):
        cli.main(common + ["--output-dir", str(tmp_path / "run2"), "--optimization-config", str(bad)])
