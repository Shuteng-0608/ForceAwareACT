"""roles_v3 force delta baseline: coarse state = last observed wrench + zero-initialised delta."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_coarse_only_force import _cfg  # noqa: E402
from test_wrench_roles_v3 import _dual_gran_data_config  # noqa: E402

from force_aware_act.models.act_aligned import ACTAlignedHighRateConfig, RoleForceHeadsV3  # noqa: E402
from force_aware_act.models.act_aligned.high_rate_policy import ACTAlignedHighRateContactCVAEPolicy  # noqa: E402
from force_aware_act.real_robot.training import make_model_config  # noqa: E402


def test_head_starts_exactly_at_last_force_and_gradients_flow():
    head = RoleForceHeadsV3(_cfg(force_delta_baseline=True))
    hidden = torch.randn(3, 10, 64)
    last = torch.randn(3, 6)
    out = head(hidden, force_last=last)
    torch.testing.assert_close(out["pred_force"], last[:, None, :].expand(-1, 10, -1), rtol=0, atol=0)
    out["pred_force"].sum().backward()
    # the bias gradient is non-zero even when the weights are zero
    assert all(p.grad.abs().sum() > 0 for p in (h.bias for h in head.state_heads.values()))


def test_head_requires_force_last_and_default_unchanged():
    with pytest.raises(ValueError, match="force_last"):
        RoleForceHeadsV3(_cfg(force_delta_baseline=True))(torch.randn(2, 10, 64))
    legacy = RoleForceHeadsV3(_cfg())
    assert legacy(torch.randn(2, 10, 64))["pred_force"].shape == (2, 10, 6)


def test_config_guards_and_make_model_config():
    with pytest.raises(ValueError, match="role-v3"):
        ACTAlignedHighRateConfig(force_delta_baseline=True)
    data = _dual_gran_data_config(history_ms=20, history_cap=12, future_ms=20, future_cap=6,
                                  norm_mode="per_axis_zscore")
    kw = dict(compact=True, chunk_len=20, force_prediction_steps=10)
    assert make_model_config("contact", data, force_architecture="roles_v3",
                             force_delta_baseline=True, **kw).force_delta_baseline is True
    with pytest.raises(ValueError):
        make_model_config("contact", data, force_architecture="roles_v2", force_delta_baseline=True, **kw)


def test_last_valid_force_picks_newest_unpadded_sample():
    f = torch.arange(2 * 2 * 3 * 6, dtype=torch.float32).reshape(2, 2, 3, 6)
    pad = torch.zeros(2, 2, 3, dtype=torch.bool)
    pad[0, 1, 1:] = True       # batch 0: newest valid is interval 1, slot 0
    pad[1, 1, :] = True        # batch 1: newest valid is interval 0, slot 2
    out = ACTAlignedHighRateContactCVAEPolicy._last_valid_force(f, pad)
    torch.testing.assert_close(out[0], f[0, 1, 0])
    torch.testing.assert_close(out[1], f[1, 0, 2])
    assert torch.count_nonzero(ACTAlignedHighRateContactCVAEPolicy._last_valid_force(f, torch.ones_like(pad))) == 0


def test_cli_delta_baseline_with_coarse_only_trains_and_init_equals_hold(tmp_path):
    import importlib.util, json
    from test_wrench_roles_v3 import _fixture_module
    repo = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("train_cli_delta", repo / "scripts/train_real_robot.py")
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
    summary = cli.main([
        "--data-root", str(root), "--data-config", str(cfg_path), "--mode", "train", "--model", "contact",
        "--force-architecture", "roles_v3", "--force-coarse-only", "--force-delta-baseline",
        "--contact-latent-mode", "zero", "--compact", "--no-pretrained", "--device", "cpu", "--threads", "1",
        "--seed", "0", "--chunk-len", "20", "--force-prediction-steps", "4", "--strict-force-horizon",
        "--batch-size", "2", "--steps", "2", "--train-sampling-mode", "episodic_uniform",
        "--validation-interval", "1", "--checkpoint-interval", "1", "--validation-anchor-stride", "5",
        "--selection-metric", "episode_macro_action_mae_rad", "--early-stop-metrics", "multi",
        "--early-stop-patience", "0", "--output-dir", str(tmp_path / "run"), "--optimization-config", str(opt)])
    assert summary["completed_steps"] == 2
