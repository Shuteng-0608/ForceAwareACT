"""Tests for roles_v3 decoupled force queries and unbiased tiny-init force delta heads."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_coarse_only_force import _cfg  # noqa: E402
from test_wrench_roles_v3 import _dual_gran_data_config, _fixture_module  # noqa: E402

from force_aware_act.models.act_aligned import (  # noqa: E402
    ACTAlignedHighRateConfig,
    ACTAlignedHighRateContactCVAEPolicy,
    RoleForceHeadsV3,
)
from force_aware_act.models.act_aligned.config import canonical_model_config  # noqa: E402
from force_aware_act.real_robot.training import make_model_config  # noqa: E402


def test_decoupled_force_queries_isolates_action_query_gradients():
    kwargs = dict(
        coarse_only_force=True,
        force_delta_baseline=True,
        force_delta_bias=False,
        force_delta_init_std=0.003,
    )
    coupled = ACTAlignedHighRateContactCVAEPolicy(_cfg(decoupled_force_queries=False, **kwargs))
    decoupled = ACTAlignedHighRateContactCVAEPolicy(_cfg(decoupled_force_queries=True, **kwargs))
    assert coupled.query_decoder.force_query_embedding is None
    assert decoupled.query_decoder.force_query_embedding is not None
    assert decoupled.query_decoder.force_query_embedding.weight.shape == (10, 64)

    batch = dict(
        images=torch.randn(2, 1, 3, 64, 64),
        qpos=torch.randn(2, 7),
        online_force_intervals=torch.randn(2, 10, 12, 6),
        online_force_relative_time=torch.zeros(2, 10, 12),
        online_force_sample_padding_mask=torch.zeros(2, 10, 12, dtype=torch.bool),
        online_force_interval_padding_mask=torch.zeros(2, 10, dtype=torch.bool),
    )

    coupled.zero_grad(set_to_none=True)
    coupled(**batch)["pred_force"].sum().backward()
    assert coupled.query_decoder.query_embedding.weight.grad[:20].abs().sum() > 0

    decoupled.zero_grad(set_to_none=True)
    out = decoupled(**batch)
    assert out["pred_force"].shape == (2, 10, 6)
    assert out["pred_action"].shape == (2, 20, 7)
    out["pred_force"].sum().backward()
    assert decoupled.query_decoder.query_embedding.weight.grad is None
    assert decoupled.query_decoder.force_query_embedding.weight.grad.abs().sum() > 0


def test_unbiased_tiny_init_head_wakes_adapters_at_step_one():
    head = RoleForceHeadsV3(_cfg(force_delta_baseline=True, force_delta_bias=False, force_delta_init_std=0.003))
    for role_head in head.state_heads.values():
        assert role_head.bias is None
        assert 0.0 < float(role_head.weight.detach().abs().max()) < 0.03
    hidden = torch.randn(3, 10, 64)
    last = torch.randn(3, 6)
    out = head(hidden, force_last=last)
    # Prediction starts close to the hold baseline without destroying early gradients.
    diff = (out["pred_force"] - last[:, None, :]).detach().abs().max()
    assert float(diff) < 0.1
    out["pred_force"].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.adapters.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.state_heads.parameters())


def test_config_and_canonical_compat_guards():
    with pytest.raises(ValueError, match="role-v3"):
        ACTAlignedHighRateConfig(decoupled_force_queries=True)
    with pytest.raises(ValueError, match="force_delta_baseline"):
        _cfg(force_delta_bias=False)
    with pytest.raises(ValueError, match="force_delta_baseline"):
        _cfg(force_delta_init_std=0.003)
    with pytest.raises(ValueError, match="non-negative"):
        _cfg(force_delta_baseline=True, force_delta_init_std=-0.1)

    default_cfg = _cfg()
    from dataclasses import asdict
    legacy_dict = asdict(default_cfg)
    for key in ("decoupled_force_queries", "force_delta_bias", "force_delta_init_std"):
        legacy_dict.pop(key)
    assert canonical_model_config(legacy_dict) == canonical_model_config(asdict(default_cfg))

    data = _dual_gran_data_config(history_ms=20, history_cap=12, future_ms=20, future_cap=6,
                                  norm_mode="per_axis_zscore")
    kw = dict(compact=True, chunk_len=20, force_prediction_steps=10)
    mc = make_model_config(
        "contact", data, force_architecture="roles_v3",
        coarse_only_force=True, force_delta_baseline=True,
        decoupled_force_queries=True, force_delta_bias=False, force_delta_init_std=0.003,
        **kw,
    )
    assert mc.decoupled_force_queries is True
    assert mc.force_delta_bias is False
    assert mc.force_delta_init_std == 0.003
    with pytest.raises(ValueError):
        make_model_config("motion", data, force_architecture="roles_v3", decoupled_force_queries=True, **kw)


def test_cli_decoupled_unbiased_delta_trains_and_resumes(tmp_path):
    repo = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("train_cli_decoupled", repo / "scripts/train_real_robot.py")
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
    run_dir = tmp_path / "run"

    summary = cli.main([
        "--data-root", str(root), "--data-config", str(cfg_path), "--output-dir", str(run_dir),
        "--mode", "train", "--model", "contact", "--force-architecture", "roles_v3",
        "--force-coarse-only", "--force-delta-baseline", "--decoupled-force-queries",
        "--no-force-delta-bias", "--force-delta-init-std", "0.003",
        "--contact-latent-mode", "zero", "--compact", "--no-pretrained", "--device", "cpu", "--threads", "1",
        "--seed", "0", "--chunk-len", "20", "--force-prediction-steps", "4", "--strict-force-horizon",
        "--batch-size", "2", "--steps", "2", "--train-sampling-mode", "episodic_uniform",
        "--validation-interval", "1", "--checkpoint-interval", "1", "--validation-anchor-stride", "5",
        "--selection-metric", "episode_macro_action_mae_rad", "--early-stop-metrics", "multi",
        "--early-stop-patience", "0", "--optimization-config", str(opt),
    ])
    assert summary["completed_steps"] == 2
    ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_config"]["decoupled_force_queries"] is True
    assert ckpt["model_config"]["force_delta_bias"] is False
    assert ckpt["model_config"]["force_delta_init_std"] == 0.003
    assert "query_decoder.force_query_embedding.weight" in ckpt["model_state"]
    assert not any("state_heads" in k and k.endswith(".bias") for k in ckpt["model_state"])
    assert not any("residual_heads" in k for k in ckpt["model_state"])

    resumed = cli.main([
        "--data-root", str(root), "--data-config", str(cfg_path), "--output-dir", str(run_dir),
        "--resume", str(run_dir / "last.pt"),
        "--mode", "train", "--model", "contact", "--compact", "--no-pretrained", "--chunk-len", "20",
        "--device", "cpu", "--threads", "1", "--steps", "3",
        "--validation-interval", "1", "--checkpoint-interval", "1", "--validation-anchor-stride", "5",
        "--selection-metric", "episode_macro_action_mae_rad", "--early-stop-metrics", "multi",
        "--early-stop-patience", "0", "--batch-size", "2",
    ])
    assert resumed["completed_steps"] == 3

    spec_s = importlib.util.spec_from_file_location("select_cli_decoupled", repo / "scripts/select_contact_checkpoint.py")
    select_cli = importlib.util.module_from_spec(spec_s)
    spec_s.loader.exec_module(select_cli)
    report = select_cli.main([
        "--run-dir", str(run_dir), "--data-root", str(root),
        "--checkpoints", str(run_dir / "last.pt"),
        "--batch-size", "2", "--contact-force-threshold-n", "0.5", "--free-force-threshold-n", "0.4",
        "--compute-jacobian", "--jacobian-max-windows", "4", "--device", "cpu", "--threads", "1",
    ])
    assert report["candidates"][0]["counterfactual_audit"]["jacobian_action_wrt_force_fro"] >= 0.0
