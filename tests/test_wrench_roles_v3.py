"""Tests for roles_v3: tight dual-granularity configs, Mean+Residual+Diff heads,
orthogonal losses, and scheme-2 sequence-level role Contact Posterior."""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from force_aware_act.act_aligned_training.high_rate_config import (
    ACTAlignedHighRateTrainingConfig,
)
from force_aware_act.act_aligned_training.high_rate_control_losses import (
    ACTAlignedHighRateMotionCriterion,
)
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples
from force_aware_act.act_aligned_training.high_rate_losses import (
    ACTAlignedHighRateCriterion,
    DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS,
)
from force_aware_act.act_aligned_training.high_rate_motion_config import (
    ACTAlignedHighRateMotionTrainingConfig,
)
from force_aware_act.inference.real_robot import RealRobotObservation, RealRobotPolicyAdapter
from force_aware_act.models.act_aligned import (
    ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
    ACTAlignedHighRateConfig,
    RoleForceHeadsV3,
)
from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.normalization import compute_real_robot_normalization_stats
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.training import (
    RealRobotOptimizationConfig,
    build_criterion,
    build_model,
    deployment_predictions,
    forward_training,
    make_model_config,
)


def _fixture_module(name: str = "test_real_robot_wrench6.py"):
    spec = importlib.util.spec_from_file_location(
        f"v3_fixture_{name.replace('.', '_')}",
        Path(__file__).with_name(name),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dual_gran_data_config(
    *,
    history_ms: int = 20,
    history_cap: int = 12,
    future_ms: int = 20,
    future_cap: int = 6,
    norm_mode: str = "role_zero_preserving_isotropic",
) -> RealRobotDataConfig:
    fixture = _fixture_module()
    return replace(
        fixture.config(),
        history_interval_ms=history_ms,
        history_max_samples_per_interval=history_cap,
        future_force_interval_ms=future_ms,
        future_force_max_samples_per_interval=future_cap,
        force_normalization_mode=norm_mode,
        future_force_target_mode="interval_mean",
    )


def _prediction_steps_for(data_cfg: RealRobotDataConfig) -> int:
    stride = data_cfg.future_force_period_ns // data_cfg.action_period_ns
    return 20 // stride


def test_shipped_dual_gran_configs_eliminate_dead_future_slots_and_decouple_scales():
    repo = Path(__file__).parents[1]
    expected = {
        "configs/real_robot/right_arm_wrench6_dual_gran_20ms.json": (10, 12, 6, 2),
        "configs/real_robot/right_arm_wrench6_dual_gran_50ms.json": (4, 20, 15, 5),
        "configs/real_robot/right_arm_wrench6_dual_gran_h20_f50.json": (10, 12, 15, 5),
        "configs/real_robot/right_arm_wrench6_dual_gran_h50_f20.json": (4, 20, 6, 2),
    }
    for rel, (h_ints, h_cap, f_nom, stride) in expected.items():
        cfg = RealRobotDataConfig.from_dict(json.loads((repo / rel).read_text()))
        assert cfg.torque_rate_hz == 300
        assert cfg.history_duration_s == pytest.approx(0.2)
        assert cfg.history_intervals == h_ints
        assert cfg.history_sample_capacity == h_cap
        assert cfg.samples_per_future_force_interval == f_nom
        # Zero dead future slots: capacity matches exact nominal count.
        assert cfg.future_force_sample_capacity == f_nom
        assert cfg.resolved_future_force_target_mode == "interval_mean"
        assert cfg.force_normalization_mode == "role_zero_preserving_isotropic"

        mc = make_model_config(
            "contact",
            cfg,
            compact=True,
            chunk_len=100,
            force_prediction_steps=20 // stride,
            strict_force_horizon=True,
            force_architecture="roles_v3",
        )
        assert mc.architecture_version == ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION
        assert mc.force_action_stride == stride
        assert mc.max_force_samples_per_interval == f_nom
        assert mc.online_force_sample_capacity == h_cap
        assert mc.contact_posterior_token_count == 2 + 3 * (20 // stride) + 100


def test_interval_mean_coarse_target_averages_valid_samples_and_survives_endpoint_drop(tmp_path):
    fixture = _fixture_module()
    fixture.episode(tmp_path, "ep_drop")
    import h5py

    ep_path = tmp_path / "ep_drop" / "episode.hdf5"
    cfg_mean = _dual_gran_data_config(history_ms=20, history_cap=12, future_ms=20, future_cap=6)
    pre_records = discover_real_robot_episodes(tmp_path, cfg_mean)
    pre_norm = compute_real_robot_normalization_stats(tmp_path, pre_records, cfg_mean)
    mc_v3 = make_model_config(
        "contact", cfg_mean, compact=True, chunk_len=12, force_prediction_steps=6,
        strict_force_horizon=True, force_architecture="roles_v3",
    )
    ds_pre = RealRobotHighRateDataset(tmp_path, pre_records, pre_norm, mc_v3, cfg_mean)
    ep_i, grid_idx = ds_pre.index[2]
    anchor_ns = int(ds_pre.raw_episodes[ep_i].anchor_timestamps_ns[grid_idx])

    with h5py.File(ep_path, "r+") as handle:
        # Remove one single 300 Hz sample near the first interval's endpoint (+20ms) so legacy
        # single-slot endpoint would mask out while interval_mean cleanly averages remaining samples.
        ft_t = handle["timestamps/ft_sensor/log_ns"][:]
        target_end_ns = anchor_ns + 20_000_000
        drop_idx = int(np.argmin(np.abs(ft_t - target_end_ns)))
        keep = np.ones(len(ft_t), dtype=bool)
        keep[drop_idx] = False
        kept_f = handle["observations/ee_wrench"][:][keep]
        ft_grp = handle["timestamps/ft_sensor"]
        ft_data = {name: ft_grp[name][:][keep] for name in ft_grp.keys()}
        wrench_attrs = dict(handle["observations/ee_wrench"].attrs)
        for name, arr in ft_data.items():
            del ft_grp[name]
            ft_grp.create_dataset(name, data=arr)
        del handle["observations/ee_wrench"]
        ds_f = handle.create_dataset("observations/ee_wrench", data=kept_f)
        for k, v in wrench_attrs.items():
            ds_f.attrs[k] = v

    cfg_end = replace(cfg_mean, future_force_target_mode="endpoint")
    records = discover_real_robot_episodes(tmp_path, cfg_mean)
    norm = compute_real_robot_normalization_stats(tmp_path, records, cfg_mean)
    ds_mean = RealRobotHighRateDataset(tmp_path, records, norm, mc_v3, cfg_mean)
    ds_end = RealRobotHighRateDataset(tmp_path, records, norm, mc_v3, cfg_end)

    sample_mean = ds_mean[2]
    sample_end = ds_end[2]
    # Interval 0 lost its endpoint sample at +20ms: endpoint mask is True, interval_mean stays False!
    assert bool(sample_end.future_force_sample_padding_mask[0, 5]) is True
    assert bool(sample_end.future_force_target_padding_mask[0]) is True
    assert bool(sample_mean.future_force_target_padding_mask[0]) is False

    valid0 = ~sample_mean.future_force_sample_padding_mask[0]
    expected_mean0 = sample_mean.future_force_intervals[0, valid0].mean(dim=0)
    torch.testing.assert_close(sample_mean.future_force_target[0], expected_mean0, rtol=1e-5, atol=1e-5)


def test_role_force_heads_v3_structural_zero_mean_and_reconstruction():
    cfg = ACTAlignedHighRateConfig.role_v3(
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        encoder_layers=1,
        decoder_layers=1,
        local_force_encoder_layers=1,
        chunk_len=20,
        force_prediction_steps=10,
        future_force_interval_duration_s=0.02,
        max_force_samples_per_interval=6,
        max_online_force_intervals=10,
        max_online_force_samples_per_interval=12,
        online_force_interval_duration_s=0.02,
        force_sample_rate_hz=300.0,
        policy_sample_rate_hz=100.0,
        online_force_window_len=60,
        num_cameras=1,
        image_height=64,
        image_width=64,
        pretrained_backbone=False,
        imagenet_normalize=False,
    )
    head = RoleForceHeadsV3(cfg)
    hidden = torch.randn(3, 10, 64)
    out = head(hidden)
    assert out["pred_force"].shape == (3, 10, 6)
    assert out["pred_force_residual"].shape == (3, 10, 6, 6)
    assert out["pred_force_highrate"].shape == (3, 10, 6, 6)
    torch.testing.assert_close(out["pred_force_residual"].mean(dim=2), torch.zeros(3, 10, 6), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        out["pred_force_highrate"],
        out["pred_force"].unsqueeze(2) + out["pred_force_residual"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(out["pred_force_highrate"].mean(dim=2), out["pred_force"], rtol=0, atol=1e-6)


def test_dual_granularity_losses_eliminate_endpoint_skew_and_balance_roles():
    crit = ACTAlignedHighRateCriterion(
        ACTAlignedHighRateTrainingConfig(
            action_loss_weight=1.0,
            force_loss_weight=1.0,
            high_rate_force_loss_weight=1.0,
            posterior_kl_weight=0.0,
            prior_match_weight=0.0,
            force_role_loss_weights=DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS,
            force_process_diff_weight=1.0,
        )
    )
    B, K_f, S_f, K = 2, 4, 6, 8
    pred_state = torch.zeros(B, K_f, 6)
    # Zero-mean unit-step perturbation across individual slots in residual to test slot symmetry.
    pred_res = torch.zeros(B, K_f, S_f, 6, requires_grad=True)
    pred_hr = pred_state.unsqueeze(2) + pred_res
    outputs = {
        "pred_action": torch.zeros(B, K, 7),
        "pred_force": pred_state,
        "pred_force_residual": pred_res,
        "pred_force_highrate": pred_hr,
        "mu_contact": torch.zeros(B, 4),
        "logvar_contact": torch.zeros(B, 4),
        "mu_contact_prior": torch.zeros(B, 4),
        "logvar_contact_prior": torch.zeros(B, 4),
    }
    action_mask = torch.zeros(B, K, dtype=torch.bool)
    sample_mask = torch.zeros(B, K_f, S_f, dtype=torch.bool)
    interval_mask = torch.zeros(B, K_f, dtype=torch.bool)

    # Constant high-rate target: only coarse state error should exist; true residual & diff = 0.
    hr_const = torch.ones(B, K_f, S_f, 6) * 2.0
    state_const = hr_const.mean(dim=2)
    losses_const = crit(
        outputs,
        torch.zeros(B, K, 7),
        state_const,
        hr_const,
        action_mask,
        interval_mask,
        sample_mask,
    )
    assert float(losses_const["loss_force"]) == pytest.approx(2.0, abs=1e-6)
    assert float(losses_const["loss_force_residual"].detach()) == pytest.approx(0.0, abs=1e-6)
    assert float(losses_const["loss_force_diff"].detach()) == pytest.approx(0.0, abs=1e-6)

    # Test equal role weight on axial step diff vs moment step diff: shifting ONLY Fz at step 1 by 3.0
    # should produce the same diff loss contribution (1/3) as shifting Tz by 3.0!
    losses_per_role = []
    for ch in (2, 5):  # Fz (1D role) vs Tz (3D moment role)
        hr_step = torch.zeros(B, K_f, S_f, 6)
        hr_step[:, 1:, :, ch] = 3.0
        out_diff = crit(
            outputs,
            torch.zeros(B, K, 7),
            hr_step.mean(dim=2),
            hr_step,
            action_mask,
            interval_mask,
            sample_mask,
        )
        losses_per_role.append(float(out_diff["loss_force_diff"].detach()))
    # Wait: residual weight & diff divide by d_rho per role (1 for Fz, 3 for moment), multiplied by 1/3.
    # For single-channel perturbation delta on step boundary: |df|_1 / d_rho -> axial is 3x moment for same 1-axis jump!
    assert losses_per_role[0] == pytest.approx(3.0 * losses_per_role[1], rel=1e-5)

    # Verify gradient symmetry across residual slots (zero bias toward last slot!).
    hr_zero = torch.zeros(B, K_f, S_f, 6)
    outputs["pred_force_residual"].grad = None
    res_check = torch.ones(B, K_f, S_f, 6) * 0.5
    res_check = res_check.detach().requires_grad_(True)
    loss_r = crit(
        {**outputs, "pred_force_residual": res_check, "pred_force_highrate": torch.zeros_like(res_check)},
        torch.zeros(B, K, 7),
        torch.zeros(B, K_f, 6),
        hr_zero,
        action_mask,
        interval_mask,
        sample_mask,
    )
    loss_r["loss_force_residual"].backward()
    slot_grad_norms = res_check.grad.abs().sum(dim=(0, 1, 3))
    torch.testing.assert_close(slot_grad_norms, slot_grad_norms[0].expand_as(slot_grad_norms), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "history_ms,history_cap,future_ms,future_cap",
    [
        (20, 12, 20, 6),
        (50, 20, 50, 15),
        (20, 12, 50, 15),
        (50, 20, 20, 6),
    ],
)
def test_roles_v3_contact_and_motion_decoupled_scales_gradients_and_causality(
    tmp_path, history_ms, history_cap, future_ms, future_cap
):
    fixture = _fixture_module()
    fixture.episode(tmp_path)
    cfg = _dual_gran_data_config(
        history_ms=history_ms,
        history_cap=history_cap,
        future_ms=future_ms,
        future_cap=future_cap,
    )
    records = discover_real_robot_episodes(tmp_path, cfg)
    norm = compute_real_robot_normalization_stats(tmp_path, records, cfg)
    f_steps = _prediction_steps_for(cfg)

    for kind in ("contact", "motion"):
        mc = make_model_config(
            kind,
            cfg,
            compact=True,
            chunk_len=20,
            force_prediction_steps=f_steps,
            strict_force_horizon=True,
            force_architecture="roles_v3",
        )
        ds = RealRobotHighRateDataset(tmp_path, records, norm, mc, cfg)
        batch = collate_high_rate_samples([ds[0], ds[-1]])
        batch.validate(mc)
        assert batch.future_force_intervals.shape == (2, f_steps, future_cap, 6)
        assert batch.online_force_intervals.shape == (2, 200 // history_ms, history_cap, 6)

        model = build_model(kind, asdict(mc), initialize_pretrained=False)
        opt = RealRobotOptimizationConfig(
            force_role_loss_weights=DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS,
            force_process_diff_weight=1.0,
        )
        crit = build_criterion(kind, opt)
        outputs, losses = forward_training(kind, model, crit, batch, sample_posterior=False)
        assert "loss_force_residual" in losses and "loss_force_diff" in losses
        if kind == "contact":
            assert outputs["posterior_role_gates"].shape == (2, 3, f_steps)
        else:
            assert "posterior_role_gates" not in outputs

        losses["loss_total"].backward()
        assert model.high_rate_force_encoder.branches["lateral"].input_projection.weight.grad.abs().sum() > 0
        assert model.high_rate_force_encoder.branches["axial"].input_projection.weight.grad.abs().sum() > 0
        assert model.high_rate_force_encoder.branches["moment"].input_projection.weight.grad.abs().sum() > 0
        if kind == "contact":
            assert model.posterior_force_encoder.branches["axial"].input_projection.weight.grad.abs().sum() > 0
            assert model.contact_posterior.posterior_role_gate.gates["lateral"][0].weight.grad.abs().sum() > 0

        # Deployment causality: NaN out future labels completely and assert zero difference.
        model.eval()
        poisoned = replace(
            batch,
            action_chunk=torch.full_like(batch.action_chunk, float("nan")),
            future_force_intervals=torch.full_like(batch.future_force_intervals, float("nan")),
            future_force_target=torch.full_like(batch.future_force_target, float("nan")),
        )
        mode_list = ("zero", "prior_mean") if kind == "contact" else ("zero",)
        for cl_mode in mode_list:
            clean = deployment_predictions(kind, model, batch, contact_latent_mode=cl_mode)
            masked = deployment_predictions(kind, model, poisoned, contact_latent_mode=cl_mode)
            for key in ("pred_action", "pred_force", "pred_force_residual", "pred_force_highrate", "role_gates"):
                torch.testing.assert_close(clean[key], masked[key], rtol=0, atol=0)


def test_cli_roles_v3_end_to_end_joint_selection_resume_and_inference(tmp_path, capsys):
    repo = Path(__file__).parents[1]
    spec_t = importlib.util.spec_from_file_location("train_cli_v3", repo / "scripts/train_real_robot.py")
    train_cli = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(train_cli)

    spec_s = importlib.util.spec_from_file_location("select_cli_v3", repo / "scripts/select_contact_checkpoint.py")
    select_cli = importlib.util.module_from_spec(spec_s)
    spec_s.loader.exec_module(select_cli)

    fixture = _fixture_module()
    root = tmp_path / "data"
    for name in ("ep_a", "ep_b", "ep_c"):
        fixture.episode(root, name)
    cfg = _dual_gran_data_config(
        history_ms=20,
        history_cap=12,
        future_ms=50,
        future_cap=15,
        norm_mode="per_axis_zscore",
    )
    cfg_path = tmp_path / "dual_gran_h20_f50.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))
    run_dir = tmp_path / "run_v3"
    report_path = tmp_path / "report_v3.json"

    summary = train_cli.main([
        "--data-root", str(root),
        "--data-config", str(cfg_path),
        "--output-dir", str(run_dir),
        "--mode", "train",
        "--model", "contact",
        "--force-architecture", "roles_v3",
        "--contact-latent-mode", "zero",
        "--compact",
        "--no-pretrained",
        "--device", "cpu",
        "--threads", "1",
        "--seed", "0",
        "--chunk-len", "20",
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
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["model_config"]["architecture_version"] == ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION
    assert manifest["data_config"]["future_force_target_mode"] == "interval_mean"
    assert manifest["training_config"]["force_process_diff_weight"] == pytest.approx(1.0)
    assert manifest["training_config"]["force_role_loss_weights"] == pytest.approx(list(DEFAULT_EQUAL_ROLE_LOSS_WEIGHTS))
    assert manifest["prediction_horizons"]["contact_posterior"] == "role_preserving_sequence_interaction_v3"
    assert "episode_macro_force_state_mae_n" in manifest["run_config"]["validation_objectives"]["metrics"]["force"]["components"]

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train_row = rows[-1]["train"]
    val_row = rows[-1]["held_out_validation"]
    for key in (
        "loss_force_residual",
        "loss_force_diff",
        "train_posterior_role_gate_lateral_mean",
        "train_posterior_role_gate_axial_mean",
        "train_posterior_role_gate_moment_mean",
    ):
        assert key in train_row
    for key in (
        "episode_macro_force_state_mae_n",
        "episode_macro_moment_state_mae_nm",
        "episode_macro_force_residual_mae_n",
        "episode_macro_force_diff_mae_n",
    ):
        assert key in val_row

    # Verify Stage-3 counterfactual + Jacobian audit on roles_v3 checkpoint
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
    assert len(report["candidates"]) >= 1
    assert report["candidates"][0]["counterfactual_audit"]["jacobian_action_wrt_force_fro"] >= 0.0

    # Resume inherits roles_v3, interval_mean, and process diff weight without re-passing flags; rejects overrides.
    resumed = train_cli.main([
        "--data-root", str(root),
        "--data-config", str(cfg_path),
        "--output-dir", str(run_dir),
        "--resume", str(run_dir / "last.pt"),
        "--steps", "3",
        "--mode", "train",
        "--model", "contact",
        "--compact",
        "--no-pretrained",
        "--device", "cpu",
        "--threads", "1",
        "--batch-size", "2",
        "--chunk-len", "20",
        "--validation-interval", "1",
        "--checkpoint-interval", "1",
        "--validation-anchor-stride", "5",
        "--selection-metric", "episode_macro_action_mae_rad",
    ])
    assert resumed["completed_steps"] == 3

    with pytest.raises(ValueError, match="interval_mean"):
        train_cli.main([
            "--data-root", str(root),
            "--data-config", str(cfg_path),
            "--output-dir", str(run_dir),
            "--resume", str(run_dir / "last.pt"),
            "--future-force-target-mode", "endpoint",
            "--steps", "4",
            "--mode", "train",
            "--model", "contact",
        ])

    # Inference adapter denormalization: residual scales ONLY by std (stays exact zero mean under z-score!).
    ckpt = torch.load(run_dir / "best_contact_joint.pt", map_location="cpu", weights_only=False)
    adapter = RealRobotPolicyAdapter.from_checkpoint(ckpt, device="cpu")
    records = discover_real_robot_episodes(root, cfg)
    from force_aware_act.real_robot.reader import RawEpisode
    raw = RawEpisode(records[0].resolve(root), cfg)
    anchor = int(raw.valid_anchor_ns[-1])
    state_idx, _ = raw.observation_indices(anchor)
    obs = RealRobotObservation(
        anchor_ns=anchor,
        images=tuple(raw.images_at(anchor)),
        image_timestamps_ns=(anchor,) * len(cfg.camera_names),
        qpos=raw.qpos[state_idx],
        state_timestamp_ns=anchor,
        torque_timestamps_ns=raw.torque_timestamps_ns,
        torque_values=raw.force,
    )
    out = adapter.predict_prepared(adapter.prepare_snapshot(obs))
    assert out["pred_force"].shape == (4, 6)
    assert out["pred_force_residual"].shape == (4, 15, 6)
    assert out["pred_force_highrate"].shape == (4, 15, 6)
    assert out["pred_force_semantics"] == "interval_mean"
    np.testing.assert_allclose(out["pred_force_residual"].mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(out["pred_force_highrate"].mean(axis=1), out["pred_force"], atol=1e-5)
    capsys.readouterr()


def test_roles_v3_launcher_syntax_and_bounded_test_defaults(tmp_path):
    repo = Path(__file__).parents[1]
    launcher = repo / "scripts/training/train_wrench_roles_v3.sh"
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    conda_stub = tmp_path / "conda.sh"
    conda_stub.write_text("conda() { :; }\n")
    python_stub = tmp_path / "python"
    python_stub.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    python_stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "FORCEACT_CONDA_SH": str(conda_stub),
        "FORCEACT_DATA_ROOT": str(tmp_path),
        "FORCEACT_OUTPUT_ROOT": str(tmp_path / "out"),
    }
    args = json.loads(subprocess.check_output(["/bin/bash", str(launcher)], env=env, text=True))
    assert args[args.index("--mode") + 1] == "test"
    assert args[args.index("--force-architecture") + 1] == "roles_v3"
    assert args[args.index("--future-force-target-mode") + 1] == "interval_mean"
    assert args[args.index("--force-prediction-steps") + 1] == "10"

    args50 = json.loads(subprocess.check_output(["/bin/bash", str(launcher), "50ms", "train"], env=env, text=True))
    assert args50[args50.index("--mode") + 1] == "train"
    assert args50[args50.index("--force-prediction-steps") + 1] == "4"
