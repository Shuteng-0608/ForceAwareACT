"""Synthetic CLI integration tests for joint selection, phase metrics, and Stage-3 audit."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from force_aware_act.real_robot.checkpoint import read_checkpoint
from force_aware_act.real_robot.counterfactual_audit import (
    CounterfactualGuardrailConfig,
    audit_model_counterfactual,
    causal_last_force_norm_n,
    physical_zero_online_force,
)
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wrench_metrics_phase_split_is_causal_and_opt_in(tmp_path, monkeypatch):
    from force_aware_act.real_robot import training
    from force_aware_act.real_robot.evaluation import aggregate_episode_metrics

    fixture = _load_module(Path(__file__).with_name("test_real_robot_wrench6.py"), "js_wrench_fixture")
    fixture.episode(tmp_path)
    ds, stats, mc = fixture.dataset(tmp_path)
    # ds[0] has low force near episode start; ds[-1] has high force near episode end.
    batch = collate_high_rate_samples([ds[0], ds[-1]])
    norms = causal_last_force_norm_n(batch, stats)
    mid_threshold = float(norms.mean().item())
    assert norms[0] < mid_threshold < norms[1]

    # Give window 0 error 0.1 rad and window 1 error 0.5 rad.
    shift = torch.zeros_like(batch.action_chunk)
    shift[0] = 0.1 / torch.tensor(stats.action_std)
    shift[1] = 0.5 / torch.tensor(stats.action_std)
    outputs = {
        "pred_action": batch.action_chunk + shift,
        "pred_force": batch.future_force_target.clone(),
        "pred_force_highrate": batch.future_force_intervals.clone(),
    }
    monkeypatch.setattr(training, "deployment_predictions", lambda *a, **kw: outputs)
    model = torch.nn.Identity()
    model.config = mc

    # Legacy default (contact_force_threshold_n=None) stays completely unchanged.
    legacy = training.evaluate("contact", model, [batch], stats, "cpu")
    assert "action_free_mae_rad" not in legacy and "action_contact_mae_rad" not in legacy

    # Enabled phase split separates free (0.1 rad) vs contact (0.5 rad) cleanly.
    phased = training.evaluate("contact", model, [batch], stats, "cpu", contact_force_threshold_n=mid_threshold)
    assert phased["free_windows"] == 1 and phased["contact_windows"] == 1
    assert phased["action_free_mae_rad"] == pytest.approx(0.1, abs=1e-5)
    assert phased["action_contact_mae_rad"] == pytest.approx(0.5, abs=1e-5)
    agg = aggregate_episode_metrics({"ep0": phased, "ep1": phased})
    assert agg["episode_macro_action_free_mae_rad"] == pytest.approx(0.1, abs=1e-5)
    assert agg["episode_macro_action_contact_mae_rad"] == pytest.approx(0.5, abs=1e-5)
    assert agg["contact_windows"] == 2 and agg["free_windows"] == 2


def test_counterfactual_audit_detects_force_helpful_vs_force_blind_model(tmp_path):
    fixture = _load_module(Path(__file__).with_name("test_real_robot_wrench6.py"), "js_cf_fixture")
    fixture.episode(tmp_path)
    ds, stats, mc = fixture.dataset(tmp_path)
    batch = collate_high_rate_samples([ds[0], ds[-1]])
    norms = causal_last_force_norm_n(batch, stats)
    mid_thr = float(norms.mean().item())
    # Verify physical zero helper preserves padding mask and maps valid entries to -mean/std.
    zero_online = physical_zero_online_force(batch, stats)
    valid = ~batch.online_force_sample_padding_mask
    expected_zero = stats.normalize_force(torch.zeros(6))
    torch.testing.assert_close(zero_online[valid], expected_zero.expand_as(zero_online[valid]))
    if batch.online_force_sample_padding_mask.any():
        assert (zero_online[batch.online_force_sample_padding_mask] == 0).all()

    class ForceSensitiveMock(torch.nn.Module):
        def __init__(self, target_action, sensitive=True):
            super().__init__()
            self.config = mc
            self.target_action = target_action
            self.sensitive = sensitive
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, images, qpos, online_force, rel_time, sample_pad_mask, *args, **kwargs):
            # Measure deviation from physical zero force strictly on valid (unpadded) samples.
            valid_f = (~sample_pad_mask).unsqueeze(-1).to(online_force.dtype)
            diff = ((online_force - expected_zero.view(1, 1, 1, 6)).abs() * valid_f).sum(dim=(1, 2, 3)) / (valid_f.sum(dim=(1, 2, 3)) * 6.0).clamp_min(1.0)
            target = self.target_action[:online_force.shape[0]]
            if self.sensitive:
                # When real force is present (diff > 0.05), predict exact target; when zeroed, add 0.5 normalized error.
                err = torch.where(diff > 0.05, torch.zeros_like(diff), torch.full_like(diff, 0.5))
                pred = target + err.view(-1, 1, 1) + 0.0 * online_force.sum() * self.dummy
            else:
                # Force-blind model ignores online_force completely.
                pred = target + 0.01 + 0.0 * online_force.sum() * self.dummy
            return {"pred_action": pred}

    cfg = CounterfactualGuardrailConfig(
        loaded_force_threshold_n=mid_thr,
        free_force_threshold_n=mid_thr * 0.99,
        min_counterfactual_gain_rad=0.0,
        min_loaded_win_rate=0.5,
        min_loaded_response_l1_rad=0.0005,
        compute_jacobian=True,
        jacobian_max_windows=2,
        jacobian_probes=2,
    )
    good = audit_model_counterfactual("contact", ForceSensitiveMock(batch.action_chunk, True), [batch], stats, "cpu", guardrail=cfg)
    assert good["guardrail"]["passed"] is True
    assert good["loaded_counterfactual_gain_rad"] > 0.0
    assert good["loaded_win_rate"] == pytest.approx(1.0)
    assert good["loaded_response_l1_rad"] > 0.001
    assert good["jacobian_action_wrt_force_fro"] is not None

    blind = audit_model_counterfactual("contact", ForceSensitiveMock(batch.action_chunk, False), [batch], stats, "cpu", guardrail=cfg)
    assert blind["guardrail"]["passed"] is False
    assert blind["loaded_response_l1_rad"] == pytest.approx(0.0, abs=1e-9)


def test_train_real_robot_joint_selection_online_and_exact_resume(tmp_path, monkeypatch, capsys):
    repo = Path(__file__).parents[1]
    runner = _load_module(repo / "scripts/train_real_robot.py", "joint_sel_cli")
    fixture = _load_module(Path(__file__).with_name("test_real_robot_wrench6.py"), "js_cli_fixture")
    root = tmp_path / "data"
    for name in ("recording_a", "recording_b", "recording_c"):
        fixture.episode(root, name)
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(fixture.config().to_dict()))

    # Scripted trajectory (step 1..6):
    # step 1: early force min (force=1.0, moment=1.0), below min_step=2
    # step 2: locks phase ref (free=1.0, contact=1.0), passes gate -> slot 0 (score=1.0)
    # step 3: better action (0.85, free=0.85, contact=0.85), force=1.10 (+10%) -> slot 1 (score=0.85, gap=1)
    # step 4: best action (0.70, free=0.70, contact=0.70), force=1.35 (+35% > 20%) -> rejected by gate!
    # step 5: action=0.82 (free=0.82, contact=0.82), force=1.18 (+18%) -> passes gate! replaces slot 1 -> best_contact_joint=5
    # step 6: action=0.75, moment=1.40 (+40%) -> rejected by gate!
    sequence = [
        (1.20, 1.20, 1.20, 1.00, 1.00),
        (1.00, 1.00, 1.00, 1.05, 1.05),
        (0.85, 0.85, 0.85, 1.10, 1.10),
        (0.70, 0.70, 0.70, 1.35, 1.35),
        (0.82, 0.82, 0.82, 1.18, 1.15),
        (0.75, 0.75, 0.75, 1.15, 1.40),
    ]

    def tiny_model(*args, **kwargs):
        layer = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        return layer

    def advance_marker(kind, model, *args, **kwargs):
        with torch.no_grad():
            model.weight.add_(1)
        return {"loss_total": 0.1, "loss_action": 0.1}

    def fake_eval(kind, model, *args, contact_force_threshold_n=None, **kwargs):
        assert contact_force_threshold_n == pytest.approx(1.5)
        idx = int(model.weight.item()) - 1
        act, free, cont, force, moment = sequence[idx]
        return {
            "episode_macro_action_mae_rad": act,
            "episode_macro_action_free_mae_rad": free,
            "episode_macro_action_contact_mae_rad": cont,
            "episode_macro_force_endpoint_mae_n": force,
            "episode_macro_force_mae_n": force,
            "episode_macro_moment_endpoint_mae_nm": moment,
            "episode_macro_moment_mae_nm": moment,
        }

    monkeypatch.setattr(runner, "build_model", tiny_model)
    monkeypatch.setattr(runner, "build_optimizer", lambda model, _: torch.optim.AdamW(model.parameters()))
    monkeypatch.setattr(runner, "build_criterion", lambda *_: None)
    monkeypatch.setattr(runner, "train_step", advance_marker)
    monkeypatch.setattr(runner, "evaluate_episodes", fake_eval)

    def make_argv(out_dir: Path, steps: int, include_joint_flags: bool = True):
        base = [
            "--data-root", str(root), "--data-config", str(cfg_path), "--output-dir", str(out_dir),
            "--mode", "train", "--model", "contact", "--compact", "--device", "cpu", "--threads", "1",
            "--seed", "0", "--chunk-len", "3", "--batch-size", "2", "--steps", str(steps),
            "--train-sampling-mode", "episodic_uniform", "--validation-interval", "1", "--checkpoint-interval", "1",
            "--selection-metric", "episode_macro_action_mae_rad", "--validation-anchor-stride", "10",
            "--early-stop-metrics", "multi",
        ]
        if include_joint_flags:
            base += [
                "--joint-selection",
                "--joint-selection-min-step", "2",
                "--joint-selection-max-force-degradation", "0.20",
                "--joint-selection-max-moment-degradation", "0.20",
                "--joint-selection-contact-force-threshold-n", "1.5",
                "--joint-selection-top-k", "2",
                "--joint-selection-min-step-gap", "2",
            ]
        return base

    full_dir, resumed_dir = tmp_path / "full", tmp_path / "resumed"
    full_summary = runner.main(make_argv(full_dir, 6))
    runner.main(make_argv(resumed_dir, 3))
    resumed_summary = runner.main(
        make_argv(resumed_dir, 6, include_joint_flags=False) + ["--resume", str(resumed_dir / "last.pt")]
    )

    # Pure action best.pt picked degraded step 4; joint selection picked step 5!
    assert read_checkpoint(full_dir / "best.pt")["global_step"] == 4
    assert read_checkpoint(full_dir / "best_contact_joint.pt")["global_step"] == 5
    assert read_checkpoint(resumed_dir / "best_contact_joint.pt")["global_step"] == 5
    assert full_summary["joint_selection_best"]["step"] == 5
    assert resumed_summary["joint_selection_best"] == full_summary["joint_selection_best"]
    assert resumed_summary["joint_selection_state"] == full_summary["joint_selection_state"]
    assert (resumed_dir / "metrics.jsonl").read_text() == (full_dir / "metrics.jsonl").read_text()
    manifest = json.loads((full_dir / "joint_candidates" / "manifest.json").read_text())
    assert manifest["best"]["step"] == 5
    assert len(manifest["candidates"]) == 2
    assert {c["step"] for c in manifest["candidates"]} == {3, 5}
    capsys.readouterr()
