"""Role isolation, causal inference, loss equivalence and checkpoint compatibility."""
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples
from force_aware_act.act_aligned_training.high_rate_losses import (
    masked_interval_balanced_high_rate_l1_loss, masked_optional_l1_loss,
)
from force_aware_act.models.act_aligned.config import (
    ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION, ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
)
from force_aware_act.models.act_aligned.role_force import RoleForceEncoder, RoleForceHeads, WRENCH_ROLES
from force_aware_act.real_robot.evaluation import evaluate_episodes
from force_aware_act.real_robot.training import (
    build_model, make_model_config, forward_training, deployment_predictions,
    build_criterion, RealRobotOptimizationConfig,
)

ROOT = Path(__file__).parents[1]


def fixture_module():
    spec = importlib.util.spec_from_file_location("role_raw_fixture", Path(__file__).with_name("test_real_robot_wrench6.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def role_config(history_ms=10):
    cfg = fixture_module().config()
    if history_ms == 50:
        cfg = replace(cfg, history_interval_ms=50, history_max_samples_per_interval=20)
    return make_model_config("contact", cfg, compact=True, chunk_len=20, pretrained=False,
        force_prediction_steps=20, strict_force_horizon=True, force_architecture="roles")


@pytest.mark.parametrize("history_ms", [10, 50])
def test_role_encoder_isolation_padding_and_shared_future_capacity(history_ms):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    cfg = role_config(history_ms)
    encoder = RoleForceEncoder(cfg).eval()
    h, s = cfg.max_online_force_intervals, cfg.online_force_sample_capacity
    values = torch.randn(2, h, s, 6)
    times = torch.arange(s).float().expand(2, h, s) / 300
    mask = torch.zeros(2, h, s, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1, ::2] = True  # Non-suffix gaps must also be ignored.
    intervals = mask.all(-1)
    args = (times, mask, intervals)
    reference = encoder(values, *args, sample_capacity=s)
    assert reference.shape == (2, h, cfg.d_model)
    assert reference[:, 0].count_nonzero() == 0
    damaged = values.masked_fill(mask.unsqueeze(-1), float("nan"))
    missing_times = times.masked_fill(mask, float("nan"))
    torch.testing.assert_close(reference, encoder(damaged, missing_times, mask, intervals, sample_capacity=s))
    before = encoder.encode_roles(values, *args, sample_capacity=s)
    changed = values.clone()
    changed[..., 2] += 7
    after = encoder.encode_roles(changed, *args, sample_capacity=s)
    for name in ("lateral", "moment"):
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
    assert not torch.equal(before["axial"], after["axial"])
    assert len({id(p) for m in encoder.branches.values() for p in m.parameters()}) == sum(
        len(list(m.parameters())) for m in encoder.branches.values())
    # The same instance handles the future's smaller capacity in the 50 ms case.
    future = torch.randn(2, 20, cfg.max_force_samples_per_interval, 6)
    fm = torch.zeros(future.shape[:3], dtype=torch.bool)
    assert encoder(future, torch.zeros_like(fm, dtype=torch.float), fm, fm.all(-1)).shape == (2, 20, cfg.d_model)
    reference.square().mean().backward()
    for branch in encoder.branches.values():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())


def test_role_heads_keep_signed_channel_order_and_both_resolutions():
    cfg = role_config()
    heads = RoleForceHeads(cfg)
    with torch.no_grad():
        for parameter in heads.parameters():
            parameter.zero_()
        values = torch.tensor([-3., 2., -1., .1, -.2, .3])
        for name, start, end in WRENCH_ROLES:
            heads.endpoint_heads[name].bias.copy_(values[start:end])
            heads.interval_heads[name].bias.copy_(values[start:end].repeat(cfg.max_force_samples_per_interval))
    outputs = heads(torch.randn(2, 20, cfg.d_model))
    torch.testing.assert_close(outputs["pred_force"], values.expand(2, 20, 6))
    torch.testing.assert_close(outputs["pred_force_highrate"], values.expand(2, 20, 8, 6))


@pytest.mark.parametrize("highrate", [False, True])
def test_role_weighting_is_exactly_existing_loss_and_gradient(highrate):
    torch.manual_seed(12)
    shape = (2, 4, 8, 6) if highrate else (2, 4, 6)
    prediction = torch.randn(shape, requires_grad=True)
    target = torch.randn(shape)
    mask = torch.rand(shape[:-1]) < .4
    mask[0, 0] = True
    target = target.masked_fill(mask.unsqueeze(-1), float("nan"))
    def loss(pred, truth):
        if highrate:
            return masked_interval_balanced_high_rate_l1_loss(pred, truth, mask, mask.all(-1), name="test")
        return masked_optional_l1_loss(pred, truth, mask, name="test")
    original = loss(prediction, target)
    grouped = sum((end-start)/6 * loss(prediction[..., start:end], target[..., start:end])
                  for _, start, end in WRENCH_ROLES)
    torch.testing.assert_close(original, grouped)
    torch.testing.assert_close(torch.autograd.grad(original, prediction, retain_graph=True)[0],
                               torch.autograd.grad(grouped, prediction)[0])


@pytest.mark.parametrize("history_ms", [10, 50])
def test_contact_role_policy_gradients_causality_evaluation_and_reload(tmp_path, history_ms):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    fixture = fixture_module()
    fixture.episode(tmp_path)
    data_cfg = fixture.config()
    if history_ms == 50:
        data_cfg = replace(data_cfg, history_interval_ms=50, history_max_samples_per_interval=20)
    dataset, stats, _ = fixture.dataset(tmp_path, data_cfg)
    cfg = role_config(history_ms)
    batch = collate_high_rate_samples([dataset[10], dataset[-1]])
    model = build_model("contact", asdict(cfg))
    criterion = build_criterion("contact", RealRobotOptimizationConfig())
    calls = []
    handle = model.high_rate_force_encoder.register_forward_hook(lambda *args: calls.append(id(args[0])))
    outputs, losses = forward_training("contact", model, criterion, batch)
    handle.remove()
    assert calls == [id(model.high_rate_force_encoder)] * 2
    assert outputs["z_contact"].shape == (2, 32)
    assert outputs["contact_latent_source"] == "posterior"
    assert outputs["pred_force"].shape == (2, 20, 6)
    assert outputs["pred_force_highrate"].shape == (2, 20, 8, 6)
    for group in ("lateral_force", "axial_force", "moment"):
        assert not losses[f"loss_{group}_xyz"].requires_grad
    losses["loss_prior_match"].backward(retain_graph=True)
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("contact_prior."))
    model.zero_grad(set_to_none=True)
    losses["loss_total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for name, _, _ in WRENCH_ROLES:
        for module in (model.high_rate_force_encoder.branches[name], model.force_head.adapters[name],
                       model.force_head.endpoint_heads[name], model.force_head.interval_heads[name]):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    model.eval()
    predicted = deployment_predictions("contact", model, batch, contact_latent_mode="prior_mean")
    corrupted = replace(batch, action_chunk=torch.full_like(batch.action_chunk, float("nan")),
        future_force_intervals=torch.full_like(batch.future_force_intervals, float("nan")),
        future_force_target=torch.full_like(batch.future_force_target, float("nan")))
    repeated = deployment_predictions("contact", model, corrupted, contact_latent_mode="prior_mean")
    restored = build_model("contact", asdict(cfg), initialize_pretrained=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    reloaded = deployment_predictions("contact", restored, batch, contact_latent_mode="prior_mean")
    for key in ("pred_action", "pred_force", "pred_force_highrate"):
        torch.testing.assert_close(predicted[key], repeated[key], rtol=0, atol=0)
        torch.testing.assert_close(predicted[key], reloaded[key], rtol=0, atol=0)
    evaluated = evaluate_episodes("contact", model, dataset,
        {dataset.episodes[0].episode_id: [10, len(dataset)-1]}, stats, "cpu", 2, contact_latent_mode="prior_mean")
    for prefix in ("", "episode_macro_"):
        for endpoint in ("", "_endpoint"):
            key = prefix + "force" + endpoint + "_mae_n"
            assert evaluated[key] == pytest.approx(
                2/3 * evaluated[prefix + "lateral_force" + endpoint + "_mae_n"]
                + 1/3 * evaluated[prefix + "axial_force" + endpoint + "_mae_n"])


def test_architecture_validation_and_legacy_checkpoint_shape():
    fixture = fixture_module()
    legacy = make_model_config("contact", fixture.config(), compact=True, chunk_len=20)
    old = build_model("contact", asdict(legacy))
    assert "force_head.weight" in old.state_dict()
    assert "high_rate_force_head.weight" in old.state_dict()
    build_model("contact", asdict(legacy)).load_state_dict(old.state_dict(), strict=True)
    for kind in ("act", "dual-zero"):
        with pytest.raises(ValueError, match="requires contact"):
            make_model_config(kind, fixture.config(), force_architecture="roles")
    with pytest.raises(ValueError, match="six sensor"):
        replace(role_config(), force_dim=3)
    with pytest.raises(ValueError, match="only supported for contact"):
        build_model("motion", asdict(role_config()))


def test_launcher_defaults_to_bounded_test_and_delegates_original_profile(tmp_path):
    script = ROOT / "scripts/training/train_x14y08_wrench_roles.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    stub = tmp_path / "bash"
    stub.write_text("#!/usr/bin/env python3\nimport json,sys,os\nprint(json.dumps([sys.argv[1:],os.environ['FORCEACT_OUTPUT_ROOT']]))\n")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    env.pop("FORCEACT_OUTPUT_ROOT", None)
    for supplied, expected in (([], ["wrench6", "10", "test"]), (["train", "50"], ["wrench6", "50", "train"])):
        args, output = json.loads(subprocess.check_output(["/bin/bash", str(script), *supplied], env=env, text=True))
        assert args[0].endswith("train_x14y08_contact_prior.sh")
        assert args[1:4] == expected
        assert args[4:] == ["--force-architecture", "roles"]
        assert "wrench_roles_prior" in output


def test_cli_resume_inherits_role_architecture_and_rejects_switch(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("role_cli_fixture", Path(__file__).with_name("test_real_robot_multi_metric_cli.py"))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    runner, args = helper.setup(tmp_path, monkeypatch, "contact", 6)
    output = tmp_path / "run"
    # The fixture uses tiny scripted states: this tests CLI identity, not training.
    runner.main(args(output, 2) + ["--force-architecture", "roles", "--contact-latent-mode", "prior_mean"])
    result = runner.main(args(output, 3, explicit=False) + ["--resume", str(output / "last.pt")])
    assert result["completed_steps"] == 3
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["model_config"]["architecture_version"] == ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION
    assert manifest["run_config"]["contact_latent_config"]["evaluation"] == "prior_mean"
    assert set(manifest["run_config"]["validation_objectives"]["metrics"]) == {"action", "force", "moment"}
    with pytest.raises(ValueError, match="model_config"):
        runner.main(args(output, 4) + ["--resume", str(output / "last.pt"), "--force-architecture", "joint"])
    capsys.readouterr()


@pytest.mark.parametrize("history_ms", [10, 50])
def test_motion_roles_action_only_latent_gradients_and_reload(tmp_path, history_ms):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    fixture = fixture_module()
    fixture.episode(tmp_path)
    data_cfg = fixture.config()
    if history_ms == 50:
        data_cfg = replace(data_cfg, history_interval_ms=50, history_max_samples_per_interval=20)
    dataset, _, _ = fixture.dataset(tmp_path, data_cfg)
    cfg = make_model_config("motion", data_cfg, compact=True, chunk_len=20, pretrained=False,
        force_prediction_steps=20, strict_force_horizon=True, force_architecture="roles")
    assert cfg.architecture_version == ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION
    assert cfg.checkpoint_metadata()["motion_posterior_layout"] == "official_action_only"
    batch = collate_high_rate_samples([dataset[10], dataset[-1]])
    model = build_model("motion", asdict(cfg)).eval()
    assert not hasattr(model, "contact_prior")
    criterion = build_criterion("motion", RealRobotOptimizationConfig())
    calls = []
    handle = model.high_rate_force_encoder.register_forward_hook(lambda *args: calls.append(1))
    outputs, losses = forward_training("motion", model, criterion, batch, sample_posterior=False)
    handle.remove()
    assert calls == [1]  # Future force is never encoded into the posterior.
    assert outputs["z_motion"].shape == (2, 32)
    assert "loss_prior_match" not in losses
    losses["loss_total"].backward()
    for role, _, _ in WRENCH_ROLES:
        for module in (model.high_rate_force_encoder.branches[role], model.force_head.adapters[role],
                       model.force_head.endpoint_heads[role], model.force_head.interval_heads[role]):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    changed = replace(batch, future_force_intervals=batch.future_force_intervals + 123,
        future_force_target=batch.future_force_target + 123)
    again, changed_losses = forward_training("motion", model, criterion, changed, sample_posterior=False)
    assert changed_losses["loss_force"] > losses["loss_force"]
    for key in ("mu_motion", "logvar_motion", "pred_action", "pred_force", "pred_force_highrate"):
        torch.testing.assert_close(outputs[key], again[key], rtol=0, atol=0)
    actual = deployment_predictions("motion", model, batch)
    assert actual["z_motion"].count_nonzero() == 0
    restored = build_model("motion", asdict(cfg), initialize_pretrained=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    reloaded = deployment_predictions("motion", restored, batch)
    for key in ("pred_action", "pred_force", "pred_force_highrate"):
        torch.testing.assert_close(actual[key], reloaded[key], rtol=0, atol=0)


def test_motion_launcher_keeps_baseline_and_history_profiles(tmp_path):
    script = ROOT / "scripts/training/train_x14y08_wrench_roles_motion.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    stub = tmp_path / "bash"
    stub.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    for history in (10, 50):
        args = json.loads(subprocess.check_output(["/bin/bash", str(script), "train", str(history)], env=env, text=True))
        assert args[-2:] == ["--force-architecture", "roles"]
        assert "--contact-latent-mode" not in args
        assert "motion" in args and "wrench_roles_motion" in args[args.index("--output-dir")+1]
        assert args[0].endswith("history50ms.sh" if history == 50 else "wrench6.sh")
