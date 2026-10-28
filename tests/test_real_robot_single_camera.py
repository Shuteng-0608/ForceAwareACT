"""Selected-camera data and frozen-anchor comparison contracts."""

import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from force_aware_act.real_robot import (
    RawEpisode, RealRobotHighRateDataset, compute_real_robot_normalization_stats,
    discover_real_robot_episodes,
)
from force_aware_act.real_robot.anchor_manifest import (
    freeze_anchor_manifest, anchor_manifest_contract, restrict_dataset_anchors,
)
from force_aware_act.real_robot.checkpoint import source_fingerprint
from force_aware_act.real_robot.training import make_model_config
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples


def helpers():
    spec = importlib.util.spec_from_file_location(
        "single_camera_fixtures", Path(__file__).with_name("test_real_robot_cli.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("names", [(), ("d455", "d455"), ("",), ("a/b",), ("a", "b", "c")])
def test_invalid_selected_camera_names(names):
    config, _ = helpers()._raw_fixture_helpers()
    with pytest.raises(ValueError, match="camera names"):
        config(camera_names=names)


def fixture(tmp_path):
    config, write = helpers()._raw_fixture_helpers()
    path = write(tmp_path)
    dual = config()
    records = discover_real_robot_episodes(tmp_path, dual)
    frozen = freeze_anchor_manifest(tmp_path, records, dual,
                                   {record.episode_id: source_fingerprint(record.resolve(tmp_path))
                                    for record in records})
    return path, dual, records, frozen


def test_single_camera_never_opens_unused_rgb_or_timestamps_and_preserves_order(tmp_path):
    path, dual, records, frozen = fixture(tmp_path)
    # Simulate a file whose camera metadata names an unavailable unused camera.
    with h5py.File(path, "r+") as f:
        del f["observations/images/d405"]
        del f["timestamps/d405"]
    single = replace(dual, camera_names=("d455",))
    raw = RawEpisode(path, single)
    assert "d405" not in raw.timestamps
    assert len(raw.images_at(int(raw.valid_anchor_ns[2]))) == 1
    stats = compute_real_robot_normalization_stats(tmp_path, records, single)
    cfg = make_model_config("contact", single, compact=True, chunk_len=100, pretrained=False)
    ds = RealRobotHighRateDataset(tmp_path, records, stats, cfg, single)
    restrict_dataset_anchors(ds, frozen)
    batch = collate_high_rate_samples([ds[0], ds[1]])
    assert batch.images.shape == (2, 1, 3, 2, 3)
    assert batch.action_chunk.shape == (2, 100, 7)
    with pytest.raises(KeyError):
        RawEpisode(path, dual)


def test_camera_selection_rejects_missing_metadata_and_duplicate_raw_names(tmp_path):
    path, dual, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="missing"):
        RawEpisode(path, replace(dual, camera_names=("missing",)))
    with h5py.File(path, "r+") as f:
        f["metadata/camera_names"][:] = np.asarray([b"d455", b"d455"])
    with pytest.raises(ValueError, match="distinct"):
        RawEpisode(path, replace(dual, camera_names=("d455",)))


def test_frozen_anchors_keep_original_indices_and_sampler_counts(tmp_path):
    path, dual, records, frozen = fixture(tmp_path)
    single = replace(dual, camera_names=("d455",))
    stats = compute_real_robot_normalization_stats(tmp_path, records, single)
    cfg = make_model_config("contact", single, compact=True, chunk_len=100, pretrained=False)
    ds = RealRobotHighRateDataset(tmp_path, records, stats, cfg, single)
    before = len(ds)
    expected = RawEpisode(path, dual).valid_anchor_indices
    restrict_dataset_anchors(ds, frozen)
    assert before > len(ds) == len(expected)
    assert ds.index == tuple((0, int(i)) for i in expected)
    np.testing.assert_array_equal(ds.raw_episodes[0].valid_anchor_indices, expected)
    assert anchor_manifest_contract(json.loads(json.dumps(frozen))) == anchor_manifest_contract(frozen)
    changed = copy.deepcopy(frozen)
    changed["episodes"]["demo"]["anchor_grid_indices"] = expected[1:].tolist()
    assert anchor_manifest_contract(changed)["sha256"] != anchor_manifest_contract(frozen)["sha256"]


@pytest.mark.parametrize("damage", ["time", "duplicate", "invalid", "missing"])
def test_frozen_anchors_reject_mismatches(tmp_path, damage):
    _, dual, records, frozen = fixture(tmp_path)
    stats = compute_real_robot_normalization_stats(tmp_path, records, dual)
    ds = RealRobotHighRateDataset(tmp_path, records, stats,
        make_model_config("contact", dual, compact=True, chunk_len=100, pretrained=False), dual)
    row = frozen["episodes"]["demo"]
    if damage == "time":
        row["first_anchor_log_ns"] += 1
    elif damage == "duplicate":
        row["anchor_grid_indices"] += row["anchor_grid_indices"][-1:]
    elif damage == "invalid":
        row["anchor_grid_indices"] += [1000]
    else:
        frozen["episodes"] = {"other": row}
        frozen["source_fingerprints"] = {"other": frozen["source_fingerprints"]["demo"]}
    before = ds.index
    with pytest.raises(ValueError, match="anchor|episode"):
        restrict_dataset_anchors(ds, frozen)
    assert ds.index == before


def test_single_camera_cli_checkpoint_resume_and_anchor_identity(tmp_path, capsys):
    module = helpers()
    config, write = module._raw_fixture_helpers()
    data = tmp_path / "data"
    for name in ("train", "validation"):
        write(data, name)
    dual = config()
    records = discover_real_robot_episodes(data, dual)
    frozen = freeze_anchor_manifest(data, records, dual,
        {record.episode_id: source_fingerprint(record.resolve(data)) for record in records})
    anchor_path = tmp_path / "anchors.json"
    anchor_path.write_text(json.dumps(frozen))
    config_path = tmp_path / "single.json"
    config_path.write_text(json.dumps(replace(dual, camera_names=("d455",)).to_dict()))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_episode_ids": ["train"], "validation_episode_ids": ["validation"]}))
    out = tmp_path / "out"
    args = ["--mode", "test", "--model", "act", "--data-root", str(data),
            "--data-config", str(config_path), "--split", str(split),
            "--output-dir", str(out), "--chunk-len", "100", "--batch-size", "1",
            "--compact", "--no-pretrained", "--device", "cpu", "--threads", "1",
            "--validation-anchor-stride", "10", "--selection-metric", "episode_macro_action_mae_rad"]
    runner = module._runner()
    result = runner.main(args + ["--steps", "1", "--anchor-manifest", str(anchor_path)])
    assert result["checkpoint_round_trip"] == "passed"
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["model_config"]["num_cameras"] == 1 and m["model_config"]["chunk_len"] == 100
    assert m["run_config"]["anchor_selection"] == anchor_manifest_contract(frozen)
    with pytest.raises(ValueError, match="anchor-manifest"):
        runner.main(args + ["--steps", "2", "--resume", str(out / "last.pt")])
    result = runner.main(args + ["--steps", "2", "--anchor-manifest", str(anchor_path),
                                 "--resume", str(out / "last.pt")])
    assert result["completed_steps"] == 2 and result["checkpoint_round_trip"] == "passed"
    payload = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    payload["run_config"]["anchor_selection"]["sha256"] = "changed"
    torch.save(payload, tmp_path / "tampered.pt")
    with pytest.raises(ValueError, match="anchor-manifest"):
        runner.main(args + ["--steps", "3", "--anchor-manifest", str(anchor_path),
                            "--resume", str(tmp_path / "tampered.pt")])
    capsys.readouterr()


def test_freeze_cli_checks_source_identity_and_refuses_overwrite(tmp_path, capsys):
    _, dual, records, frozen = fixture(tmp_path / "data")
    script = Path(__file__).parents[1] / "scripts/freeze_real_robot_anchors.py"
    spec = importlib.util.spec_from_file_location("freeze_anchors_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"data_config": dual.to_dict(),
        "source_fingerprints": frozen["source_fingerprints"],
        "run_config": {"train_episode_valid_anchors": {"demo": 40}}}))
    output = tmp_path / "anchors.json"
    args = ["--data-root", str(tmp_path / "data"), "--reference-run-manifest", str(reference)]
    module.main(args + ["--output", str(output)])
    assert anchor_manifest_contract(json.loads(output.read_text())) == anchor_manifest_contract(frozen)
    with pytest.raises(ValueError, match="already exists"):
        module.main(args + ["--output", str(output)])
    damaged = json.loads(reference.read_text())
    damaged["source_fingerprints"]["demo"]["sha256"] = "changed"
    reference.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="fingerprints"):
        module.main(args + ["--output", str(tmp_path / "rejected.json")])
    capsys.readouterr()


@pytest.mark.parametrize("history_ms", [10, 50])
def test_contact_zero_single_camera_short_force_horizon_and_no_future_inputs(tmp_path, history_ms):
    from dataclasses import asdict
    from force_aware_act.real_robot.training import (
        build_model, build_criterion, forward_training, deployment_predictions,
        RealRobotOptimizationConfig,
    )
    spec = importlib.util.spec_from_file_location(
        "single_camera_wrench", Path(__file__).with_name("test_real_robot_wrench6.py"))
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    path = fixture.episode(tmp_path)
    cfg = replace(fixture.config(), camera_names=("d455",))
    if history_ms == 50:
        cfg = replace(cfg, history_interval_ms=50, history_max_samples_per_interval=20)
    # A selected-camera policy may not depend on the unselected camera stream.
    with h5py.File(path, "r+") as f:
        del f["observations/images/d405"]
        del f["timestamps/d405"]
    records = discover_real_robot_episodes(tmp_path, cfg)
    stats = compute_real_robot_normalization_stats(tmp_path, records, cfg)
    mc = make_model_config("contact", cfg, compact=True, chunk_len=100,
        force_prediction_steps=20, strict_force_horizon=True, pretrained=False)
    ds = RealRobotHighRateDataset(tmp_path, records, stats, mc, cfg)
    batch = collate_high_rate_samples([ds[0], ds[1]])
    assert batch.images.shape == (2, 1, 3, 2, 3)
    assert batch.online_force_intervals.shape == (2, 20 if history_ms == 10 else 4,
                                                8 if history_ms == 10 else 20, 6)
    model = build_model("contact", asdict(mc), initialize_pretrained=False)
    outputs, losses = forward_training("contact", model,
        build_criterion("contact", RealRobotOptimizationConfig()), batch, sample_posterior=False)
    assert outputs["pred_action"].shape == (2, 100, 7)
    assert outputs["pred_force"].shape == (2, 20, 6)
    assert outputs["pred_force_highrate"].shape == (2, 20, 8, 6)
    losses["loss_total"].backward()
    assert model.high_rate_force_encoder.input_projection.weight.grad.abs().sum() > 0
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        first = deployment_predictions("contact", model, batch, contact_latent_mode="zero")
        changed = replace(batch, action_chunk=torch.full_like(batch.action_chunk, float("nan")),
                          future_force_intervals=torch.full_like(batch.future_force_intervals, float("nan")))
        second = deployment_predictions("contact", model, changed, contact_latent_mode="zero")
    assert first["contact_latent_source"] == "zero"
    torch.testing.assert_close(first["pred_action"], second["pred_action"], rtol=0, atol=0)
    torch.testing.assert_close(first["pred_force"], second["pred_force"], rtol=0, atol=0)
