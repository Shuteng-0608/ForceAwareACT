#!/usr/bin/env python3
"""Offline read-only Stage-1/2/3 checkpoint selector and counterfactual verifier.

Works both on:
1. New runs trained with ``--joint-selection`` (reads ``joint_candidates/manifest.json``
   and runs Stage-3 loaded-anchor counterfactual verification on the Top-K slots).
2. Existing historical runs without ``joint_candidates/`` (scans saved ``.pt``
   checkpoints + ``metrics.jsonl``, applies Stage-1 force/moment relative
   degradation gating + Stage-2 ranking across saved checkpoints, and runs
   Stage-3 loaded-anchor counterfactual verification on the Top-K survivors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from force_aware_act.act_aligned_training.normalization import NormalizationStats
from force_aware_act.models.act_aligned import ACTAlignedHighRateConfig
from force_aware_act.real_robot.anchor_manifest import restrict_dataset_anchors
from force_aware_act.real_robot.checkpoint import read_checkpoint
from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.counterfactual_audit import (
    CounterfactualGuardrailConfig,
    audit_models_counterfactual,
)
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.evaluation import batches_for_indices, fixed_indices
from force_aware_act.real_robot.joint_selection import (
    JointSelectionConfig,
    JointSelectionController,
    gated_metric_names,
)
from force_aware_act.real_robot.multi_metric_control import validation_objectives
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.training import build_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_STEP_RE = re.compile(r"step_(\d+)\.pt$")


def _discover_saved_checkpoints(run_dir: Path) -> dict[int, list[Path]]:
    """Map global_step -> list of existing .pt paths without loading milestone weights."""
    known_steps: dict[Path, int] = {}
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text())
            if "completed_steps" in summary and (run_dir / "last.pt").is_file():
                known_steps[(run_dir / "last.pt").resolve()] = int(summary["completed_steps"])
            for item in (summary.get("best_checkpoints") or {}).values():
                if isinstance(item, dict) and item.get("checkpoint") and item.get("step") is not None:
                    p = (run_dir / item["checkpoint"]).resolve()
                    if p.is_file():
                        known_steps[p] = int(item["step"])
        except Exception:
            pass
    jc_manifest = run_dir / "joint_candidates" / "manifest.json"
    if jc_manifest.is_file():
        try:
            jc = json.loads(jc_manifest.read_text())
            for item in jc.get("candidates") or []:
                p = (run_dir / item["slot_checkpoint"]).resolve()
                if p.is_file():
                    known_steps[p] = int(item["step"])
        except Exception:
            pass

    patterns = [
        (run_dir / "joint_candidates").glob("*.pt"),
        run_dir.glob("*.pt"),
        (run_dir / "decisions").glob("*/best.pt"),
        (run_dir / "decisions").glob("*/best_*.pt"),
    ]
    seen_inodes: set[tuple[int, int]] = set()
    by_step: dict[int, list[Path]] = {}
    for group in patterns:
        for path in sorted(group):
            if not path.is_file():
                continue
            st = path.stat()
            inode_key = (st.st_dev, st.st_ino)
            if inode_key in seen_inodes:
                continue
            seen_inodes.add(inode_key)
            resolved = path.resolve()
            step = known_steps.get(resolved)
            if step is None:
                m = _STEP_RE.search(path.name)
                if m:
                    step = int(m.group(1))
            if step is None:
                try:
                    payload = torch.load(path, map_location="cpu", weights_only=False)
                    step = int(payload["global_step"])
                except Exception:
                    continue
            by_step.setdefault(step, []).append(path)
    return by_step


def _objective_values_from_row(evaluated: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, spec in objectives["metrics"].items():
        values[name] = sum(float(evaluated[key]) * float(weight) for key, weight in spec["components"].items())
    return values


def _collect_candidates_from_manifest(run_dir: Path, top_k: int) -> list[dict[str, Any]] | None:
    manifest_path = run_dir / "joint_candidates" / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("candidates", [])[:top_k]
    result = []
    for rank, item in enumerate(entries, 1):
        ckpt_path = run_dir / item["slot_checkpoint"]
        if not ckpt_path.is_file():
            continue
        result.append({
            "rank": rank,
            "source": "joint_candidates_manifest",
            "checkpoint_path": str(ckpt_path),
            "step": int(item["step"]),
            "epoch": int(item["epoch"]),
            "score": float(item["score"]),
            "score_mode": item["score_mode"],
            "action_mae_rad": float(item["action_mae_rad"]),
            "action_free_mae_rad": item.get("action_free_mae_rad"),
            "action_contact_mae_rad": item.get("action_contact_mae_rad"),
            "gated_values": item["gated_values"],
            "gated_rel_degradation": item.get("gated_rel_degradation_current", item.get("gated_rel_degradation_at_selection")),
        })
    return result


def _collect_candidates_retrospective(
    run_dir: Path,
    manifest: dict[str, Any],
    config: JointSelectionConfig,
    *,
    include_best_action_reference: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrospectively apply Stage-1/2 gating to all saved checkpoints of a historical run."""
    model_kind = manifest["model_kind"]
    force_rep = manifest["data_config"]["force_representation"]
    objectives = manifest["run_config"].get("validation_objectives") or validation_objectives(
        model_kind, force_rep, "episode_macro_action_mae_rad"
    )
    gated = gated_metric_names(model_kind, force_rep)

    # First replay full metrics.jsonl to find true running/global force & moment minima
    # and the full theoretical online trajectory, while also indexing validation rows by step.
    rows_by_step: dict[int, tuple[dict[str, Any], dict[str, float], int]] = {}
    replay_controller = JointSelectionController(config, gated)
    best_action_step = None
    best_action_val = float("inf")

    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"missing metrics.jsonl in {run_dir}")
    with metrics_path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            evaluated = row.get("held_out_validation")
            if not evaluated:
                continue
            step = int(row["step"])
            epoch = int(row.get("sampling_epoch", 0))
            obj_vals = _objective_values_from_row(evaluated, objectives)
            rows_by_step[step] = (evaluated, obj_vals, epoch)
            replay_controller.update(evaluated, obj_vals, completed_epochs=epoch, step=step)
            act_val = float(evaluated["episode_macro_action_mae_rad"])
            if act_val < best_action_val:
                best_action_val = act_val
                best_action_step = step

    saved_by_step = _discover_saved_checkpoints(run_dir)
    global_min = {name: replay_controller.running_min[name]["value"] for name in gated}

    # Score every saved checkpoint whose step appears in metrics.jsonl.
    saved_eligible: list[dict[str, Any]] = []
    saved_rejected: list[dict[str, Any]] = []
    for step in sorted(saved_by_step):
        if step not in rows_by_step:
            continue
        evaluated, obj_vals, epoch = rows_by_step[step]
        rel_deg = {
            name: (obj_vals[name] - global_min[name]) / global_min[name] if global_min[name] > 0 else 0.0
            for name in gated
        }
        passed = (
            step >= config.min_step
            and all(rel_deg[name] <= config.max_degradation_for(name) for name in gated)
        )
        ckpt_path = saved_by_step[step][0]
        entry = {
            "source": "retrospective_saved_checkpoints",
            "checkpoint_path": str(ckpt_path),
            "step": step,
            "epoch": epoch,
            "score": float(evaluated["episode_macro_action_mae_rad"]),
            "score_mode": "global_action_retrospective",
            "action_mae_rad": float(evaluated["episode_macro_action_mae_rad"]),
            "action_free_mae_rad": evaluated.get("episode_macro_action_free_mae_rad"),
            "action_contact_mae_rad": evaluated.get("episode_macro_action_contact_mae_rad"),
            "gated_values": obj_vals,
            "gated_rel_degradation": rel_deg,
            "stage1_passed": passed,
        }
        if passed:
            saved_eligible.append(entry)
        else:
            saved_rejected.append(entry)

    saved_eligible.sort(key=lambda item: (item["score"], item["step"]))
    selected = []
    for item in saved_eligible:
        if all(abs(item["step"] - prev["step"]) >= config.min_candidate_step_gap for prev in selected):
            selected.append(item)
        if len(selected) >= config.top_k:
            break
    for rank, item in enumerate(selected, 1):
        item["rank"] = rank

    # Optionally attach the legacy pure-action best.pt as a reference diagnostic (clearly flagged).
    if include_best_action_reference and best_action_step is not None and best_action_step in saved_by_step:
        if all(item["step"] != best_action_step for item in selected):
            ref = next((r for r in saved_rejected if r["step"] == best_action_step), None)
            if ref is not None:
                ref_copy = dict(ref, rank=None, source="legacy_action_best_reference")
                selected.append(ref_copy)

    meta = {
        "theoretical_online_best": replay_controller.best,
        "theoretical_online_top_k": replay_controller.candidates,
        "global_running_min": replay_controller.running_min,
        "legacy_best_action_step": best_action_step,
        "legacy_best_action_mae_rad": best_action_val,
        "saved_steps_total": sorted(saved_by_step),
        "saved_steps_eligible": [item["step"] for item in saved_eligible],
        "saved_steps_rejected": [item["step"] for item in saved_rejected],
    }
    return selected, meta


def _build_validation_batches(
    run_dir: Path,
    manifest: dict[str, Any],
    data_root: Path,
    *,
    validation_stride: int | None,
    batch_size: int,
    anchor_manifest_path: Path | None,
):
    data_config = RealRobotDataConfig.from_dict(manifest["data_config"])
    normalization = NormalizationStats.from_dict(manifest["normalization"])
    records = discover_real_robot_episodes(data_root, data_config)
    by_id = {r.episode_id: r for r in records}
    val_ids = manifest["split_manifest"]["validation_episode_ids"]
    val_records = tuple(by_id[eid] for eid in val_ids)
    model_cfg = ACTAlignedHighRateConfig(**manifest["model_config"])
    dataset = RealRobotHighRateDataset(data_root, val_records, normalization, model_cfg, data_config)
    if anchor_manifest_path is not None:
        frozen_anchors = json.loads(anchor_manifest_path.read_text())
        restrict_dataset_anchors(dataset, frozen_anchors)
    saved_val_indices = run_dir / "validation_indices.json"
    if validation_stride is None and anchor_manifest_path is None and saved_val_indices.is_file():
        frozen = json.loads(saved_val_indices.read_text())
        lookup = {
            (dataset.episodes[ep_i].episode_id, int(grid)): loc
            for loc, (ep_i, grid) in enumerate(dataset.index)
        }
        flat_indices = []
        for entry in frozen["entries"]:
            key = (entry["episode_id"], int(entry["anchor_grid_index"]))
            if key not in lookup:
                raise ValueError(f"saved validation anchor missing from dataset: {key}")
            loc = lookup[key]
            ep_i, grid = dataset.index[loc]
            actual_ns = int(dataset.raw_episodes[ep_i].anchor_timestamps_ns[grid])
            if actual_ns != int(entry["anchor_log_ns"]):
                raise ValueError(f"saved validation anchor timestamp mismatch for {key}")
            flat_indices.append(loc)
        stride = int(frozen.get("stride", 1))
        return dataset, normalization, flat_indices, stride, batch_size
    stride = validation_stride or int(manifest["run_config"].get("evaluation_config", {}).get("stride", 10))
    plan = fixed_indices(dataset, stride)
    flat_indices = [idx for indices in plan.values() for idx in indices]
    return dataset, normalization, flat_indices, stride, batch_size


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True, help="Training run directory containing run_manifest.json")
    p.add_argument("--data-root", type=Path, required=True, help="Raw HDF5 dataset root")
    p.add_argument("--anchor-manifest", type=Path, help="Optional frozen anchor manifest JSON")
    p.add_argument("--checkpoints", type=Path, nargs="+", help="Explicit checkpoint paths to audit (bypasses Stage-1/2 discovery)")
    p.add_argument("--min-step", type=int, default=20000)
    p.add_argument("--max-force-degradation", type=float, default=0.20)
    p.add_argument("--max-moment-degradation", type=float, default=0.20)
    p.add_argument("--contact-force-threshold-n", type=float, default=1.5)
    p.add_argument("--free-force-threshold-n", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--min-step-gap", type=int, default=3000)
    p.add_argument("--min-counterfactual-gain-mrad", type=float, default=0.0)
    p.add_argument("--min-loaded-win-rate", type=float, default=0.50)
    p.add_argument("--min-loaded-response-mrad", type=float, default=0.5)
    p.add_argument("--validation-stride", type=int, help="Override validation anchor stride (default: run's selection stride)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--compute-jacobian", action="store_true")
    p.add_argument("--jacobian-max-windows", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, help="Optional output JSON report path")
    return p


def main(argv=None) -> dict[str, Any]:
    args = parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    run_dir = args.run_dir.resolve()
    data_root = args.data_root.resolve()
    manifest = json.loads((run_dir / "run_manifest.json").read_text())

    saved_joint_cfg = manifest["run_config"].get("joint_selection_config")
    joint_cfg = (
        JointSelectionConfig.from_dict(saved_joint_cfg)
        if saved_joint_cfg is not None
        else JointSelectionConfig(
            min_step=args.min_step,
            max_force_rel_degradation=args.max_force_degradation,
            max_moment_rel_degradation=args.max_moment_degradation,
            contact_force_threshold_n=args.contact_force_threshold_n,
            top_k=args.top_k,
            min_candidate_step_gap=args.min_step_gap,
        )
    )
    guardrail_cfg = CounterfactualGuardrailConfig(
        loaded_force_threshold_n=args.contact_force_threshold_n,
        free_force_threshold_n=args.free_force_threshold_n,
        min_counterfactual_gain_rad=args.min_counterfactual_gain_mrad / 1000.0,
        min_loaded_win_rate=args.min_loaded_win_rate,
        min_loaded_response_l1_rad=args.min_loaded_response_mrad / 1000.0,
        compute_jacobian=args.compute_jacobian,
        jacobian_max_windows=args.jacobian_max_windows,
    )

    discovery_meta: dict[str, Any] = {}
    if args.checkpoints:
        candidates = [
            {
                "rank": rank,
                "source": "explicit_cli",
                "checkpoint_path": str(p.resolve()),
                "step": int(read_checkpoint(p)["global_step"]),
                "stage1_passed": True,
            }
            for rank, p in enumerate(args.checkpoints, 1)
        ]
    else:
        candidates = _collect_candidates_from_manifest(run_dir, joint_cfg.top_k)
        if candidates is not None:
            for item in candidates:
                item["stage1_passed"] = True
            discovery_meta["mode"] = "online_joint_candidates_manifest"
        else:
            candidates, retro_meta = _collect_candidates_retrospective(run_dir, manifest, joint_cfg)
            discovery_meta = {"mode": "retrospective_saved_checkpoints", **retro_meta}

    dataset, normalization, flat_indices, stride, batch_size = _build_validation_batches(
        run_dir,
        manifest,
        data_root,
        validation_stride=args.validation_stride,
        batch_size=args.batch_size,
        anchor_manifest_path=args.anchor_manifest,
    )
    device = torch.device(args.device)
    contact_mode = manifest["run_config"].get("contact_latent_config", {}).get("evaluation", "zero")

    audited: list[dict[str, Any]] = []
    models_by_key: dict[str, tuple[str, torch.nn.Module]] = {}
    meta_by_key: dict[str, dict[str, Any]] = {}
    try:
        for idx, cand in enumerate(candidates):
            key = f"cand_{idx}"
            ckpt_path = Path(cand["checkpoint_path"])
            payload = read_checkpoint(ckpt_path)
            model = build_model(payload["model_kind"], payload["model_config"], initialize_pretrained=False).to(device)
            model.load_state_dict(payload["model_state"], strict=True)
            model.eval()
            models_by_key[key] = (payload["model_kind"], model)
            meta_by_key[key] = {
                **cand,
                "checkpoint_sha256": sha256_file(ckpt_path),
                "global_step": int(payload["global_step"]),
            }
        batches = batches_for_indices(dataset, flat_indices, batch_size)
        audits_by_key = audit_models_counterfactual(
            models_by_key,
            batches,
            normalization,
            device,
            contact_latent_mode=contact_mode,
            guardrail=guardrail_cfg,
        )
        for idx in range(len(candidates)):
            key = f"cand_{idx}"
            audited.append({**meta_by_key[key], "counterfactual_audit": audits_by_key[key]})
    finally:
        models_by_key.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        dataset.close()

    eligible_pass = [
        item for item in audited
        if item.get("stage1_passed", True) and item["counterfactual_audit"]["guardrail"]["passed"]
    ]
    winner = eligible_pass[0] if eligible_pass else None

    report = {
        "run_dir": str(run_dir),
        "data_root": str(data_root),
        "validation_stride": stride,
        "validation_windows": len(flat_indices),
        "joint_selection_config": joint_cfg.to_dict(),
        "guardrail_config": guardrail_cfg.to_dict(),
        "discovery": discovery_meta,
        "candidates": audited,
        "recommended_checkpoint": (
            {
                "checkpoint_path": winner["checkpoint_path"],
                "checkpoint_sha256": winner["checkpoint_sha256"],
                "global_step": winner["global_step"],
                "rank": winner.get("rank"),
                "loaded_counterfactual_gain_mrad": (
                    winner["counterfactual_audit"]["loaded_counterfactual_gain_rad"] * 1000.0
                    if winner["counterfactual_audit"]["loaded_counterfactual_gain_rad"] is not None
                    else None
                ),
                "loaded_win_rate": winner["counterfactual_audit"]["loaded_win_rate"],
                "loaded_response_l1_mrad": (
                    winner["counterfactual_audit"]["loaded_response_l1_rad"] * 1000.0
                    if winner["counterfactual_audit"]["loaded_response_l1_rad"] is not None
                    else None
                ),
            }
            if winner is not None
            else None
        ),
    }

    if args.output is not None:
        out_path = args.output.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(out_path)

    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    main()
