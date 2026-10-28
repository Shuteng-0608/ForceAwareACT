#!/usr/bin/env python3
"""Freeze a reference run's observation anchors for a camera-input ablation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from force_aware_act.real_robot.anchor_manifest import freeze_anchor_manifest, anchor_manifest_contract
from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.checkpoint import canonical, source_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reference-run-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("anchor manifest already exists; choose a new output path")
    reference = json.loads(args.reference_run_manifest.read_text())
    config = RealRobotDataConfig.from_dict(reference["data_config"])
    records = discover_real_robot_episodes(args.data_root, config)
    fingerprints = {record.episode_id: source_fingerprint(record.resolve(args.data_root)) for record in records}
    if canonical(fingerprints) != canonical(reference["source_fingerprints"]):
        raise ValueError("reference run source fingerprints differ from dataset")
    frozen = freeze_anchor_manifest(args.data_root, records, config, fingerprints)
    counts = reference["run_config"].get("train_episode_valid_anchors", {})
    if any(len(frozen["episodes"][ep]["anchor_grid_indices"]) != count for ep, count in counts.items()):
        raise ValueError("reference training anchor counts were not reproduced")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(anchor_manifest_contract(frozen), indent=2))
    return frozen


if __name__ == "__main__":
    main()
