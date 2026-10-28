"""Freeze observation anchors for comparisons that change selected cameras."""

import hashlib
import json

import numpy as np

from .reader import RawEpisode


VERSION = "real_robot_frozen_anchors_v1"


def freeze_anchor_manifest(data_root, records, reference_config, source_fingerprints):
    """Record original grid positions without reading any camera pixels."""
    episodes = {}
    for record in records:
        if record.episode_id in episodes:
            raise ValueError("duplicate episode in anchor manifest")
        raw = RawEpisode(record.resolve(data_root), reference_config)
        episodes[record.episode_id] = {
            "first_anchor_log_ns": int(raw.anchor_timestamps_ns[0]),
            "action_period_ns": reference_config.action_period_ns,
            "anchor_grid_indices": raw.valid_anchor_indices.tolist(),
        }
    if set(episodes) != set(source_fingerprints):
        raise ValueError("anchor manifest source fingerprints must cover exactly its episodes")
    return {"version": VERSION, "reference_data_config": reference_config.to_dict(),
            "source_fingerprints": source_fingerprints, "episodes": episodes}


def anchor_manifest_contract(manifest):
    if manifest.get("version") != VERSION or not manifest.get("episodes"):
        raise ValueError("unsupported or empty anchor manifest")
    if set(manifest["episodes"]) != set(manifest["source_fingerprints"]):
        raise ValueError("anchor manifest episode/source identities disagree")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    return {"version": VERSION, "sha256": digest,
            "reference_data_config": json.loads(json.dumps(manifest["reference_data_config"])),
            "episode_anchor_counts": {key: len(row["anchor_grid_indices"])
                                      for key, row in manifest["episodes"].items()}}


def restrict_dataset_anchors(dataset, manifest):
    """Require every frozen anchor to remain valid; never silently drop one."""
    anchor_manifest_contract(manifest)
    selections = []
    for record, raw in zip(dataset.episodes, dataset.raw_episodes):
        if record.episode_id not in manifest["episodes"]:
            raise ValueError(f"anchor manifest missing episode {record.episode_id}")
        row = manifest["episodes"][record.episode_id]
        grids = row["anchor_grid_indices"]
        if (not grids or any(type(i) is not int or i < 0 for i in grids)
                or any(a >= b for a, b in zip(grids, grids[1:]))):
            raise ValueError("frozen anchor grid indices must be nonempty, increasing integers")
        if (row["first_anchor_log_ns"] != int(raw.anchor_timestamps_ns[0])
                or row["action_period_ns"] != dataset.data_config.action_period_ns):
            raise ValueError("frozen anchor time grid differs from this recording")
        selected = np.asarray(grids, dtype=np.int64)
        if not np.isin(selected, raw.valid_anchor_indices).all():
            raise ValueError(f"frozen anchors are invalid for episode {record.episode_id}")
        selections.append(selected)
    # Apply only after every episode has passed validation.
    for raw, selected in zip(dataset.raw_episodes, selections):
        raw.diagnostics["unrestricted_valid_anchors"] = len(raw.valid_anchor_indices)
        raw.valid_anchor_indices = selected
        raw.valid_anchor_ns = raw.anchor_timestamps_ns[selected]
        raw.diagnostics["valid_anchors"] = len(selected)
        raw.diagnostics["frozen_anchor_selection"] = True
    dataset.index = tuple((i, int(grid)) for i, grids in enumerate(selections) for grid in grids)
