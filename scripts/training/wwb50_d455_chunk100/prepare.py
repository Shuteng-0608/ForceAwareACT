"""Freeze the dual-camera anchor order and validate the D455 launch inputs."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples
from force_aware_act.act_aligned_training.normalization import NormalizationStats
from force_aware_act.real_robot.anchor_manifest import (
    anchor_manifest_contract, freeze_anchor_manifest, restrict_dataset_anchors,
)
from force_aware_act.real_robot.checkpoint import canonical
from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.evaluation import fixed_indices, index_manifest
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.training import make_model_config

from experiment import EXPECTED, PLAN, ROOT, now, read, require, write


def main():
    require(os.environ.get('CONDA_DEFAULT_ENV') == 'forceact', 'activate conda forceact first')
    require(not (ROOT / 'queue_state.json').exists(), 'queue already started')
    torch.set_num_threads(4)
    cfg = RealRobotDataConfig.from_dict(read(ROOT / 'configs/act_d455.json'))
    contact_cfg = RealRobotDataConfig.from_dict(read(ROOT / 'configs/contact_d455_h20x10_f20x10.json'))
    require(cfg.camera_names == ('d455',) and cfg.force_deadband_thresholds is None,
            'D455 config or force deadband differs')
    require(canonical(cfg.to_dict()) == canonical(contact_cfg.to_dict()), 'data configs differ')
    dual = read(Path(PLAN['baseline_experiment_root']) / 'LAUNCH_EXPECTATIONS.json')
    reference = RealRobotDataConfig.from_dict(dual['data_config'])
    require(canonical(cfg.to_dict()) == canonical(dict(dual['data_config'], camera_names=['d455'])),
            'single/dual data config differs beyond the camera names')
    require(canonical(cfg.to_dict()) == canonical(EXPECTED['data_config']), 'data config differs')
    for kind in ('act', 'contact'):
        model = make_model_config(kind, cfg, chunk_len=100, pretrained=True,
                                  force_prediction_steps=20 if kind == 'contact' else None,
                                  strict_force_horizon=kind == 'contact')
        require(canonical(dataclasses.asdict(model)) == canonical(EXPECTED['model_configs'][kind]),
                f'{kind} model config differs')

    data_root = Path(PLAN['data_root'])
    split = read(ROOT / 'configs/split.json')
    require((data_root / 'split_manifest.json').read_bytes() == (ROOT / 'configs/split.json').read_bytes(),
            'dataset split changed')
    records = discover_real_robot_episodes(data_root, cfg)
    by_id = {record.episode_id: record for record in records}
    require(len(records) == 50 and set(by_id) == set(EXPECTED['source_fingerprints']), 'recordings differ')
    for record in records:
        source = record.resolve(data_root)
        require(source.stat().st_size == EXPECTED['source_fingerprints'][record.episode_id]['bytes'],
                f'recording size differs: {record.episode_id}')
    frozen = freeze_anchor_manifest(data_root, records, reference, EXPECTED['source_fingerprints'])
    write(ROOT / 'configs/anchors.json', frozen)
    EXPECTED['anchor_selection'] = anchor_manifest_contract(frozen)

    train = tuple(by_id[e] for e in split['train_episode_ids'])
    val = tuple(by_id[e] for e in split['validation_episode_ids'])
    stats = NormalizationStats.from_dict(EXPECTED['normalization'])
    proxy = make_model_config('contact', cfg, chunk_len=100, pretrained=False)
    with_train = RealRobotHighRateDataset(data_root, train, stats, proxy, cfg)
    with_val = RealRobotHighRateDataset(data_root, val, stats, proxy, cfg)
    unrestricted = {'train': len(with_train), 'validation': len(with_val)}
    restrict_dataset_anchors(with_train, frozen)
    restrict_dataset_anchors(with_val, frozen)
    counts = {r.episode_id: len(raw.valid_anchor_indices)
              for r, raw in zip(with_train.episodes, with_train.raw_episodes)}
    require(counts == EXPECTED['train_valid_anchors'], 'frozen train anchor counts differ')
    ordered = [(train[i].episode_id, int(grid)) for i, grid in with_train.index]
    digest = hashlib.sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()
    require(digest == EXPECTED['train_anchor_sha256'], 'frozen train anchor order differs')
    selection = index_manifest(with_val, fixed_indices(with_val, 10), 10)
    full = index_manifest(with_val, fixed_indices(with_val, 1), 1)
    require(selection['indices_sha256'] == EXPECTED['validation_selection_sha256'] and
            len(selection['entries']) == PLAN['evaluation']['selection_anchors'], 'selection anchors differ')
    require(full['indices_sha256'] == EXPECTED['validation_full_sha256'] and
            len(full['entries']) == EXPECTED['validation_full_windows'], 'full validation anchors differ')
    batch = collate_high_rate_samples([with_train[i] for i in range(8)])
    shapes = {k: list(getattr(batch, k).shape) for k in
              ('images', 'qpos', 'action_chunk', 'online_force_intervals', 'future_force_intervals')}
    require(shapes == {'images': [8, 1, 3, 480, 640], 'qpos': [8, 7], 'action_chunk': [8, 100, 7],
                       'online_force_intervals': [8, 20, 8, 6], 'future_force_intervals': [8, 100, 8, 6]},
            f'probe batch shapes differ: {shapes}')

    gpu_csv = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader'], text=True, timeout=15).strip()
    gpu_fields = ['index', 'uuid', 'name', 'memory_used', 'memory_total', 'utilization']
    gpus = []
    for line in gpu_csv.splitlines():
        index, *fields = (cell.strip() for cell in line.split(','))
        gpus.append(dict(zip(gpu_fields, [int(index), *fields])))
    require({gpu['index'] for gpu in gpus} == {0, 1, 2, 3}, 'GPU inventory differs')
    EXPECTED.update(checked_utc=now(), gpus=gpus, batch_shapes={'8': shapes},
                    environment={'conda_env': 'forceact', 'python': sys.executable, 'torch': torch.__version__})
    write(ROOT / 'LAUNCH_EXPECTATIONS.json', EXPECTED)
    record = {'checked_utc': now(), 'source_split_sha256': PLAN['split']['sha256'],
              'train_anchors': len(with_train), 'validation_anchors': len(with_val),
              'selection_anchors': len(selection['entries']), 'unrestricted_d455_anchors': unrestricted,
              'anchors_identical_to_dual_camera': True, 'batch_shapes': shapes,
              'force_deadband_thresholds': None, 'normalization_from_reference_train_only': True,
              'environment': EXPECTED['environment'], 'gpu_csv': gpu_csv}
    write(ROOT / 'PREPARATION_CHECK.json', record)
    with_train.close()
    with_val.close()
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
