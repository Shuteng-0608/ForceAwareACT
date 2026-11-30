"""Materialize the D455 experiment from its completed dual-camera reference."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil


RECIPE = Path(__file__).resolve().parent
REPO = RECIPE.parents[2]
SEEDS = (0, 1)
KINDS = ('act', 'contact')
DUAL_CONFIGS = {'act': 'act_dual.json', 'contact': 'contact_dual_h20x10_f20x10.json'}
SINGLE_CONFIGS = {kind: filename.replace('_dual', '_d455') for kind, filename in DUAL_CONFIGS.items()}


def read_json(path):
    return json.loads(path.read_text())


def encode(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot_files(repo, expected_hashes):
    snapshot = {}
    for name, expected_hash in expected_hashes.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, f'invalid snapshot path: {name}')
        path = repo / path
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash,
                f'training source differs from the frozen reference: {name}')
        snapshot[name] = path
    return snapshot


def materialize(baseline, output, repo=REPO):
    """Create a fresh, runnable directory using the reviewed reference settings."""
    baseline = baseline.resolve()
    output = output.resolve()
    plan = read_json(baseline / 'PLAN.json')
    expected = read_json(baseline / 'LAUNCH_EXPECTATIONS.json')
    reviewed = read_json(baseline / 'REVIEW_COMMANDS.json')
    code_manifest = read_json(baseline / 'CODE_MANIFEST.json')
    require(plan['split']['counts'] == [40, 10, 0] and plan['split']['per_position'] == [8, 2],
            'expected the five-position 40/10 reference split')
    require(expected['data_config']['camera_names'] == ['d455', 'd405']
            and expected['data_config'].get('force_deadband_thresholds') is None,
            'expected the no-deadband dual-camera reference')
    require(all(expected['model_configs'][kind]['num_cameras'] == 2 for kind in KINDS),
            'expected dual-camera reference models')
    snapshot = snapshot_files(repo, code_manifest['files'])

    configs = baseline / 'configs'
    files = {f'configs/{name}': (configs / name).read_bytes()
             for name in ('split.json', 'lr.json', 'optimization.json')}
    require(hashlib.sha256(files['configs/split.json']).hexdigest() == plan['split']['sha256'],
            'the frozen split differs from the reference plan')
    for kind in KINDS:
        cfg = read_json(configs / DUAL_CONFIGS[kind])
        require(cfg['camera_names'] == ['d455', 'd405'] and cfg.get('force_deadband_thresholds') is None,
                f'{kind} reference data configuration differs')
        cfg['camera_names'] = ['d455']
        files[f'configs/{SINGLE_CONFIGS[kind]}'] = encode(cfg)
        expected['model_configs'][kind]['num_cameras'] = 1

    job_map = {job['name']: job for job in reviewed['jobs']}
    jobs = []
    for seed in SEEDS:
        for kind_index, kind in enumerate(KINDS):
            name = f'{kind}_seed{seed}'
            argv = list(job_map[name]['argv'])
            require('--anchor-manifest' not in argv and '--force-deadband-thresholds' not in argv,
                    f'{name} does not have the approved dual-camera training arguments')
            for flag, path in {
                '--data-config': output / 'configs' / SINGLE_CONFIGS[kind],
                '--optimization-config': output / 'configs/optimization.json',
                '--split': output / 'configs/split.json',
                '--lr-schedule-config': output / 'configs/lr.json',
                '--output-dir': output / 'runs' / name,
            }.items():
                argv[argv.index(flag) + 1] = str(path)
            argv.extend(['--anchor-manifest', str(output / 'configs/anchors.json')])
            jobs.append(dict(name=name, gpu=kind_index if seed == 0 else None, argv=argv))

    for key in ('authorization', 'launched_utc', 'startup_verified_utc', 'gpu_proposal',
                'gpu_priority', 'gpu_reservation_queue', 'queues', 'lanes', 'queue_policy'):
        plan.pop(key, None)
    plan.update(status='prepared', training_authorized=True, training_started=False,
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                scope='Five-position whiteboard D455 ACT and Contact-zero, chunk100, seeds0 and1',
                camera_names=['d455'], seeds=list(SEEDS), training_seeds=list(SEEDS),
                experiment_root=str(output), proposed_output_root=str(output),
                baseline_experiment_root=str(baseline), reference_experiment_root=str(baseline),
                gpu_policy='Seed0 uses GPU0/1. Seed1 uses idle GPU2/3 or reuses GPU0/1 after seed0 verification.',
                anchor_selection={'manifest': str(output / 'configs/anchors.json'),
                                  'reference_experiment': str(baseline),
                                  'policy': 'Freeze the dual-camera training and validation indices.'})
    expected['data_config']['camera_names'] = ['d455']
    expected.update(checked_utc=None, batch_shapes={})
    reviewed.update(status='prepared', training_authorized=True, jobs=jobs,
                    python_script=str(output / 'code/scripts/train_real_robot.py'))
    files.update({
        'PLAN.json': encode(plan),
        'LAUNCH_EXPECTATIONS.json': encode(expected),
        'REVIEW_COMMANDS.json': encode(reviewed),
        'CODE_MANIFEST.json': encode(code_manifest),
    })

    output.mkdir(parents=True, exist_ok=False)
    for name, path in snapshot.items():
        dest = output / 'code' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for name, contents in files.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(contents)
    for name in ('prepare.py', 'experiment.py', 'evaluate.py'):
        shutil.copy2(RECIPE / name, output / name)
    (output / 'tests').mkdir()
    shutil.copy2(RECIPE / 'launch_protocol_tests.py', output / 'tests/test_launch_protocol.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='completed dual-camera experiment root')
    parser.add_argument('--output', type=Path, required=True, help='new single-camera experiment directory')
    args = parser.parse_args()
    materialize(args.baseline, args.output)


if __name__ == '__main__':
    main()
