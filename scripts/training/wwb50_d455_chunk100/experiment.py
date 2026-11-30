"""Train D455 model pairs on idle GPUs and verify comparable sampling windows."""

import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


PLAN = read(ROOT / 'PLAN.json')
EXPECTED = read(ROOT / 'LAUNCH_EXPECTATIONS.json')
COMMANDS = read(ROOT / 'REVIEW_COMMANDS.json')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(kind, seed):
    job = next(j for j in COMMANDS['jobs'] if j['name'] == f'{kind}_seed{seed}')
    return [sys.executable, '-u', str(ROOT / 'code/scripts/train_real_robot.py'), *job['argv']]


def validate_manifest(manifest, kind, seed):
    run = manifest['run_config']
    require(manifest['model_kind'] == kind and run['mode'] == 'train' and run['seed'] == seed,
            'wrong model/mode/seed')
    checks = {
        'steps': 150000, 'batch_size': 8, 'train_sampling_mode': 'episodic_uniform',
        'steps_per_sampling_epoch': PLAN['sampling']['updates_per_sampling_epoch'],
        'sampling_epoch_windows': PLAN['split']['counts'][0],
        'sampling_epoch_last_batch': 'partial_no_cross_epoch_fill',
        'validation_interval_steps': 500,
        'train_anchor_sha256': EXPECTED['train_anchor_sha256'],
        'learning_rate_schedule': read(ROOT / 'configs/lr.json'),
        'early_stopping_config': dict(minimum_epochs=12000, patience=50,
                                      minimum_relative_improvement=.001),
        'paired_protocol': dict(budget_steps=[20000, 50000, 100000],
                                stop_metric='episode_macro_action_mae_rad', extension_cap=150000),
        'train_episode_valid_anchors': EXPECTED['train_valid_anchors'],
        'anchor_selection': EXPECTED['anchor_selection'],
    }
    for name, value in checks.items():
        require(run.get(name) == value, f'run config differs: {name}')
    require(run['evaluation_config']['indices_sha256'] == EXPECTED['validation_selection_sha256'],
            'selection anchors differ')
    for name, value in {
        'model_config': EXPECTED['model_configs'][kind],
        'data_config': EXPECTED['data_config'], 'normalization': EXPECTED['normalization'],
        'training_config': EXPECTED['training_config'],
        'source_fingerprints': EXPECTED['source_fingerprints'],
    }.items():
        require(manifest[name] == value, f'manifest differs: {name}')
    for name in ('train_episode_ids', 'validation_episode_ids', 'source_groups'):
        require(manifest['split_manifest'][name] == EXPECTED['split'][name], f'split differs: {name}')
    # The versioned serializer omits optional None values for compatibility.
    # Equality with the reviewed serialized config above also prevents any
    # nonempty deadband override from passing this check.
    require(manifest['data_config'].get('force_deadband_thresholds') is None, 'force deadband enabled')
    if kind == 'contact':
        require(run['contact_latent_config']['evaluation'] == 'zero', 'wrong contact latent mode')
        require(manifest['model_config']['force_prediction_steps'] == 20, 'wrong force horizon')
        require(manifest['model_config']['strict_force_horizon'], 'unbounded force horizon')


def available(uuid):
    lines = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
        text=True, timeout=15)
    return all(line.split(',')[0].strip() != uuid for line in lines.splitlines())


def run_job(job):
    kind, seed = job['name'].split('_seed')
    seed = int(seed)
    work = ROOT / 'runs' / job['name']
    work.mkdir(parents=True, exist_ok=False)
    gpu = next(g for g in EXPECTED['gpus'] if g['index'] == job['gpu'])
    state = dict(model=kind, seed=seed, gpu_index=gpu['index'], gpu_uuid=gpu['uuid'],
                 created_utc=now(), elapsed_seconds={})
    try:
        while not available(gpu['uuid']):
            write(work / 'status.json', dict(state, status='waiting_for_gpu', checked_utc=now()))
            time.sleep(30)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'])
        env.pop('FA_TRANSFER_PASSWORD', None)
        args = command(kind, seed)
        write(work / 'command.json', args)
        phases = [('training', args), ('evaluating', [sys.executable, '-u', str(ROOT / 'evaluate.py'),
                                                     kind, str(seed)])]
        for phase, args in phases:
            start = time.monotonic()
            with (work / f'{phase}.log').open('ab') as log:
                proc = subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
                state.update(status=phase, pid=proc.pid, phase_started_utc=now())
                write(work / 'status.json', state)
                try:
                    verified = False
                    while proc.poll() is None:
                        if phase == 'training' and not verified and (work / 'run_manifest.json').exists():
                            validate_manifest(read(work / 'run_manifest.json'), kind, seed)
                            state['manifest_verified'] = verified = True
                            write(work / 'status.json', state)
                        time.sleep(10)
                except BaseException:
                    proc.terminate()
                    proc.wait()
                    raise
            if proc.returncode:
                raise RuntimeError(f'{phase} exited {proc.returncode}; see {phase}.log')
            state['elapsed_seconds'][phase] = time.monotonic() - start
            if phase == 'training':
                validate_manifest(read(work / 'run_manifest.json'), kind, seed)
                summary = read(work / 'summary.json')
                require(summary['mode'] == 'train' and summary['checkpoint_round_trip'] == 'passed',
                        'formal training or checkpoint readback failed')
                require(100000 <= summary['completed_steps'] <= 150000, 'wrong completed budget')
                require(summary['completed_steps'] == max(100000, summary['sufficient_decision']['decision_step']),
                        'wrong paired stopping point')
        write(work / 'status.json', dict(state, status='completed', completed_utc=now()))
    except BaseException as exc:
        write(work / 'status.json', dict(state, status='failed', error=repr(exc), failed_utc=now()))
        raise


def compare_window_logs(left, right):
    steps = windows = 0
    digest = hashlib.sha256()
    batch_sizes = PLAN['sampling']['epoch_batch_sizes']
    for a, b in zip(left, right):
        x, y = json.loads(a), json.loads(b)
        steps += 1
        require(x['step'] == y['step'] == steps, 'paired step mismatch')
        for name in ('sample_indices', 'sample_episode_ids', 'sample_anchor_grid_indices',
                     'learning_rates', 'batch_size_actual', 'sampling_epoch', 'sampling_epoch_complete'):
            require(x[name] == y[name], f'paired mismatch at step {steps}: {name}')
        size = x['batch_size_actual']
        require(size == batch_sizes[(steps - 1) % len(batch_sizes)], 'unexpected batch size')
        require(len(x['sample_episode_ids']) == size, 'window count disagrees with batch size')
        windows += size
        digest.update(json.dumps([steps, x['sample_episode_ids'], x['sample_anchor_grid_indices']],
                                 separators=(',', ':')).encode())
    return dict(matched_steps=steps, matched_windows=windows, paired_window_sha256=digest.hexdigest())


def verify_pair(seed):
    paths = [ROOT / 'runs' / f'{kind}_seed{seed}' for kind in ('act', 'contact')]
    hashes = [read(p / 'run_manifest.json')['run_config']['train_anchor_sha256'] for p in paths]
    require(hashes[0] == hashes[1], 'ordered training anchors differ')
    with (paths[0] / 'metrics.jsonl').open() as left, (paths[1] / 'metrics.jsonl').open() as right:
        result = compare_window_logs(left, right)
    completed = [read(p / 'summary.json')['completed_steps'] for p in paths]
    require(result['matched_steps'] == min(completed) >= 100000, 'incomplete paired training logs')
    baseline_root = Path(PLAN['baseline_experiment_root'])
    baseline_folder = baseline_root / 'runs' / f'act_seed{seed}'
    baseline_summary = read(baseline_folder / 'summary.json')
    with (paths[0] / 'metrics.jsonl').open() as single, (baseline_folder / 'metrics.jsonl').open() as dual:
        cross_camera = compare_window_logs(single, dual)
    require(cross_camera['matched_steps'] == min(completed[0], baseline_summary['completed_steps'])
            and cross_camera['matched_steps'] >= 100000, 'single/dual camera paired windows differ')
    evaluations = [read(p / 'evaluation.json') for p in paths]
    require(all(e['validation_hash'] == EXPECTED['validation_full_sha256'] for e in evaluations),
            'full validation anchors differ')
    write(ROOT / f'paired_seed{seed}.json', dict(verified_utc=now(), **result,
          ordered_train_anchor_sha256=hashes[0],
          dual_camera_reference=cross_camera,
          evaluations={p.name: e['results'] for p, e in zip(paths, evaluations)}))


def summarize():
    results = {}
    for label in ('budget_20000', 'budget_50000', 'budget_100000', 'sufficient'):
        results[label] = {}
        for kind in ('act', 'contact'):
            scores = [read(ROOT / 'runs' / f'{kind}_seed{s}' / 'evaluation.json')['results'][label]
                      ['action_mae_rad'] for s in PLAN['seeds']]
            results[label][kind] = dict(per_seed=dict(zip(map(str, PLAN['seeds']), scores)),
                                        mean=statistics.mean(scores), sample_std=statistics.stdev(scores) if len(scores) > 1 else None, n_seeds=len(scores))
    write(ROOT / 'summary.json', dict(mode='train', completed_utc=now(), results=results,
                                      validation_windows=EXPECTED['validation_full_windows'],
                                      validation_sha256=EXPECTED['validation_full_sha256']))


def choose_pair(seed, idle_gpus, seed0_verified):
    idle = set(idle_gpus)
    if seed == 0:
        return (0, 1) if {0, 1} <= idle else ()
    if {2, 3} <= idle:
        return (2, 3)
    if seed0_verified and {0, 1} <= idle:
        return (0, 1)
    return ()


def run_queue():
    seed_order = PLAN['seeds']
    jobs = COMMANDS['jobs']
    job_names = [job['name'] for job in jobs]
    expected = [f'{kind}_seed{seed}' for seed in seed_order for kind in ('act', 'contact')]
    require(seed_order == [0, 1] and job_names == expected, 'queued jobs differ from the approved plan')
    by_name = {job['name']: job for job in jobs}
    pending_seeds = list(seed_order)
    queue_path = ROOT / 'queue_state.json'
    state = dict(status='waiting_for_gpu', supervisor_pid=os.getpid(), started_utc=now(),
                 jobs=job_names, pending_jobs=job_names.copy(), active_jobs={},
                 completed_jobs=[], completed_seeds=[], failures={})
    write(queue_path, state)
    active = {}
    gpus = {gpu['index']: gpu['uuid'] for gpu in EXPECTED['gpus']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        while active or (pending_seeds and not state['failures']):
            for future in [f for f in active if f.done()]:
                name = active.pop(future)
                del state['active_jobs'][name]
                try:
                    future.result()
                    state['completed_jobs'].append(name)
                except Exception as exc:
                    state['failures'][name] = repr(exc)
            for seed in seed_order:
                if seed in state['completed_seeds'] or f'paired_seed{seed}' in state['failures']:
                    continue
                if all(f'{kind}_seed{seed}' in state['completed_jobs'] for kind in ('act', 'contact')):
                    try:
                        verify_pair(seed)
                        state['completed_seeds'].append(seed)
                    except Exception as exc:
                        state['failures'][f'paired_seed{seed}'] = repr(exc)
            while pending_seeds and not state['failures']:
                seed = pending_seeds[0]
                reserved = set(state['active_jobs'].values())
                idle = [index for index, uuid in gpus.items() if index not in reserved and available(uuid)]
                pair = choose_pair(seed, idle, 0 in state['completed_seeds'])
                if not pair:
                    break
                pending_seeds.pop(0)
                for kind, gpu in zip(('act', 'contact'), pair):
                    name = f'{kind}_seed{seed}'
                    state['pending_jobs'].remove(name)
                    state['active_jobs'][name] = gpu
                    active[pool.submit(run_job, dict(by_name[name], gpu=gpu))] = name
            state['status'] = ('running_with_failures' if state['failures'] else
                               'running' if active else 'waiting_for_gpu')
            write(queue_path, state)
            if active:
                concurrent.futures.wait(active, timeout=20, return_when=concurrent.futures.FIRST_COMPLETED)
            elif pending_seeds and not state['failures']:
                time.sleep(20)
    if state['failures']:
        state.update(status='failed', failed_utc=now())
    else:
        summarize()
        state.update(status='completed', completed_utc=now())
    write(queue_path, state)
    require(not state['failures'], str(state['failures']))


def main():
    with (ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(PLAN['training_authorized'], 'training not authorized')
        require(os.environ.get('CONDA_DEFAULT_ENV') == 'forceact', 'activate conda forceact first')
        require(not (ROOT / 'queue_state.json').exists(), 'existing queue; refuse duplicate launch')
        require(not list(ROOT.glob('runs/*/run_manifest.json')), 'existing formal runs; refuse duplicate launch')
        run_queue()


if __name__ == '__main__':
    main()
