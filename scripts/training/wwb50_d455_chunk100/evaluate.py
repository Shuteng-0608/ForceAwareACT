"""Re-evaluate action-selected weights on the fixed full validation set."""

import sys
import time
from statistics import mean
from experiment import ROOT, PLAN, EXPECTED, read, write, sha, require, validate_manifest


def validate_selection(marker, best_step):
    require(0 < best_step <= marker['decision_step'] <= 150000, 'checkpoint outside decision budget')


def action_metrics_by_position(per_episode, split):
    by_position = {name: {} for name in split['position_order']}
    for episode, metrics in per_episode.items():
        position = split['condition_groups'][episode]['board_position']
        by_position[position][episode] = metrics
    result = {}
    for position, episodes in by_position.items():
        require(len(episodes) == split['counts_by_position'][position]['validation'],
                f'validation trajectory count differs for {position}')
        rows = list(episodes.values())
        result[position] = dict(episodes=list(episodes), windows=sum(row['windows'] for row in rows),
                                action_mae_rad=mean(row['action_mae_rad'] for row in rows),
                                prefix_mae_rad={n: mean(row[f'action_prefix{n}_mae_rad'] for row in rows)
                                                for n in (10, 50, 100)})
    return result


def main(kind, seed):
    import torch
    from force_aware_act.real_robot.checkpoint import read_checkpoint, canonical, source_fingerprint
    from force_aware_act.real_robot.lr_schedule import validate_saved_schedule
    from force_aware_act.real_robot.config import RealRobotDataConfig
    from force_aware_act.real_robot.reader import discover_real_robot_episodes
    from force_aware_act.real_robot.data import RealRobotHighRateDataset
    from force_aware_act.real_robot.training import build_model, make_model_config
    from force_aware_act.real_robot.evaluation import evaluate_episodes, fixed_indices, index_manifest
    from force_aware_act.real_robot.anchor_manifest import restrict_dataset_anchors
    from force_aware_act.act_aligned_training.normalization import NormalizationStats

    torch.set_num_threads(4)
    work = ROOT / 'runs' / f'{kind}_seed{seed}'
    manifest = read(work / 'run_manifest.json')
    validate_manifest(manifest, kind, seed)
    split = read(ROOT / 'configs/split.json')
    cfg = RealRobotDataConfig.from_dict(manifest['data_config'])
    stats = NormalizationStats.from_dict(manifest['normalization'])
    by_id = {r.episode_id: r for r in discover_real_robot_episodes(PLAN['data_root'], cfg)}
    records = tuple(by_id[e] for e in manifest['split_manifest']['validation_episode_ids'])
    for record in records:
        require(source_fingerprint(record.resolve(PLAN['data_root'])) ==
                manifest['source_fingerprints'][record.episode_id], 'validation source changed')
    model = build_model(kind, manifest['model_config'], initialize_pretrained=False).to('cuda')
    proxy = model.config if kind == 'contact' else make_model_config('contact', cfg, chunk_len=100, pretrained=False)
    data = RealRobotHighRateDataset(PLAN['data_root'], records, stats, proxy, cfg)
    restrict_dataset_anchors(data, read(ROOT / 'configs/anchors.json'))
    indices = fixed_indices(data, 1)
    frozen = index_manifest(data, indices, 1)
    require(frozen['indices_sha256'] == EXPECTED['validation_full_sha256'], 'full validation hash differs')
    require(sum(map(len, indices.values())) == EXPECTED['validation_full_windows'], 'validation count differs')
    cache, results = {}, {}
    for label in ('budget_20000', 'budget_50000', 'budget_100000', 'sufficient'):
        folder = work / 'decisions' / label
        marker = read(folder / 'selection.json')
        ckpt = folder / 'best.pt'
        stat = ckpt.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in cache:
            payload = read_checkpoint(ckpt)
            for field in ('model_config', 'data_config', 'split_manifest', 'run_config', 'normalization',
                          'training_config', 'source_fingerprints'):
                require(canonical(manifest[field]) == canonical(payload[field]), f'checkpoint differs: {field}')
            validate_saved_schedule(payload, manifest['run_config']['learning_rate_schedule'])
            require(payload['best_metric'] == marker['best_action_metric'], 'best metric differs')
            model.load_state_dict(payload['model_state'], strict=True)
            best_step = payload['global_step']
            validate_selection(marker, best_step)
            del payload
            tick = time.monotonic()
            metrics = evaluate_episodes(kind, model, data, indices, stats, 'cuda', 8,
                                        detailed=True, contact_latent_mode='zero')
            cache[identity] = dict(best_step=best_step, sha256=sha(ckpt), metrics=metrics,
                                   evaluation_seconds=time.monotonic() - tick)
        result = cache[identity]
        validate_selection(marker, result['best_step'])
        write(folder / 'full_validation.json', dict(**result, selection=marker,
                                                    indices_sha256=frozen['indices_sha256']))
        scores = result['metrics']
        results[label] = dict(checkpoint=str(ckpt), sha256=result['sha256'], decision=marker,
            best_step=result['best_step'], windows=scores['windows'],
            action_mae_rad=scores['episode_macro_action_mae_rad'],
            prefix_mae_rad={n: scores[f'episode_macro_action_prefix{n}_mae_rad'] for n in (10, 50, 100)},
            per_joint=scores['action_mae_rad_per_axis'],
            per_episode={e: v['action_mae_rad'] for e, v in scores['per_episode'].items()},
            per_position=action_metrics_by_position(scores['per_episode'], split),
            wrench={k: v for k, v in scores.items() if k.startswith(('episode_macro_force', 'episode_macro_moment'))})
    data.close()
    write(work / 'evaluation.json', dict(model=kind, seed=seed, validation_hash=frozen['indices_sha256'],
                                         results=results))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
