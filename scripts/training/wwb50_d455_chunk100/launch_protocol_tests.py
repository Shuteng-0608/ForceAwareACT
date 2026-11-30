"""CPU checks for launch settings, paired windows and checkpoint selection."""

import io
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment
import evaluate


class LaunchProtocolTests(unittest.TestCase):
    def manifest(self):
        expected = experiment.EXPECTED
        return dict(model_kind='act', model_config=expected['model_configs']['act'],
            data_config=copy.deepcopy(expected['data_config']), normalization=expected['normalization'],
            training_config=expected['training_config'], source_fingerprints=expected['source_fingerprints'],
            split_manifest=expected['split'], run_config=dict(
                mode='train', seed=0, steps=150000, batch_size=8, train_sampling_mode='episodic_uniform',
                steps_per_sampling_epoch=5, sampling_epoch_windows=40,
                sampling_epoch_last_batch='partial_no_cross_epoch_fill', validation_interval_steps=500,
                train_anchor_sha256=expected['train_anchor_sha256'],
                anchor_selection=expected['anchor_selection'],
                learning_rate_schedule=experiment.read(experiment.ROOT / 'configs/lr.json'),
                early_stopping_config=dict(minimum_epochs=12000, patience=50, minimum_relative_improvement=.001),
                paired_protocol=dict(budget_steps=[20000, 50000, 100000],
                                     stop_metric='episode_macro_action_mae_rad', extension_cap=150000),
                train_episode_valid_anchors=expected['train_valid_anchors'],
                evaluation_config=dict(indices_sha256=expected['validation_selection_sha256'])))

    def test_manifest_accepts_omitted_optional_none_deadband(self):
        manifest = self.manifest()
        manifest['data_config'].pop('force_deadband_thresholds', None)
        experiment.validate_manifest(manifest, 'act', 0)

    def test_manifest_rejects_enabled_deadband(self):
        manifest = self.manifest()
        manifest['data_config']['force_deadband_thresholds'] = [1.] * 6
        with self.assertRaisesRegex(RuntimeError, 'data_config|deadband'):
            experiment.validate_manifest(manifest, 'act', 0)

    def test_all_four_commands_keep_reviewed_protocol(self):
        self.assertEqual(experiment.PLAN['seeds'], [0, 1])
        for seed in experiment.PLAN["seeds"]:
            for kind in ('act', 'contact'):
                cmd = experiment.command(kind, seed)
                for flag, value in {'--mode': 'train', '--batch-size': '8', '--steps': '150000',
                                    '--minimum-sampling-epochs': '12000', '--chunk-len': '100',
                                    '--seed': str(seed), '--train-sampling-mode': 'episodic_uniform'}.items():
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)
                self.assertNotIn('--max-sampling-epochs', cmd)
                self.assertNotIn('--force-deadband-thresholds', cmd)
                self.assertIn('--paired-budget', cmd)
                self.assertTrue(cmd[cmd.index('--anchor-manifest') + 1].endswith('/configs/anchors.json'))
                if kind == 'contact':
                    self.assertEqual(cmd[cmd.index('--force-prediction-steps') + 1], '20')
                    self.assertEqual(cmd[cmd.index('--contact-latent-mode') + 1], 'zero')
                    self.assertIn('--strict-force-horizon', cmd)

    def rows(self):
        for step in range(1, 11):
            size = 8
            yield dict(step=step, sample_indices=list(range(size)),
                       sample_episode_ids=[f'e{i}' for i in range(size)],
                       sample_anchor_grid_indices=list(range(size)), learning_rates=[1e-5],
                       batch_size_actual=size, sampling_epoch=(step - 1) // 5 + 1,
                       sampling_epoch_complete=step % 5 == 0)

    def stream(self, rows):
        return io.StringIO(''.join(json.dumps(row) + '\n' for row in rows))

    def test_pair_counts_five_full_batches_per_epoch(self):
        result = experiment.compare_window_logs(self.stream(self.rows()), self.stream(self.rows()))
        self.assertEqual(result['matched_steps'], 10)
        self.assertEqual(result['matched_windows'], 80)

    def test_pair_rejects_different_window_at_same_step(self):
        changed = list(self.rows())
        changed[6]['sample_anchor_grid_indices'][0] += 1
        with self.assertRaisesRegex(RuntimeError, 'paired mismatch at step 7'):
            experiment.compare_window_logs(self.stream(self.rows()), self.stream(changed))

    def test_pair_rejects_partial_batch_for_forty_episodes(self):
        changed = list(self.rows())
        changed[4]['batch_size_actual'] = 2
        with self.assertRaisesRegex(RuntimeError, 'unexpected batch size'):
            experiment.compare_window_logs(self.stream(changed), self.stream(changed))

    def test_selection_cannot_use_checkpoint_after_budget(self):
        evaluate.validate_selection({'decision_step': 20000}, 19500)
        for invalid in (0, 20500):
            with self.assertRaisesRegex(RuntimeError, 'outside decision budget'):
                evaluate.validate_selection({'decision_step': 20000}, invalid)

    def test_seed0_prefers_its_reserved_gpus(self):
        self.assertEqual(experiment.choose_pair(0, [0, 1, 2, 3], False), (0, 1))
        self.assertEqual(experiment.choose_pair(0, [1, 2, 3], False), ())

    def test_seed1_waits_for_an_idle_pair(self):
        self.assertEqual(experiment.choose_pair(1, [2], False), ())
        self.assertEqual(experiment.choose_pair(1, [0, 1], False), ())
        self.assertEqual(experiment.choose_pair(1, [2, 3], False), (2, 3))
        self.assertEqual(experiment.choose_pair(1, [0, 1], True), (0, 1))

    def test_seed1_reuses_seed0_cards_after_pair_verification(self):
        events = []
        def record_job(job):
            events.append((job['name'], job['gpu']))
        def verify(seed):
            events.append(('verify', seed))
        with mock.patch.object(experiment, 'available', side_effect=lambda uuid: uuid in {
                    g['uuid'] for g in experiment.EXPECTED['gpus'] if g['index'] in (0, 1)}), \
             mock.patch.object(experiment, 'write') as write, \
             mock.patch.object(experiment, 'run_job', side_effect=record_job), \
             mock.patch.object(experiment, 'verify_pair', side_effect=verify), \
             mock.patch.object(experiment, 'summarize'):
            experiment.run_queue()
        self.assertCountEqual(events[:2], [('act_seed0', 0), ('contact_seed0', 1)])
        self.assertEqual(events[2], ('verify', 0))
        self.assertCountEqual(events[3:5], [('act_seed1', 0), ('contact_seed1', 1)])
        self.assertEqual(events[5], ('verify', 1))
        self.assertEqual(write.call_args.args[1]['status'], 'completed')

    def test_position_analysis_weights_trajectories_equally(self):
        split = dict(position_order=['center'], condition_groups={name: {'board_position': 'center'}
                     for name in ('short', 'long')}, counts_by_position={'center': {'validation': 2}})
        rows = {name: dict(windows=windows, action_mae_rad=mae, action_prefix10_mae_rad=mae,
                           action_prefix50_mae_rad=mae, action_prefix100_mae_rad=mae)
                for name, windows, mae in [('short', 2, .01), ('long', 20, .03)]}
        result = evaluate.action_metrics_by_position(rows, split)['center']
        self.assertEqual(result['windows'], 22)
        self.assertAlmostEqual(result['action_mae_rad'], .02)
        self.assertAlmostEqual(result['prefix_mae_rad'][10], .02)

    def test_summary_includes_both_seeds(self):
        fake = {"results": {label: {"action_mae_rad": .01} for label in
                ("budget_20000", "budget_50000", "budget_100000", "sufficient")}}
        with mock.patch.object(experiment, "read", return_value=fake), mock.patch.object(experiment, "write") as write:
            experiment.summarize()
        result = write.call_args.args[1]
        for label in result["results"].values():
            for model in label.values():
                self.assertEqual(model['sample_std'], 0.)
                self.assertEqual(model['n_seeds'], 2)

if __name__ == '__main__':
    unittest.main()
