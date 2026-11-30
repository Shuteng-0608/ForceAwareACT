"""Checks for materializing the D455 experiment without starting training."""

import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'materialize.py'
spec = importlib.util.spec_from_file_location('wwb50_materialize', SOURCE)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


class MaterializeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.baseline = self.root / 'dual'
        configs = self.baseline / 'configs'
        configs.mkdir(parents=True)
        self.output = self.root / 'single'
        self.training_file = self.repo / 'train.py'
        self.training_file.write_text('# frozen training source\n')
        source_hash = hashlib.sha256(self.training_file.read_bytes()).hexdigest()
        self.write_json(self.baseline / 'CODE_MANIFEST.json', {'files': {'train.py': source_hash}})
        self.write_json(configs / 'split.json', {'train_episode_ids': ['a'], 'validation_episode_ids': ['b']})
        split_hash = hashlib.sha256((configs / 'split.json').read_bytes()).hexdigest()
        self.write_json(self.baseline / 'PLAN.json', {'split': {'counts': [40, 10, 0], 'per_position': [8, 2],
                                                               'sha256': split_hash}})
        self.write_json(configs / 'lr.json', {})
        self.write_json(configs / 'optimization.json', {})
        config = {'camera_names': ['d455', 'd405'], 'force_deadband_thresholds': None}
        for name in recipe.DUAL_CONFIGS.values():
            self.write_json(configs / name, config)
        self.write_json(self.baseline / 'LAUNCH_EXPECTATIONS.json', {
            'data_config': config, 'model_configs': {kind: {'num_cameras': 2} for kind in recipe.KINDS},
        })
        jobs = []
        for seed in recipe.SEEDS:
            for kind in recipe.KINDS:
                argv = ['--seed', str(seed), '--batch-size', '8']
                for flag in ('--data-config', '--optimization-config', '--split', '--lr-schedule-config',
                             '--output-dir'):
                    argv.extend([flag, str(self.baseline / 'old')])
                jobs.append({'name': f'{kind}_seed{seed}', 'argv': argv})
        self.write_json(self.baseline / 'REVIEW_COMMANDS.json', {'jobs': jobs})

    def write_json(self, path, contents):
        path.write_text(json.dumps(contents))

    def test_creates_reviewed_single_camera_jobs(self):
        recipe.materialize(self.baseline, self.output, repo=self.repo)
        expected = recipe.read_json(self.output / 'LAUNCH_EXPECTATIONS.json')
        jobs = recipe.read_json(self.output / 'REVIEW_COMMANDS.json')['jobs']
        self.assertEqual(expected['data_config']['camera_names'], ['d455'])
        self.assertIsNone(expected['data_config']['force_deadband_thresholds'])
        self.assertTrue(all(cfg['num_cameras'] == 1 for cfg in expected['model_configs'].values()))
        self.assertEqual([job['gpu'] for job in jobs], [0, 1, None, None])
        for job in jobs:
            self.assertEqual(job['argv'][-2:], ['--anchor-manifest', str(self.output / 'configs/anchors.json')])
        self.assertEqual((self.output / 'code/train.py').read_bytes(), self.training_file.read_bytes())
        self.assertFalse((self.output / 'queue_state.json').exists())

    def test_rejects_source_drift_before_creating_any_output(self):
        self.training_file.write_text('# modified training source\n')
        with self.assertRaisesRegex(ValueError, 'training source differs'):
            recipe.materialize(self.baseline, self.output, repo=self.repo)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
