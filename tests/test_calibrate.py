from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from nsan import calibrate
from nsan.model import Condition, ModelConfig, RSNN
from nsan.run import checkpoint, split_seed
from nsan.task import TaskConfig, make_trials


class ScaleFitTests(unittest.TestCase):
    def test_constant_and_beta_exact_matches_and_bounds(self):
        value, report = calibrate.fit_constant(2.5, 2.0, 0.1, 1e-10)
        self.assertEqual(value, 1.25)
        self.assertTrue(report['matched'])
        self.assertEqual(report['relative_error'], 0)
        value, report = calibrate.fit_constant(0, 0, 0.1, 1e-10)
        self.assertEqual(value, 1)
        self.assertFalse(report['identifiable'])
        self.assertFalse(report['matched'])
        self.assertIsNone(report['relative_error'])
        value, report = calibrate.fit_beta(0.2, 0.5, 0.5, 0.1, 0.1, 1e-10)
        self.assertAlmostEqual(value, 0.4)
        self.assertTrue(report['matched'])
        value, report = calibrate.fit_beta(0.2, 0.1, 0.5, 0.1, 0.1, 1e-10)
        self.assertEqual(value, 0.5)
        self.assertTrue(report['hit_bound'])
        self.assertFalse(report['matched'])

    def test_gamma_handles_signed_nonmonotone_and_unreachable_rms(self):
        rms_at = lambda gamma: 0.5 + (gamma - 0.5) ** 2
        value, report = calibrate.fit_gamma(rms_at, 0.54, 1.0, 0.8, 0.1, 1e-10)
        self.assertAlmostEqual(value, 0.7, places=7)
        self.assertTrue(report['matched'])
        value, report = calibrate.fit_gamma(math.exp, 4.0, 1.0, 0.4, 0.1, 1e-10)
        self.assertEqual(value, 1.0)
        self.assertTrue(report['hit_bound'])
        self.assertFalse(report['matched'])


class CalibrationReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.task = TaskConfig(update_steps=4)
        self.cfg = ModelConfig(grid_shape=(3, 3), input_gain=2, in_density=0.5,
                               out_density=0.8, rec_density=0.5, update_steps=4)
        self.seed = 7101
        self.model = RSNN(self.cfg, seed=self.seed, dtype=torch.float64)

    def test_compressed_squared_norm_replay_equals_model(self):
        trials = make_trials(self.task, 8, split_seed(self.seed, 'calibration'))
        condition = Condition.for_group('B3')
        result = self.model.simulate(torch.as_tensor(trials.spikes), torch.as_tensor(trials.labels),
                                     decision_idx=self.task.decision_idx,
                                     injection_idx=self.task.injection_idx,
                                     condition=condition, diagnostics=True)
        d = result.diagnostics
        hist = calibrate.receptor_replay(self.model, d.spikes, mode='local', mu=self.cfg.mu_c)
        torch.testing.assert_close(hist, d.receptor, atol=1e-12, rtol=1e-12)
        win = slice(self.task.injection_idx, self.task.injection_idx + self.task.update_steps)
        shared = calibrate.receptor_replay(self.model, d.spikes, mode='shared', mu=self.cfg.mu_c)
        compressed = calibrate.GateRmsBatch.from_result(self.model, result, {'shared': shared[:, win]})
        for gamma in (0, 0.4, 1.0):
            expected = self.model.replay_gate(result, gate=(gamma * shared[:, win]).exp())
            self.assertAlmostEqual(compressed.sumsq('shared', gamma), expected.square().sum().item(), places=12)

    def test_cli_emits_only_accepted_keys_and_uses_calibration_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            conditions = {name: asdict(Condition.for_group(name)) for name in ('A1', 'B1', 'B3')}
            for group in conditions:
                destination = root / f'seed-{self.seed}' / group
                destination.mkdir(parents=True)
                checkpoint(destination, self.model, 16)
            manifest = dict(options=dict(profile='pilot', train_trials=16, seeds=[self.seed],
                                         lr_rec=0.003, lr_out=0.03), task=asdict(self.task),
                            model=asdict(self.cfg), conditions=conditions)
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            overrides, report = root / 'overrides.json', root / 'report.json'
            args = ['--run', str(root), '--out', str(overrides), '--report', str(report),
                    '--trials', '8', '--batch-size', '4', '--seeds', str(self.seed), '--device', 'cpu']
            with patch.object(calibrate, 'make_trials', wraps=make_trials) as used:
                self.assertEqual(calibrate.main(args), 0)
            self.assertEqual([call.args[2] for call in used.call_args_list], [split_seed(self.seed, 'calibration')] * 3)
            config = json.loads(overrides.read_text(encoding='utf-8'))
            detail = json.loads(report.read_text(encoding='utf-8'))
            expected = {'B2-constant': {'constant_gate'}, 'B3-constant': {'constant_gate'},
                        'C-S-matched': {'beta', 'gamma'}, 'C-I-matched': {'beta', 'gamma'}}
            self.assertEqual({name: set(values) for name, values in config.items()}, expected)
            self.assertEqual(config, detail['overrides'])
            self.assertEqual(detail['split'], 'calibration')
            for name in ('B2-constant', 'B3-constant'):
                self.assertTrue(detail['comparators'][name]['gradient_rms']['matched'])
            for name in ('C-S-matched', 'C-I-matched'):
                info = detail['comparators'][name]
                self.assertIn('variance', info['local_receptor'])
                self.assertIn('relative_error', info['threshold_rms'])
                self.assertTrue(0 <= config[name]['beta'] <= 0.5)
                self.assertTrue(0 <= config[name]['gamma'] <= math.log(3))
            confirm_args = args[:-2] + ['--seeds', '7201']
            with self.assertRaisesRegex(ValueError, 'confirmation seeds'):
                calibrate.calibrate(calibrate.parser().parse_args(confirm_args))


if __name__ == '__main__':
    unittest.main()
