import contextlib
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from nsan import probe
from nsan.model import Condition, ModelConfig, RSNN
from nsan.run import checkpoint, split_seed
from nsan.task import TaskConfig, make_trials


class RidgeTests(unittest.TestCase):
    def test_train_only_normalization_and_validation_only_alpha_selection(self):
        x = np.array([[0, 7], [2, 7], [4, 7]], dtype=float)
        y = np.array([-3, 1, 5], dtype=float)
        val_x = np.array([[-1, 7], [6, 7]], dtype=float)
        val_y = np.array([-2, 5], dtype=float)
        eval_x = np.array([[-50, -9], [90, 9]], dtype=float)
        eval_y = np.array([-1, 1], dtype=float)
        alphas = (0.01, 3.0, 100.0)
        center = x[:, 0].mean()
        scale = x[:, 0].std()
        standardized = (x[:, 0] - center) / scale
        betas = (standardized @ (y - y.mean())) / (standardized @ standardized + np.array(alphas))
        mse = np.square(((val_x[:, :1] - center) / scale) * betas + y.mean() - val_y[:, None]).mean(0)
        selected = int(np.argmin(mse))
        expected = ((eval_x[:, 0] - center) / scale) * betas[selected] + y.mean()
        actual = probe.ridge_probe(x, y, val_x, val_y, eval_x, eval_y, alphas)
        self.assertEqual(actual['alpha'], alphas[selected])
        self.assertAlmostEqual(actual['validation_mse'], mse[selected])
        self.assertAlmostEqual(actual['mae'], np.abs(expected - eval_y).mean())
        changed = probe.ridge_probe(x, y, val_x, val_y, eval_x * 20, -eval_y, alphas)
        self.assertEqual(changed['alpha'], actual['alpha'])
        self.assertEqual(changed['validation_mse'], actual['validation_mse'])

    def test_degenerate_r2_and_penalty_validation(self):
        x = np.ones((3, 2))
        y = np.ones(3)
        metrics = probe.ridge_probe(x, y, x, y, x, y)
        self.assertEqual(metrics['mae'], 0)
        self.assertEqual(metrics['accuracy'], 1)
        self.assertIsNone(metrics['r2'])
        with self.assertRaises(ValueError):
            probe.ridge_probe(x, y, x, y, x, y, (0,))


class FrozenProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.cfg = ModelConfig(grid_shape=(3, 3), input_gain=2, in_density=0.5,
                               rec_density=0.5, out_density=0.8, update_steps=4)
        self.task = TaskConfig(readout_delay_ms=0, teaching_delay_ms=10, update_steps=4)
        self.model = RSNN(self.cfg, seed=83, dtype=torch.float64)
        self.on = Condition(beta=None, teaching='off')

    def test_frozen_features_exclude_labels_and_postdecision_inputs(self):
        samples = make_trials(self.task, 8, 71)
        alternate_spikes = samples.spikes.copy()
        alternate_spikes[:, self.task.decision_idx + 1:] ^= True
        altered = replace(samples, spikes=alternate_spikes, labels=1 - samples.labels)
        expected, stats = probe.frozen_features(self.model, samples, self.task, self.on, 4)
        actual, altered_stats = probe.frozen_features(self.model, altered, self.task, self.on, 4)
        self.assertGreater(stats['mean_firing_hz'], 0)
        self.assertAlmostEqual(stats['accuracy'] + altered_stats['accuracy'], 1)
        for name in probe.FEATURES:
            np.testing.assert_array_equal(actual[name], expected[name])
        self.assertLess(stats['concentration_mass_recurrence_max_abs'], 1e-12)

    def test_c_forward_variants_preserve_weights_and_share_receptor_only_where_intended(self):
        controls = probe.forward_variants(Condition.for_group('C-S'), 'c-forward')
        self.assertEqual(controls['local'].receptor, 'local')
        self.assertEqual(controls['shared'].receptor, 'shared')
        self.assertEqual(controls['accumulation'].mu_c, 0)
        self.assertTrue(all(c.teaching == 'off' and c.gamma == 0 for c in controls.values()))
        weights = self.model.w_rec.clone(), self.model.w_out.clone()
        samples = make_trials(self.task, 8, 71)
        _, local = probe.frozen_features(self.model, samples, self.task, controls['local'], 4)
        _, shared = probe.frozen_features(self.model, samples, self.task, controls['shared'], 4)
        self.assertGreater(local['receptor_spatial_rms_sd'], 0)
        self.assertLess(shared['receptor_spatial_rms_sd'], 1e-12)
        self.assertTrue(torch.equal(weights[0], self.model.w_rec))
        self.assertTrue(torch.equal(weights[1], self.model.w_out))

    def test_matched_direction_copes_with_zero_updates(self):
        reference = torch.tensor([[3., 4.], [0., 0.], [1., 0.]], dtype=torch.float64)
        candidate = torch.tensor([[0., 2.], [1., 0.], [0., 0.]], dtype=torch.float64)
        matched, valid = probe.matched_update(reference, candidate, 1e-10)
        torch.testing.assert_close(matched, torch.tensor([[0., 5.], [0., 0.], [0., 0.]], dtype=torch.float64))
        self.assertEqual(valid.tolist(), [True, False, False])
        stats = probe.direction_summary(reference, candidate, 1e-10)
        self.assertEqual(stats['n_direction_valid'], 1)
        self.assertAlmostEqual(stats['near_zero_fraction'], 2 / 3)
        self.assertAlmostEqual(stats['mean_cosine'], 0.8)

    def test_same_trajectory_gate_replay_bptt_and_virtual_norm_matching(self):
        train_seed = probe.data_seed(83, 'probe_train')
        update_seed = probe.data_seed(83, 'probe_update')
        self.assertNotEqual(train_seed, update_seed)
        train = make_trials(self.task, 8, train_seed)
        update = make_trials(self.task, 8, update_seed)
        weights = self.model.w_rec.clone(), self.model.w_out.clone()
        report = probe.gate_probe(self.model, self.task, Condition.for_group('C-L'), train,
                                  batch_size=4, minimum_norm=1e-10, bptt_trials=1,
                                  update=update, lr_rec=0.1, lr_out=0.01)
        self.assertEqual(report['forward_condition']['receptor'], 'local')
        self.assertEqual(set(report['comparisons']), {'local', 'shared', 'accumulation', 'shuffled'})
        self.assertAlmostEqual(report['comparisons']['local']['vs_local']['mean_cosine'], 1)
        self.assertEqual(report['comparisons']['shared']['vs_bptt']['n'], 1)
        step = report['virtual_step']
        self.assertEqual(step['status'], 'ok')
        local = step['variants']['local']
        self.assertGreater(local['actual_rec_step_norm'], 0)
        for value in step['variants'].values():
            self.assertAlmostEqual(value['actual_rec_step_norm'], local['actual_rec_step_norm'], places=13)
        self.assertTrue(torch.equal(weights[0], self.model.w_rec))
        self.assertTrue(torch.equal(weights[1], self.model.w_out))

    def test_manifest_cli_restores_learned_weights_and_marks_exploration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'seed-83' / 'A1'
            out.mkdir(parents=True)
            feedback = self.model.b.clone()
            self.model.w_rec[self.model.m_rec] *= 0.7
            self.model.w_out[self.model.m_out] *= 1.2
            checkpoint(out, self.model, 16)
            manifest = dict(options=dict(profile='pilot', train_trials=16, seeds=[83], lr_rec=0.001, lr_out=0.01),
                            task=asdict(self.task), model=asdict(self.cfg),
                            conditions={'A1': asdict(Condition.for_group('A1'))})
            path = root / 'manifest.json'
            path.write_text(json.dumps(manifest), encoding='utf-8')
            restored, _ = probe.load_checkpoint(root, self.cfg, 83, 'A1', 16)
            torch.testing.assert_close(restored.w_rec, self.model.w_rec)
            torch.testing.assert_close(restored.w_out, self.model.w_out)
            torch.testing.assert_close(restored.b, feedback)
            args = ['--run', str(path), '--device', 'cpu', '--train-trials', '16',
                    '--validation-trials', '8', '--eval-trials', '8', '--batch-size', '4']
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(probe.main(args), 0)
            result = json.loads(stream.getvalue())
            self.assertEqual(result['mode'], 'bf')
            self.assertEqual(result['profile'], 'pilot')
            self.assertFalse(result['confirmatory'])
            self.assertEqual(result['checkpoint_count'], 16)
            self.assertTrue(result['probe_window']['overlaps_cues'])
            splits = result['splits']
            self.assertEqual(splits['evaluation']['partition'], 'probe_pilot_holdout')
            seeds = result['split_seeds']['83']
            reserved = {split_seed(83, split) for split in ('train', 'validation', 'test', 'probe_test')}
            self.assertEqual(len(set(seeds.values())), 3)
            self.assertFalse(set(seeds.values()) & reserved)
            row, = result['rows']
            self.assertEqual(set(row['variants']['on']['probes']), set(probe.FEATURES))
            statistic = result['comparisons']['A1:on-off']
            self.assertTrue(statistic['primary'])
            self.assertIn('83', statistic['paired_differences'])
            with self.assertRaisesRegex(ValueError, 'requires a confirm runner manifest'):
                probe.run(probe.parser().parse_args(args + ['--profile', 'confirm']))


if __name__ == '__main__':
    unittest.main()
