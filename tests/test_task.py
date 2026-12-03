import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from nsan import task
from nsan.task import TaskConfig, make_trials


class TaskTimingTests(unittest.TestCase):
    def test_default_timing_uses_cue_seven_active_end(self):
        cfg = TaskConfig()
        self.assertEqual(cfg.dt_ms, 5)
        self.assertEqual(cfg.cue_slot_steps, 20)
        self.assertEqual(cfg.cue_active_steps, 10)
        self.assertEqual(cfg.last_cue_idx, 129)
        self.assertEqual(cfg.decision_idx, 169)
        self.assertEqual(cfg.injection_idx, 169)
        self.assertEqual(cfg.update_steps, 32)
        self.assertEqual(cfg.n_steps, 201)
        self.assertEqual(cfg.n_steps - 1, cfg.injection_idx + 31)

    def test_delay_scans_keep_inclusive_window_length(self):
        for delay, decision_idx in ((0, 129), (200, 169), (400, 209)):
            with self.subTest(readout_delay_ms=delay):
                cfg = TaskConfig(readout_delay_ms=delay)
                self.assertEqual(cfg.decision_idx, decision_idx)
                self.assertEqual(cfg.injection_idx, decision_idx)
                self.assertEqual(cfg.n_steps, decision_idx + 32)
        for delay, injection_idx in ((0, 169), (50, 179), (100, 189), (200, 209)):
            with self.subTest(teaching_delay_ms=delay):
                cfg = TaskConfig(teaching_delay_ms=delay)
                self.assertEqual(cfg.decision_idx, 169)
                self.assertEqual(cfg.injection_idx, injection_idx)
                self.assertEqual(cfg.n_steps, injection_idx + 32)

    def test_other_step_size_and_one_step_window(self):
        cfg = TaskConfig(dt_ms=2.5, readout_delay_ms=0, teaching_delay_ms=7.5, update_steps=1)
        self.assertEqual(cfg.last_cue_idx, 259)
        self.assertEqual(cfg.decision_idx, 259)
        self.assertEqual(cfg.injection_idx, 262)
        self.assertEqual(cfg.n_steps, 263)
        self.assertEqual(make_trials(cfg, 1, 2).spikes.shape, (1, 263, 32))

    def test_invalid_task_timing(self):
        for params in (
            {"dt_ms": 0},
            {"dt_ms": 20},  # divides the slot but not its active segment
            {"dt_ms": float("nan")},
            {"readout_delay_ms": 201},
            {"readout_delay_ms": -5},
            {"teaching_delay_ms": 1},
            {"teaching_delay_ms": float("inf")},
            {"update_steps": 0},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                TaskConfig(**params)
        with self.assertRaises(TypeError):
            TaskConfig(update_steps=1.5)


class TaskSamplingTests(unittest.TestCase):
    def test_arrays_labels_and_margin_balance(self):
        cfg = TaskConfig(readout_delay_ms=0, update_steps=1)
        margins = np.arange(-7, 8, 2)
        for n in (0, 1, 7, 8, 13, 32, 39, 64):
            with self.subTest(n=n):
                trials = make_trials(cfg, n, 12)
                self.assertEqual(trials.spikes.shape, (n, 130, 32))
                self.assertEqual(trials.spikes.dtype, np.bool_)
                self.assertEqual(trials.cues.shape, (n, 7))
                self.assertTrue(np.isin(trials.cues, [-1, 1]).all())
                self.assertEqual(trials.delta.shape, (n,))
                self.assertTrue(np.issubdtype(trials.delta.dtype, np.signedinteger))
                self.assertEqual(trials.labels.shape, (n,))
                self.assertEqual(trials.labels.dtype, np.int64)
                np.testing.assert_array_equal(trials.delta, trials.cues.sum(axis=1))
                np.testing.assert_array_equal(trials.labels, trials.delta > 0)
                counts = np.count_nonzero(trials.delta[:, None] == margins, axis=0)
                base, remainder = divmod(n, 8)
                self.assertEqual(sorted(counts), [base] * (8 - remainder) + [base + 1] * remainder)
        with self.assertRaises(ValueError):
            make_trials(cfg, -1, 12)

    def test_orders_are_sampled_within_margin(self):
        cfg = TaskConfig(dt_ms=50, readout_delay_ms=0, update_steps=1)
        trials = make_trials(cfg, 4096, 93)
        self.assertEqual(np.unique(trials.cues, axis=0).shape, (128, 7))
        self.assertTrue(np.any(np.diff(trials.delta) < 0))  # not ordered by margin
        self.assertTrue(np.any(np.diff(trials.delta) > 0))

    def test_reproducibility_and_seed_separation(self):
        cfg = TaskConfig()
        original = make_trials(cfg, 53, 43)
        replay = make_trials(cfg, 53, 43)
        other = make_trials(cfg, 53, 44)
        for name in ("spikes", "cues", "labels", "delta"):
            np.testing.assert_array_equal(getattr(original, name), getattr(replay, name))
        self.assertFalse(np.array_equal(original.cues, other.cues))
        self.assertFalse(np.array_equal(original.spikes, other.spikes))

    def test_both_delays_preserve_every_overlapping_time_step(self):
        cfg = TaskConfig()
        original = make_trials(cfg, 33, 987)
        for changes in (
            {"readout_delay_ms": 0},
            {"readout_delay_ms": 400},
            {"teaching_delay_ms": 50},
            {"teaching_delay_ms": 200},
            {"readout_delay_ms": 0, "teaching_delay_ms": 200},
            {"readout_delay_ms": 400, "teaching_delay_ms": 100},
        ):
            with self.subTest(changes=changes):
                shifted_cfg = replace(cfg, **changes)
                shifted = make_trials(shifted_cfg, 33, 987)
                self.assertEqual(shifted.spikes.shape, (33, shifted_cfg.n_steps, 32))
                overlap = min(cfg.n_steps, shifted_cfg.n_steps)
                np.testing.assert_array_equal(original.spikes[:, :overlap], shifted.spikes[:, :overlap])
                for name in ("cues", "labels", "delta"):
                    np.testing.assert_array_equal(getattr(original, name), getattr(shifted, name))

    def test_flipping_all_cues_and_labels_cannot_change_blank_inputs(self):
        cfg = TaskConfig(teaching_delay_ms=100)
        original = make_trials(cfg, 64, 123)
        # Counterfactual cue pools preserve their sizes, so RNG draws stay paired
        # while every sampled cue and label changes.
        flipped_pools = tuple(-pool for pool in task._TEMPLATES_BY_MARGIN)
        with patch.object(task, "_TEMPLATES_BY_MARGIN", flipped_pools):
            flipped = make_trials(cfg, 64, 123)
        np.testing.assert_array_equal(flipped.cues, -original.cues)
        np.testing.assert_array_equal(flipped.labels, 1 - original.labels)
        times = np.arange(cfg.n_steps)
        active = (times // 20 < 7) & (times % 20 < 10)
        np.testing.assert_array_equal(original.spikes[:, ~active], flipped.spikes[:, ~active])
        self.assertFalse(np.array_equal(original.spikes[:, active], flipped.spikes[:, active]))

    def test_input_probabilities_and_active_boundaries(self):
        cfg = TaskConfig(teaching_delay_ms=100)
        trials = make_trials(cfg, 1024, 2026)
        cue_prob = 1 - math.exp(-40 * 0.005)
        background_prob = 1 - math.exp(-2 * 0.005)
        # Check each time step on both channel groups, by the current cue's side.
        # Tolerances are wide relative to sampling error at this fixed seed.
        for cue_idx in range(7):
            start = cue_idx * 20
            slot = trials.spikes[:, start : start + 20]
            for cue in (1, -1):
                trials_with_cue = slot[trials.cues[:, cue_idx] == cue]
                active_ch = slice(0, 16) if cue == 1 else slice(16, 32)
                quiet_ch = slice(16, 32) if cue == 1 else slice(0, 16)
                with self.subTest(cue_idx=cue_idx, cue=cue):
                    np.testing.assert_allclose(
                        trials_with_cue[:, :10, active_ch].mean(axis=(0, 2)),
                        cue_prob, atol=0.016, rtol=0,
                    )
                    np.testing.assert_allclose(
                        trials_with_cue[:, :, quiet_ch].mean(axis=(0, 2)),
                        background_prob, atol=0.006, rtol=0,
                    )
                    np.testing.assert_allclose(
                        trials_with_cue[:, 10:, active_ch].mean(axis=(0, 2)),
                        background_prob, atol=0.006, rtol=0,
                    )
        np.testing.assert_allclose(
            trials.spikes[:, 130:].mean(axis=0), background_prob, atol=0.016, rtol=0,
        )


if __name__ == "__main__":
    unittest.main()
