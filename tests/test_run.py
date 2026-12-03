import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from nsan.run import condition_for, reuse_arm, split_seed, summarize


class RunnerTests(unittest.TestCase):
    def test_paired_splits_stable_and_distinct(self):
        kinds = ('train', 'validation', 'test', 'calibration', 'probe_train',
                 'probe_validation', 'probe_test', 'probe_update')
        values = {split_seed(1, use) for use in kinds}
        self.assertEqual(len(values), len(kinds))
        self.assertNotIn(split_seed(2, 'train'), values)

    def test_partial_and_pilot_runs_cannot_claim_confirmation(self):
        seeds, groups = tuple(range(20)), ('A0', 'A1')
        all_rows = [dict(seed=s, group=g, status='ok', reached_at=None,
                         test={'accuracy': .5}, validation={'accuracy': .5})
                    for s in seeds for g in groups]
        complete = summarize(all_rows, 'A', 'confirm', seeds, groups, True)
        self.assertTrue(complete['confirmatory'])
        self.assertTrue(complete['comparisons']['A1-A0']['rules_out_minimum'])
        for rows, profile, standard in ((all_rows[:-1], 'confirm', True),
                                        (all_rows, 'confirm', False), (all_rows, 'pilot', False)):
            result = summarize(rows, 'A', profile, seeds, groups, standard)
            self.assertFalse(result['confirmatory'])
            self.assertIsNone(result['comparisons']['A1-A0']['rules_out_minimum'])

    def test_locked_condition_override_only_changes_requested_switches(self):
        args = SimpleNamespace(scale=None, constant_gate=None)
        gate = condition_for('B2-constant', args, {'B2-constant': {'constant_gate': 1.1}})
        self.assertEqual(gate.constant_gate, 1.1)
        self.assertEqual(gate.beta, 0)
        shared = condition_for('C-S-matched', args, {'C-S-matched': {'beta': .12, 'gamma': .3}})
        self.assertEqual(shared.receptor, 'shared')
        self.assertEqual(shared.beta, .12)
        with self.assertRaises(ValueError):
            condition_for('C-S-matched', args, {})

    def test_reused_arm_records_provenance_and_preserves_original(self):
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'B', Path(tmp) / 'C'
            prefix = source / 'seed-32' / 'B3'
            prefix.mkdir(parents=True)
            before = {'seed': 32, 'group': 'B3', 'status': 'ok'}
            (prefix / 'result.json').write_text(json.dumps(before), encoding='utf8')
            (prefix / 'metrics.jsonl').write_text(json.dumps({'group': 'B3'}) + '\n', encoding='utf8')
            (prefix / 'checkpoint-00032.pt').write_bytes(b'standin')
            arm = reuse_arm(source, target, 32, 'C-L', 'B3', False)
            self.assertEqual(arm['group'], 'C-L')
            self.assertEqual(arm['reused_from'], str(prefix))
            self.assertEqual(json.loads((prefix/'result.json').read_text(encoding='utf8')), before)
            self.assertEqual((target/'seed-32'/'C-L'/'checkpoint-00032.pt').read_bytes(), b'standin')
