"""Audit required experiment artifacts without running training or refitting any controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nsan.run import PROFILES, atomic_json


def audit(root):
    root = Path(root)

    def read(name):
        return json.loads((root / name).read_text(encoding='utf-8'))

    def verify_runner(stage, groups):
        folder = f'confirm-{stage.lower()}'
        options = read(f'{folder}/manifest.json')['options']
        report = read(f'{folder}/summary.json')
        core = all(report['arms'].get(g, {}).get('n') == 20 for g in groups)
        budget = all(options[key] == PROFILES['confirm'][key] for key in
                     ('train_trials', 'val_trials', 'test_trials', 'eval_every'))
        fixed = (options['readout_delay_ms'], options['teaching_delay_ms'], options['batch_size'],
                 options['input_gain'], options['lr_rec'], options['lr_out']) == (200, 0, 32, 2., .003, .03)
        paired = all(row['n'] == 20 for row in report['comparisons'].values())
        seed_valid = tuple(options['seeds']) == PROFILES['confirm']['seeds']
        return (core and budget and fixed and paired and seed_valid and report['complete'] and
                report['confirmatory']), report['comparisons']

    def rms(arms, group, reference):
        key = 'mean_recurrence_update_rms'
        value = arms[reference][key]
        return abs(arms[group][key] / value - 1) if value > 0 else None

    p0 = read('stage-0-gain2/preflight.json')
    pilot = read('pilot-a-long-gain2-d200/summary.json')
    ad = read('pilot-a-locked-diagnostics/teaching.json')
    a_pass, a_tests = verify_runner('A', ('A0', 'A1', 'A-ret', 'A-scale'))
    b_pass, b_tests = verify_runner('B', ('A1', 'B1', 'B2', 'B3', 'B2-constant', 'B3-constant',
                                         'B2-shuffled', 'B3-shuffled'))
    c_pass, c_tests = verify_runner('C', ('C-L', 'C-S', 'C-I', 'C-S-matched', 'C-I-matched'))
    b_probe = read('confirm-b-frozen-a1.json')['comparisons']['A1:on-off']
    b_gate = read('b-gates-verified/gates.json')
    c_gate = read('c-gate-replay.json')
    c_forward = read('c-forward-probe.json')
    c_holdout = read('confirm-c-spatial-verified/scales.json')
    matching = c_holdout['relative_to_local']
    c_matched = {}
    for g in ('C-S-matched', 'C-I-matched'):
        d = matching[g]
        c_matched[g] = {k: (v is not None and abs(v) <= .10) for k, v in d.items()}
    a_amps = read('confirm-a-report/descriptive.json')['arms']
    b_amps = read('confirm-b-report/descriptive.json')['arms']
    scale_errors = {'A-scale': rms(a_amps, 'A-scale', 'A1'),
                    'B2-constant': rms(b_amps, 'B2-constant', 'B2'),
                    'B3-constant': rms(b_amps, 'B3-constant', 'B3')}
    checks = dict(stage0_stable=(p0['passed'] and len(p0['dynamics']) == 6),
                  stage_a_propagation=all(ad['propagation_checks'].values()),
                  stage_a_distinguishable=(.55 < pilot['arms']['A1']['median_accuracy'] <= .98),
                  stage_a_confirm=a_pass, stage_b_confirm=b_pass, stage_c_confirm=c_pass,
                  stage_b_frozen_path=b_probe['confirmatory'] and b_probe['n'] == 20,
                  stage_b_gate_isolation=b_gate['passed'],
                  stage_c_spatial_diagnostics=len(c_holdout['rows']) == 100 and all(
                      row['max_mean_field_identity_abs_error'] < 1e-6 for row in c_holdout['rows']),
                  stage_c_shared_receiver=all(row['max_shared_spatial_abs_error'] == 0 and
                      row['max_shared_recurrence_abs_error'] < 1e-6 for row in c_holdout['rows']
                      if row['group'] in ('C-S', 'C-S-matched')),
                  stage_c_frozen_c_forward=len(c_forward['rows']) == 10 and all(
                      row['status'] == 'ok' for row in c_forward['rows']),
                  stage_c_equal_norm_replay=len(c_gate['rows']) == 5 and all(
                      row['status'] == 'ok' and row['gate']['virtual_step']['status'] == 'ok' and
                      row['gate']['virtual_step']['max_relative_actual_rec_norm_mismatch'] <= .10
                      for row in c_gate['rows']))
    comparisons = {**a_tests, **b_tests, 'B-F (neural probe R2)': b_probe, **c_tests}
    interpretation = {name: {k: row[k] for k in ('n', 'point', 'interval', 'confidence', 'minimum',
                                                   'supports_positive_practical', 'rules_out_minimum')}
                      for name, row in comparisons.items()}
    return {'technical_artifact_acceptance': all(checks.values()), 'checks': checks,
            'relative_raw_rms_matching_errors_in_training': scale_errors,
            'c_closed_loop_scale_matches_within_10pct': c_matched,
            'research_tests': interpretation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.results)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(f'missing or invalid experimental evidence: {exc}')
    if args.out is not None:
        if args.out.exists():
            parser.error('--out must be a new file')
        atomic_json(args.out, result)
    else:
        print(json.dumps(result, indent=2))
    is_pass = result['technical_artifact_acceptance']
    print('Technical artifact audit: ' + ('PASS' if is_pass else 'FAIL'))
    return 0 if is_pass else 1


if __name__ == '__main__':
    raise SystemExit(main())
