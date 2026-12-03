"""Plot a completed runner's learning curves and export paired control contrasts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from nsan.analysis import paired_estimate
from nsan.run import atomic_json


def load_run(run):
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    groups = list(manifest['conditions'])
    rows, results = [], {}
    for group in groups:
        for seed in manifest['options']['seeds']:
            prefix = run / f'seed-{seed}' / group
            final = prefix / 'result.json'
            if not final.is_file():
                continue
            result = json.loads(final.read_text(encoding='utf-8'))
            results[group, seed] = result
            rows.extend(json.loads(line) for line in
                        (prefix / 'metrics.jsonl').read_text(encoding='utf-8').splitlines())
    return manifest, rows, results


def diagnostic_contrasts(stage):
    return {
        'A': [('A1', 'A-ret'), ('A1', 'A-scale'), ('A-dense-diffuse', 'A-dense-direct')],
        'B': [('B2', 'B2-constant'), ('B2', 'B2-shuffled'), ('B3', 'B3-constant'),
              ('B3', 'B3-shuffled'), ('B3', 'B1')],
        'C': [('C-L', 'C-S-matched'), ('C-L', 'C-I-matched'), ('C-L-gate-only', 'C-S-gate-only')],
    }[stage]


def learning_curve(rows, groups, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = defaultdict(list)
    for row in rows:
        if row['split'] == 'validation':
            values[row['group'], row['trials']].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for group in groups:
        points = sorted((n, v) for (g, n), v in values.items() if g == group)
        if not points:
            continue
        x, raw = zip(*points)
        for (ax, key, y_label) in zip(axes, ('accuracy', 'cross_entropy'),
                                      ('Validation accuracy', 'Validation cross-entropy')):
            means = np.array([np.mean([p[key] for p in ps]) for ps in raw])
            se = np.array([np.std([p[key] for p in ps], ddof=1) / np.sqrt(len(ps))
                           if len(ps) > 1 else 0 for ps in raw])
            line, = ax.plot(x, means, label=group)
            ax.fill_between(x, means-se, means+se, alpha=.13, color=line.get_color())
            ax.set_xlabel('Training trials')
            ax.set_ylabel(y_label)
    axes[0].axhline(.5, ls=':', color='0.4', linewidth=1)
    axes[1].legend(loc='best', fontsize='small')
    fig.savefig(target, dpi=150)
    plt.close(fig)


def summarize(run, out):
    manifest, rows, results = load_run(run)
    options = manifest['options']
    stage, profile = options['stage'], options['profile']
    split = 'test' if profile == 'confirm' else 'validation'
    valid = {pair: r for pair, r in results.items() if r['status'] == 'ok'}
    arms, controls = {}, {}
    for group in manifest['conditions']:
        arm = [r for (g, _), r in valid.items() if g == group]
        if not arm:
            continue
        arms[group] = {'n': len(arm), 'mean_accuracy': float(np.mean([r[split]['accuracy'] for r in arm])),
                       'mean_cross_entropy': float(np.mean([r[split]['cross_entropy'] for r in arm])),
                       'mean_recurrence_update_rms': float(np.mean([r['raw_recurrent_rms'] for r in arm])),
                       'reached': sum(r['reached_at'] is not None for r in arm),
                       'accuracy_by_margin': {key: float(np.mean([
                           r[split]['by_margin'][key]['accuracy'] for r in arm])) for key in ('1','3','5','7')
                           if all(r[split]['by_margin'][key]['n'] for r in arm)}}
    for a, b in diagnostic_contrasts(stage):
        paired = {seed: valid[a, seed][split]['accuracy'] - valid[b, seed][split]['accuracy']
                  for seed in options['seeds'] if (a, seed) in valid and (b, seed) in valid}
        if not paired:
            continue
        desc = paired_estimate(list(paired.values()))
        controls[f'{a} minus {b}'] = {key: desc[key] for key in ('point','interval','n')}
    learning_curve(rows, manifest['conditions'], out / 'learning-curves.png')
    atomic_json(out / 'descriptive.json', dict(profile=profile, stage=stage, endpoints=split, source=str(run),
                seed_count=len(options['seeds']), arms=arms, exploratory_control_contrasts=controls))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    summarize(args.run, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
