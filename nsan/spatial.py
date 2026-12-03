"""Check closed-loop scales at held-out checkpoints; does not fit calibration parameters."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from nsan.model import Condition, ModelConfig
from nsan.probe import load_checkpoint
from nsan.run import atomic_json, parse_groups, parse_seeds, split_seed, tensor_trials
from nsan.task import TaskConfig


def grid_panel(sample, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    features = ('concentration', 'receptor', 'gate')
    fig, axes = plt.subplots(len(sample), len(features), figsize=(8, 2.4 * len(sample)),
                             squeeze=False, layout='constrained')
    for j, key in enumerate(features):
        low = min(np.asarray(record[key]).min() for record in sample.values())
        high = max(np.asarray(record[key]).max() for record in sample.values())
        for i, (name, record) in enumerate(sample.items()):
            img = axes[i, j].imshow(record[key], vmin=low, vmax=max(low + 1e-8, high), cmap='viridis')
            axes[i, j].set_title(f'{name}: {key}')
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        fig.colorbar(img, ax=axes[:, j], shrink=.7)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def measure(model, task, trials, condition, lr_rec, trial_seed, sample):
    x, y, _ = tensor_trials(task, trials, trial_seed, model.device)
    dstep, row_reference, receive, release, gate, grads, actual = [], [], [], [], [], [], []
    rate_sum, time_count, largest_mass_error = 0., 0, 0.
    max_shared_spatial_error = max_shared_recurrence_error = None
    beta = model.config.beta if condition.beta is None else condition.beta
    for i in range(0, trials, 32):
        r = model.simulate(x[i:i+32], y[i:i+32], decision_idx=task.decision_idx,
                           injection_idx=task.injection_idx, condition=condition, diagnostics=True)
        diag = r.diagnostics
        stop = task.decision_idx + 1
        pre_c, pre_r = diag.concentration[:, :stop], diag.receptor[:, :stop]
        pst = diag.spikes[:, :stop]
        rate_sum += pst.sum().item()
        time_count += pst.numel()
        receive.append(pre_r.flatten().cpu())
        release.append(pre_c.flatten().cpu())
        row_reference.append(pre_r.var(dim=-1, unbiased=False).flatten().cpu())
        dstep.append((beta * pre_r).square().flatten().cpu())
        gate.append(diag.gate.flatten().cpu())
        grads.extend(r.g_rec.square().sum(dim=1).tolist())
        before = model.w_rec.clone()
        model.step(r, lr_rec, 0.)
        actual.append((model.w_rec - before).norm().item())
        model.w_rec.copy_(before)
        mean_c = pre_c.mean(dim=2, dtype=torch.float64)
        rhs = model.config.lambda_c * mean_c[:, :-1] + model.config.alpha * pst[:, :-1].mean(dim=2, dtype=torch.float64)
        largest_mass_error = max(largest_mass_error, float((mean_c[:, 1:] - rhs).abs().max()))
        if condition.receptor == 'shared':
            rho, k = model.config.rho, model.config.k
            scalar = pre_r[:, :, 0].double()
            h = mean_c[:, 1:] / (k + mean_c[:, 1:])
            next_scalar = (1 - rho) * scalar[:, :-1] + rho * h
            max_shared_spatial_error = max(max_shared_spatial_error or 0.,
                                           (pre_r - pre_r[:, :, :1]).abs().amax().item())
            max_shared_recurrence_error = max(max_shared_recurrence_error or 0.,
                                               (scalar[:, 1:] - next_scalar).abs().amax().item())
        if sample is not None and i == 0:
            sample.update(concentration=pre_c[0,-1].reshape(model.config.grid_shape).tolist(),
                          receptor=pre_r[0,-1].reshape(model.config.grid_shape).tolist(),
                          gate=diag.gate[0,0].reshape(model.config.grid_shape).tolist())
    r, c, g = (torch.cat(t) for t in (receive, release, gate))
    return dict(mean_rate_hz=rate_sum / time_count * (1000/task.dt_ms), field_mean=c.mean().item(),
                receptor_mean=r.mean().item(), receptor_sd=r.std(unbiased=False).item(),
                receptor_mean_spatial_variance=torch.cat(row_reference).mean().item(),
                threshold_offset_rms=torch.cat(dstep).mean().sqrt().item(),
                gate_mean=g.mean().item(), gate_sd=g.std(unbiased=False).item(),
                gate_min=g.min().item(), gate_max=g.max().item(),
                cumulative_trial_update_rms=math.sqrt(np.mean(grads)),
                actual_one_batch_update_rms=math.sqrt(np.mean(np.square(actual))),
                max_mean_field_identity_abs_error=largest_mass_error,
                max_shared_spatial_abs_error=max_shared_spatial_error,
                max_shared_recurrence_abs_error=max_shared_recurrence_error)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--groups', type=parse_groups)
    p.add_argument('--seeds', type=parse_seeds)
    p.add_argument('--trials', type=int, default=64)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = p.parse_args(argv)
    if args.trials < 8:
        p.error('at least eight diagnostic trials required')
    manifest = json.loads((args.run / 'manifest.json').read_text(encoding='utf8'))
    task = TaskConfig(**manifest['task'])
    config = ModelConfig(**{**manifest['model'], 'grid_shape': tuple(manifest['model']['grid_shape'])})
    groups = args.groups or tuple(manifest['conditions'])
    seeds = args.seeds or tuple(manifest['options']['seeds'])
    if set(groups).difference(manifest['conditions']) or set(seeds).difference(manifest['options']['seeds']):
        p.error('unknown group or seed in chosen run')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows, map_sample = [], {}
    for seed in seeds:
        # Not the training, test, or the calibration stream used to fit scale controls.
        eval_seed = split_seed(seed, 'probe_update')
        for group in groups:
            model, _ = load_checkpoint(args.run, config, seed, group,
                                       manifest['options']['train_trials'], args.device)
            condition = Condition(**manifest['conditions'][group])
            sample = map_sample.setdefault(group, {}) if seed == seeds[0] else None
            row = measure(model, task, args.trials, condition, manifest['options']['lr_rec'], eval_seed, sample)
            rows.append(dict(seed=seed, group=group, **row))
    metrics = ('threshold_offset_rms','cumulative_trial_update_rms','actual_one_batch_update_rms')
    by_group = {name: {k: float(np.mean([row[k] for row in rows if row['group']==name])) for k in metrics}
                for name in groups}
    relative, paired = {}, {}
    ref = by_group.get('C-L')
    if ref:
        lookup = {(row['seed'], row['group']): row for row in rows}
        for name, values in by_group.items():
            relative[name] = {key: (values[key] / ref[key] - 1 if ref[key] else None) for key in metrics}
            for key in metrics:
                each = [lookup[s, name][key] / lookup[s, 'C-L'][key] - 1 for s in seeds
                        if lookup[s, 'C-L'][key] > 0]
                paired.setdefault(name, {})[key] = dict(n=len(each),
                    within_ten_percent=sum(abs(x) <= .10 for x in each),
                    max_relative_abs_error=max(map(abs, each), default=None))
    atomic_json(args.out / 'scales.json', dict(source=str(args.run), task=asdict(task), rows=rows,
                split='probe_update (post-lock, not used for fitting)', trials_per_seed=args.trials,
                rms_seed_mean=by_group, relative_to_local=relative, paired_seed_scale_checks=paired))
    grid_panel(map_sample, args.out / 'spatial-state.png')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
