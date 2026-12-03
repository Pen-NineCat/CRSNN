"""Fit B/C scale controls to pilot checkpoints using only the calibration split."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from nsan.model import Condition, ModelConfig
from nsan.probe import load_checkpoint, source_hash_status, trial_batches
from nsan.run import PROFILES, parse_seeds, split_seed
from nsan.task import TaskConfig, make_trials


@dataclass
class Moments:
    count: int = 0
    total: float = 0.0
    sumsq: float = 0.0

    def add(self, value):
        value = value.to(torch.float64)
        self.count += value.numel()
        self.total += value.sum().item()
        self.sumsq += value.square().sum().item()

    def report(self, scale=1.0):
        mean = self.total / self.count
        square_mean = self.sumsq / self.count
        return dict(n=self.count, mean=scale * mean, rms=abs(scale) * math.sqrt(square_mean),
                    variance=scale ** 2 * max(0.0, square_mean - mean ** 2))


def recurrent_rms(gradients):
    """RMS across trials of the L2 norm on all active recurrent edges."""
    gradients = gradients.to(torch.float64)
    return gradients.square().sum(dim=-1).mean().sqrt().item()


def matching(target, actual, tolerance, min_signal):
    absolute = abs(actual - target)
    identifiable = target > min_signal
    relative = absolute / target if identifiable else None
    return dict(target=target, actual=actual, absolute_error=absolute, relative_error=relative,
                matched=identifiable and relative <= tolerance)


def fit_constant(target, unmodulated, tolerance, min_signal):
    # Use the neutral gate when the ratio is unidentifiable; do not claim a match.
    identifiable = min(target, unmodulated) > min_signal
    value = target / unmodulated if identifiable else 1.0
    score = matching(target, value * unmodulated, tolerance, min_signal)
    score['matched'] &= identifiable
    return value, dict(identifiable=identifiable, unmodulated_rms=unmodulated, **score)


def fit_beta(target, receptor_rms, maximum, fallback, tolerance, min_signal):
    identifiable = min(target, receptor_rms) > min_signal
    unconstrained = target / receptor_rms if identifiable else None
    value = min(maximum, max(0.0, unconstrained if identifiable else fallback))
    score = matching(target, value * receptor_rms, tolerance, min_signal)
    score['matched'] &= identifiable
    return value, dict(identifiable=identifiable, unconstrained_beta=unconstrained,
                       hit_bound=value in (0.0, maximum), **score)


def fit_gamma(rms_at, target, maximum, reference_gamma, tolerance, min_signal):
    """Find a bounded RMS match without assuming monotonicity under signed teaching.

    Scan a fixed grid; bisect each observed crossing, then prefer a matching
    root nearest the original gamma. Without a crossing, refine the interval
    nearest the grid minimum. A coarse scan is not a proof of global optimality.
    """
    grid = np.linspace(0, maximum, 33).tolist()
    values = [rms_at(g) for g in grid]
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError('non-finite gamma calibration RMS')
    identifiable = target > min_signal and max(values) > min_signal
    if not identifiable:
        value = min(maximum, max(0.0, reference_gamma))
    else:
        original = min(maximum, max(0.0, reference_gamma))
        roots = [g for g, rms in zip(grid, values) if rms == target]
        if math.isclose(rms_at(original), target, rel_tol=1e-12, abs_tol=min_signal):
            roots.append(original)
        for lo, hi, v_lo, v_hi in zip(grid, grid[1:], values, values[1:]):
            if (v_lo - target) * (v_hi - target) >= 0:
                continue
            for _ in range(22):
                middle = (lo + hi) / 2
                v_mid = rms_at(middle)
                if (v_mid - target) * (v_lo - target) > 0:
                    lo, v_lo = middle, v_mid
                else:
                    hi = middle
            roots.append((lo + hi) / 2)
        if roots:
            value = min(roots, key=lambda g: abs(g - original))
        else:
            best = min(range(len(values)), key=lambda i: (abs(values[i] - target), abs(grid[i] - original)))
            lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
            distance = lambda g: abs(rms_at(g) - target)
            for _ in range(15):
                a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
                if distance(a) <= distance(b):
                    hi = b
                else:
                    lo = a
            value = min((grid[best], original, (lo + hi) / 2), key=distance)
    score = matching(target, rms_at(value), tolerance, min_signal)
    score['matched'] &= identifiable
    return value, dict(identifiable=identifiable, hit_bound=value in (0.0, maximum),
                       sampled_rms_range=[min(values), max(values)], **score)


def receptor_replay(model, spikes, *, mode, mu):
    """Read the receptor before the release of each recorded input step."""
    c = r = torch.zeros_like(spikes[:, 0])
    states = []
    for t in range(spikes.shape[1]):
        states.append(r)
        if t + 1 < spikes.shape[1]:
            c, r = model._field_step(c, r, spikes[:, t], mu, mode)
    return torch.stack(states, dim=1)


@dataclass
class GateRmsBatch:
    """Compressed replay: sum squared decision traces by postsynaptic cell."""
    signal: np.ndarray   # [trial, update step, neuron]
    trace_sumsq: np.ndarray  # [trial, neuron]
    receptors: dict[str, np.ndarray]

    @classmethod
    def from_result(cls, model, result, receptor_windows):
        d = result.diagnostics
        e2 = d.decision_trace.to(torch.float64).square()
        post_mass = torch.zeros_like(d.teaching[:, 0], dtype=torch.float64)
        post_mass.scatter_add_(1, model.rec_dst.expand_as(e2), e2)
        wt = d.teaching.to(torch.float64) * d.trace_decay[None, :, None].to(torch.float64)
        return cls(wt.cpu().numpy(), post_mass.cpu().numpy(), {
            key: value.to(torch.float64).cpu().numpy().copy() for key, value in receptor_windows.items()})

    def sumsq(self, name, gamma):
        total = (self.signal * np.exp(gamma * self.receptors[name])).sum(axis=1)
        return np.sum(self.trace_sumsq * np.square(total)).item()


def observed_group(run_path, manifest, group, task, model_cfg, seeds, args):
    options = manifest['options']
    count = options['train_trials'] if args.count is None else args.count
    source = Condition(**manifest['conditions'][group])
    is_c = group in {'B3', 'C-L'}
    condition = replace(source, beta=0.0 if group == 'A1' else None, gamma=None,
                        constant_gate=None, shuffle_gate=False)
    if (condition.teaching != 'diffuse' or condition.receptor != 'local'
            or condition.teaching_scale != 1 or condition.feedback != 'sparse'
            or condition.mu_c is not None or condition.threshold_offset != 0):
        raise ValueError(f'{group}: calibration requires the unmodified local, sparse-diffuse reference')
    devices = args.device == 'auto' and torch.cuda.is_available()
    device = ('cuda' if devices else 'cpu') if args.device == 'auto' else args.device
    moments = {name: Moments() for name in ('local', 'shared', 'accumulation')}
    batches, rows = [], []
    target_sq, baseline_sq = 0.0, 0.0
    for seed in seeds:
        model, path = load_checkpoint(run_path.parent, model_cfg, seed, group, count, device)
        rng = split_seed(seed, 'calibration')
        trials = make_trials(task, args.trials, rng)
        seed_target, seed_baseline = 0.0, 0.0
        for x, y in trial_batches(model, trials, args.batch_size):
            result = model.simulate(x, y, decision_idx=task.decision_idx,
                                    injection_idx=task.injection_idx, condition=condition,
                                    diagnostics=True)
            seed_target += recurrent_rms(result.g_rec) ** 2 * len(x)
            if is_c:
                d = result.diagnostics
                states = {
                    'local': d.receptor,
                    'shared': receptor_replay(model, d.spikes, mode='shared', mu=model_cfg.mu_c),
                    'accumulation': receptor_replay(model, d.spikes, mode='local', mu=0.0),
                }
                for name, r in states.items():
                    moments[name].add(r[:, :task.decision_idx + 1])
                win = slice(task.injection_idx, task.injection_idx + task.update_steps)
                batches.append(GateRmsBatch.from_result(model, result, {
                    name: r[:, win] for name, r in states.items() if name != 'local'}))
            else:
                neutral = model.replay_gate(result, replace(condition, gamma=0.0))
                seed_baseline += recurrent_rms(neutral) ** 2 * len(x)
                win = slice(task.injection_idx, task.injection_idx + task.update_steps)
                moments['local'].add(result.diagnostics.receptor[:, win])
        target_sq += seed_target
        baseline_sq += seed_baseline
        rows.append(dict(seed=seed, calibration_seed=rng, checkpoint=str(path.resolve()),
                         target_rms=math.sqrt(seed_target / args.trials),
                         neutral_rms=None if is_c else math.sqrt(seed_baseline / args.trials)))
    n = len(seeds) * args.trials
    return math.sqrt(target_sq / n), math.sqrt(baseline_sq / n), n, rows, moments, batches


def select_sources(paths, controls):
    manifests = {}
    for path in paths:
        path = (path if path.is_file() else path / 'manifest.json').resolve()
        raw = path.read_bytes()
        manifests[path] = (json.loads(raw), hashlib.sha256(raw).hexdigest())
    available = set().union(*(manifest['conditions'] for manifest, _ in manifests.values()))
    group_list = (['A1', 'B1'] if controls != 'c' else []) + (
        ['B3' if 'B3' in available else 'C-L'] if controls != 'b' else [])
    result = {}
    for group in group_list:
        matches = [(path, manifest, sha) for path, (manifest, sha) in manifests.items()
                   if group in manifest['conditions']]
        if len(matches) != 1:
            raise ValueError(f'need exactly one --run manifest containing {group}, found {len(matches)}')
        result[group] = matches[0]
    return result


def calibrate(args):
    if min(args.trials, args.batch_size, args.threads) <= 0 or args.count is not None and args.count < 0:
        raise ValueError('trial, batch and thread counts must be positive; checkpoint count cannot be negative')
    for name in ('beta_max', 'gamma_max', 'tolerance', 'minimum_signal'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if args.beta_max > 1 or args.gamma_max > math.log(5) or args.tolerance > 1:
        raise ValueError('bounds require beta_max <= 1, gamma_max <= log(5) and tolerance <= 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    torch.set_num_threads(args.threads)
    sources = select_sources(args.run, args.controls)
    first = next(iter(sources.values()))[1]
    task = TaskConfig(**first['task'])
    model_cfg = ModelConfig(**{**first['model'], 'grid_shape': tuple(first['model']['grid_shape'])})
    if model_cfg.n_inputs != 32 or model_cfg.dt_ms != task.dt_ms or model_cfg.update_steps != task.update_steps:
        raise ValueError('checkpoint model is incompatible with the seven-cue task')
    seeds = args.seeds or PROFILES['pilot']['seeds']
    if not args.allow_non_pilot and set(seeds).intersection(PROFILES['confirm']['seeds']):
        raise ValueError('do not fit controls on confirmation seeds')
    overrides, details = {}, {}
    for group, (path, manifest, digest) in sources.items():
        options = manifest['options']
        if not args.allow_non_pilot and options['profile'] != 'pilot':
            raise ValueError('calibration requires pilot checkpoints by default')
        if set(seeds).difference(options['seeds']):
            raise ValueError(f'{group}: every calibration seed must be available in the manifest')
        if (manifest['task'] != first['task'] or manifest['model'] != first['model']
                or any(options[key] != first['options'][key] for key in ('lr_rec', 'lr_out'))):
            raise ValueError('all source manifests must have the same task, model and learning rates')
        hashes = source_hash_status(manifest.get('experiment_sources', {}))
        if not args.allow_source_mismatch and any(hashes[name] == 'different' for name in ('model.py', 'task.py')):
            raise ValueError(f'{group}: model or task source hash differs from the checkpoint manifest')
        target, neutral, n, rows, moments, replay = observed_group(
            path, manifest, group, task, model_cfg, seeds, args)
        if not all(math.isfinite(value) for value in (target, neutral)):
            raise FloatingPointError(f'{group}: non-finite calibration RMS')
        metadata = dict(source_group=group, manifest=str(path), manifest_sha256=digest,
                        source_profile=options['profile'], source_hash_status=hashes, seeds=rows)
        if group in {'A1', 'B1'}:
            name = 'B2-constant' if group == 'A1' else 'B3-constant'
            gate, score = fit_constant(target, neutral, args.tolerance, args.minimum_signal)
            overrides[name] = dict(constant_gate=gate)
            details[name] = dict(**metadata, local_receptor_update_window=moments['local'].report(),
                                 gradient_rms=score)
            continue
        beta_ref = model_cfg.beta
        gamma_ref = model_cfg.gamma
        local = moments['local'].report()
        local_threshold = moments['local'].report(beta_ref)
        for name, field in (('C-S-matched', 'shared'), ('C-I-matched', 'accumulation')):
            secondary = moments[field].report()
            beta, beta_score = fit_beta(local_threshold['rms'], secondary['rms'], args.beta_max,
                                        beta_ref, args.tolerance, args.minimum_signal)
            def pooled(gamma):
                return math.sqrt(sum(batch.sumsq(field, gamma) for batch in replay) / n)

            gamma, gamma_score = fit_gamma(pooled, target, args.gamma_max, gamma_ref,
                                           args.tolerance, args.minimum_signal)
            overrides[name] = dict(beta=beta, gamma=gamma)
            details[name] = dict(**metadata, local_beta=beta_ref, local_gamma=gamma_ref,
                                 local_receptor=local, control_receptor=secondary,
                                 local_threshold_offset=local_threshold,
                                 control_threshold_offset=moments[field].report(beta),
                                 threshold_rms=beta_score, gradient_rms=gamma_score)
    return overrides, dict(split='calibration', trials_per_seed=args.trials,
                           protocol_pilot_only=not args.allow_non_pilot,
                           scope='frozen common trajectories only; not closed-loop validation',
                           threshold_rms_window='steps 0 through decision, inclusive',
                           gradient_rms_window='trial cumulative updates from injection, all active edges',
                           task=first['task'],
                           model=first['model'], tolerance=args.tolerance,
                           minimum_signal=args.minimum_signal, bounds=dict(beta=[0, args.beta_max],
                                                                          gamma=[0, args.gamma_max]),
                           comparators=details)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, action='append', required=True,
                   help='runner directory or manifest.json; repeat for disjoint checkpoint groups')
    p.add_argument('--out', type=Path, required=True, help='new runner condition-overrides JSON')
    p.add_argument('--report', type=Path, required=True, help='new calibration report JSON')
    p.add_argument('--controls', choices=('b', 'c', 'both'), default='both')
    p.add_argument('--seeds', type=parse_seeds, help='default: pilot seeds 7101,7102,7103')
    p.add_argument('--count', type=int, help='default: each source runner endpoint')
    p.add_argument('--trials', type=int, default=400, help='calibration trials per seed')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--beta-max', type=float, default=0.5)
    p.add_argument('--gamma-max', type=float, default=math.log(3))
    p.add_argument('--tolerance', type=float, default=0.1)
    p.add_argument('--minimum-signal', type=float, default=1e-10)
    p.add_argument('--allow-non-pilot', action='store_true', help='exploration only; never use to inform confirmation')
    p.add_argument('--allow-source-mismatch', action='store_true', help='explicitly allow stale model/task sources')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.out.resolve() == args.report.resolve() or args.out.exists() or args.report.exists():
        p.error('--out and --report must be distinct new files')
    try:
        overrides, report = calibrate(args)
        report['overrides'] = overrides
        serialized = [json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                      for value in (report, overrides)]
        for path, text in zip((args.report, args.out), serialized):
            with path.open('x', encoding='utf-8') as stream:
                stream.write(text + '\n')
    except (OSError, RuntimeError, ValueError, KeyError, FloatingPointError) as exc:
        p.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
