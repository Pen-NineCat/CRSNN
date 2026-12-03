"""Probe frozen runner checkpoints (B-F, C-forward, C same-trajectory learning)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nsan.analysis import paired_estimate
from nsan.model import Condition, ModelConfig, RSNN
from nsan.run import PROFILES, parse_groups, parse_seeds, split_seed
from nsan.task import TaskConfig, make_trials


FEATURES = ('spike_counts', 'concentration', 'receptor')
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
CONFIRM_SIZES = (1600, 400, 1600)
SIZES = {'smoke': (32, 16, 32), 'pilot': CONFIRM_SIZES, 'confirm': CONFIRM_SIZES}
FORWARD_NAMES = ('local', 'shared', 'accumulation')


def regression_metrics(target, prediction):
    error = prediction - target
    total = np.square(target - target.mean()).sum()
    return dict(r2=float(1 - np.square(error).sum() / total) if total > 0 else None,
                mae=float(np.abs(error).mean()),
                accuracy=float(np.mean((prediction > 0) == (target > 0))))


def ridge_probe(train_x, train_y, val_x, val_y, eval_x, eval_y, alphas=ALPHAS):
    """Standardize and fit on train only; choose alpha by validation MSE."""
    train_x, train_y, val_x, val_y, eval_x, eval_y = (
        np.asarray(a, dtype=np.float64) for a in (train_x, train_y, val_x, val_y, eval_x, eval_y)
    )
    alphas = np.array(sorted(set(alphas)), dtype=np.float64)
    if not len(alphas) or not np.isfinite(alphas).all() or alphas.min() <= 0:
        raise ValueError('ridge alpha grid must contain positive finite values')
    if not all(np.isfinite(a).all() for a in (train_x, train_y, val_x, val_y, eval_x, eval_y)):
        raise FloatingPointError('non-finite probe features or target')
    center, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    offset = train_y.mean()
    standardized = (train_x - center) / scale
    eig, basis = np.linalg.eigh(standardized.T @ standardized)
    projection = basis.T @ (standardized.T @ (train_y - offset))
    coeff = basis @ (projection[:, None] / (eig.clip(min=0)[:, None] + alphas))
    val_prediction = ((val_x - center) / scale) @ coeff + offset
    val_mse = np.square(val_prediction - val_y[:, None]).mean(axis=0)
    best = int(val_mse.argmin())
    prediction = ((eval_x - center) / scale) @ coeff[:, best] + offset
    return dict(alpha=float(alphas[best]), validation_mse=float(val_mse[best]),
                **regression_metrics(eval_y, prediction))


def load_checkpoint(root, config, seed, group, count, device='cpu'):
    """Recreate fixed structure and feedback from the seed, then restore learned weights."""
    path = Path(root) / f'seed-{seed}' / group / f'checkpoint-{count:05d}.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['count'] != count:
        raise ValueError(f'{path}: checkpoint count does not match requested count')
    dtype = state['w_rec'].dtype
    model = RSNN(config, seed=seed, device=device, dtype=dtype).eval()
    for name, mask in (('w_rec', model.m_rec), ('w_out', model.m_out)):
        weight = state[name].to(model.device)
        current = getattr(model, name)
        if weight.shape != current.shape or weight.dtype != current.dtype:
            raise ValueError(f'{path}: invalid {name} shape or dtype')
        if not torch.isfinite(weight).all() or torch.count_nonzero(weight[~mask]):
            raise ValueError(f'{path}: non-finite or out-of-mask {name}')
        current.copy_(weight)
    return model, path


def trial_batches(model, trials, batch_size, stop=None):
    for begin in range(0, len(trials.labels), batch_size):
        end = begin + batch_size
        yield (torch.as_tensor(trials.spikes[begin:end, :stop], device=model.device),
               torch.as_tensor(trials.labels[begin:end], device=model.device))


def forward_variants(source, mode):
    if mode == 'bf':
        conditions = {'off': replace(source, beta=0.0), 'on': replace(source, beta=None)}
    else:
        conditions = gate_variants(source, shuffled=False)
    return {name: replace(condition, teaching='off', gamma=0.0, constant_gate=None,
                          shuffle_gate=False) for name, condition in conditions.items()}


def gate_variants(source, shuffled=True):
    local = replace(source, beta=None, gamma=None, receptor='local', mu_c=None,
                    constant_gate=None, shuffle_gate=False)
    variants = {'local': local, 'shared': replace(local, receptor='shared'),
                'accumulation': replace(local, mu_c=0.0)}
    if shuffled:
        variants['shuffled'] = replace(local, shuffle_gate=True)
    return variants


def frozen_features(model, trials, task, condition, batch_size):
    """Record the pre-teaching decision state using unlabeled input, never update."""
    features = {name: [] for name in FEATURES}
    right = task.decision_idx + 1
    correct, cross_entropy = 0, 0.0
    total_spikes = window_spikes = 0.0
    mass_error = 0.0
    active = torch.zeros(model.config.n_neurons, dtype=torch.bool, device=model.device)
    # Sums and sums of squares over all pre-decision states and cells in the split.
    field_moments = torch.zeros(5, dtype=torch.float64, device=model.device)
    beta = model.config.beta if condition.beta is None else condition.beta
    for x, y in trial_batches(model, trials, batch_size, right):
        result = model.simulate(x, decision_idx=task.decision_idx, condition=condition,
                                diagnostics=True)
        d = result.diagnostics
        values = (d.decision_spike_counts, d.concentration[:, -1], d.receptor[:, -1])
        for name, value in zip(FEATURES, values):
            features[name].append(value.cpu().numpy().copy())
        window_spikes += d.decision_spike_counts.sum().item()
        total_spikes += d.spikes.sum().item()
        active |= d.spikes.bool().any(dim=(0, 1))
        r = d.receptor.to(torch.float64)
        mean_c = d.concentration.mean(dim=2, dtype=torch.float64)
        predicted = (model.config.lambda_c * mean_c[:, :-1]
                     + model.config.alpha * d.spikes[:, :-1].mean(dim=2, dtype=torch.float64))
        if predicted.numel():
            mass_error = max(mass_error, (mean_c[:, 1:] - predicted).abs().max().item())
        field_moments += torch.stack((r.sum(), r.square().sum(), r.var(dim=2, correction=0).sum(),
                                      mean_c.sum() * model.config.n_neurons, (beta * r).square().sum()))
        correct += (result.logits.argmax(dim=1) == y).sum().item()
        cross_entropy += F.cross_entropy(result.logits, y, reduction='sum').item()
    n = len(trials.labels)
    n_neurons = model.config.n_neurons
    sample_cells = n * n_neurons * right
    window = min(right, math.ceil(model.config.probe_ms / task.dt_ms))
    sum_r, squares_r, spatial_var_r, sum_c, squares_offset = field_moments.tolist()
    mean_r = sum_r / sample_cells
    stats = dict(accuracy=correct / n, cross_entropy=cross_entropy / n,
                 mean_firing_hz=1000 * total_spikes / (sample_cells * task.dt_ms),
                 window_firing_hz=1000 * window_spikes / (n * n_neurons * window * task.dt_ms),
                 active_neurons=active.sum().item(),
                 concentration_mean=sum_c / sample_cells,
                 concentration_mass_recurrence_max_abs=mass_error,
                 receptor_mean=mean_r,
                 receptor_spacetime_sd=math.sqrt(max(0, squares_r / sample_cells - mean_r ** 2)),
                 receptor_spatial_rms_sd=math.sqrt(spatial_var_r / (n * right)),
                 threshold_offset_mean=mean_r * beta,
                 threshold_offset_rms=math.sqrt(squares_offset / sample_cells))
    if not all(math.isfinite(value) for value in stats.values()):
        raise FloatingPointError('non-finite frozen readout or dynamical statistic')
    return {name: np.concatenate(chunks) for name, chunks in features.items()}, stats


def forward_probe(model, task, variants, data, batch_size, alphas):
    metrics = {}
    for name, control in variants.items():
        train, _ = frozen_features(model, data['train'], task, control, batch_size)
        validation, _ = frozen_features(model, data['validation'], task, control, batch_size)
        evaluation, readout_stats = frozen_features(model, data['evaluation'], task, control, batch_size)
        metrics[name] = dict(condition=asdict(control), frozen_readout=readout_stats, probes={
            feature: ridge_probe(train[feature], data['train'].delta,
                                 validation[feature], data['validation'].delta,
                                 evaluation[feature], data['evaluation'].delta, alphas)
            for feature in FEATURES
        })
    return metrics


def matched_update(reference, candidate, minimum_norm):
    """Match over active edges; undefined directions are represented by a mask."""
    reference = reference.to(torch.float64)
    candidate = candidate.to(torch.float64)
    nr = torch.linalg.vector_norm(reference, dim=-1)
    nc = torch.linalg.vector_norm(candidate, dim=-1)
    valid = (nr > minimum_norm) & (nc > minimum_norm)
    safe_nc = torch.where(valid, nc, 1)
    matched = candidate * torch.where(valid, nr / safe_nc, 0)[..., None]
    return matched, valid


def direction_summary(reference, candidate, minimum_norm):
    matched, valid = matched_update(reference, candidate, minimum_norm)
    nr = torch.linalg.vector_norm(reference.to(torch.float64), dim=1)
    nc = torch.linalg.vector_norm(candidate.to(torch.float64), dim=1)
    if valid.any():
        a = reference[valid].to(torch.float64)
        b = matched[valid]
        cosine = F.cosine_similarity(a, b, dim=1, eps=0).clamp(-1, 1)
        errors = (torch.linalg.vector_norm(b, dim=1) - nr[valid]).abs()
        mean_cos, max_error = cosine.mean().item(), errors.max().item()
    else:
        mean_cos = max_error = None
    return dict(n=len(valid), n_direction_valid=valid.sum().item(),
                near_zero_fraction=(~valid).to(torch.float64).mean().item(),
                rms_norm=nc.square().mean().sqrt().item(),
                mean_cosine=mean_cos, max_matched_norm_error=max_error)


@torch.no_grad()
def virtual_step(model, task, condition, gradients, g_out, evaluation, *, batch_size,
                 lr_rec, lr_out, minimum_norm):
    """Restore the same snapshot for each matched batch-mean recurrent update."""
    def cross_entropy():
        loss = 0.0
        for x, y in trial_batches(model, evaluation, batch_size, task.decision_idx + 1):
            logits = model.simulate(x, decision_idx=task.decision_idx,
                                    condition=condition).logits
            loss += F.cross_entropy(logits, y, reduction='sum').item()
        return loss / len(evaluation.labels)

    common = torch.stack([torch.linalg.vector_norm(g.to(torch.float64), dim=1) > minimum_norm
                          for g in gradients.values()]).all(dim=0)
    n = common.sum().item()
    if not n:
        return dict(status='no-common-nonzero-trajectories', n=0)
    means = {name: g[common].to(torch.float64).mean(dim=0) for name, g in gradients.items()}
    if any(g.norm().item() <= minimum_norm for g in means.values()):
        return dict(status='near-zero-batch-gradient', n=n)
    baseline = cross_entropy()
    rec, out = model.w_rec.clone(), model.w_out.clone()
    readout_step = (-lr_out * g_out[common].to(torch.float64).mean(dim=0)).to(model.dtype)
    variants = {}
    try:
        for name, g in means.items():
            matched, _ = matched_update(means['local'], g, minimum_norm)
            step = (-lr_rec * matched).to(model.dtype)
            model.w_rec.copy_(rec)
            model.w_rec.index_put_((model.rec_dst, model.rec_src), step, accumulate=True)
            model.w_out.copy_(out).add_(readout_step)
            loss = cross_entropy()
            actual = model.w_rec.to(torch.float64) - rec.to(torch.float64)
            variants[name] = dict(cross_entropy=loss, loss_change=loss - baseline,
                                  requested_rec_step_norm=step.to(torch.float64).norm().item(),
                                  actual_rec_step_norm=actual.norm().item())
    finally:
        model.w_rec.copy_(rec)
        model.w_out.copy_(out)
    actual_local = variants['local']['actual_rec_step_norm']
    relative_mismatch = (max(abs(value['actual_rec_step_norm'] / actual_local - 1)
                             for value in variants.values()) if actual_local > 0 else None)
    return dict(status='ok', n=n, baseline_cross_entropy=baseline,
                requested_out_step_norm=readout_step.norm().item(),
                max_relative_actual_rec_norm_mismatch=relative_mismatch, variants=variants)


def gate_probe(model, task, source, trials, *, batch_size, minimum_norm,
               forward_name='local', bptt_trials=0, update=None, lr_rec=0.0, lr_out=0.0):
    variants = gate_variants(source)
    condition = variants[forward_name]
    gradients = {name: [] for name in variants}
    out, bptt = [], []
    gate_sum, gate_count, gate_square_sum = 0.0, 0, 0.0
    for x, y in trial_batches(model, trials, batch_size):
        result = model.simulate(x, y, decision_idx=task.decision_idx,
                                injection_idx=task.injection_idx, condition=condition,
                                diagnostics=True)
        gate = result.diagnostics.gate.to(torch.float64)
        gate_sum += gate.sum().item()
        gate_count += gate.numel()
        gate_square_sum += gate.square().sum().item()
        out.append(result.g_out)
        for name, control in variants.items():
            replay = model.replay_gate(result, control)
            if not torch.isfinite(replay).all():
                raise FloatingPointError(f'non-finite recurrent gradient in {name}')
            gradients[name].append(replay)
        for i in range(min(len(x), max(0, bptt_trials - len(bptt)))):
            with torch.enable_grad():
                w = model.w_rec.detach().requires_grad_(True)
                logits = model.bptt_logits(x[i:i + 1], decision_idx=task.decision_idx,
                                           condition=condition, w_rec=w)
                grad, = torch.autograd.grad(F.cross_entropy(logits, y[i:i + 1]), w)
                bptt.append(grad[model.rec_dst, model.rec_src].detach())
    gradients = {name: torch.cat(chunks) for name, chunks in gradients.items()}
    comparisons = {name: dict(condition=asdict(control), vs_local=direction_summary(
        gradients['local'], gradients[name], minimum_norm)) for name, control in variants.items()}
    bptt_common = 0
    if bptt:
        reference = torch.stack(bptt)
        if not torch.isfinite(reference).all():
            raise FloatingPointError('non-finite surrogate-BPTT reference')
        candidates = {name: g[:len(bptt)] for name, g in gradients.items()}
        common = torch.stack([torch.linalg.vector_norm(g.to(torch.float64), dim=1) > minimum_norm
                              for g in (reference, *candidates.values())]).all(dim=0)
        bptt_common = common.sum().item()
        for name, gradient in candidates.items():
            comparisons[name]['vs_bptt'] = direction_summary(reference, gradient, minimum_norm)
            comparisons[name]['mean_cosine_vs_bptt_common'] = (
                F.cosine_similarity(reference[common].to(torch.float64), gradient[common].to(torch.float64),
                                    dim=1, eps=0).clamp(-1, 1).mean().item() if bptt_common else None)
    report = dict(forward_condition=asdict(condition), comparisons=comparisons,
                  bptt_trials=len(bptt), bptt_common_nonzero=bptt_common,
                  forward_gate_mean=gate_sum / gate_count,
                  forward_gate_sd=math.sqrt(max(0, gate_square_sum / gate_count - (gate_sum / gate_count) ** 2)))
    if update is not None:
        report['virtual_step'] = virtual_step(model, task, condition, gradients, torch.cat(out), update,
                                              batch_size=batch_size, lr_rec=lr_rec, lr_out=lr_out,
                                              minimum_norm=minimum_norm)
    return report


def summary(rows, seeds, mode, groups, confirmatory):
    contrasts = [('on-off', 'on', 'off')] if mode == 'bf' else [
        ('local-shared', 'local', 'shared'), ('local-accumulation', 'local', 'accumulation')]
    comparisons = {}
    for group in groups:
        group_rows = [row for row in rows if row['group'] == group and row['status'] == 'ok']
        for name, left, right in contrasts:
            pairs = {}
            for row in group_rows:
                a = row['variants'][left]['probes']['spike_counts']['r2']
                b = row['variants'][right]['probes']['spike_counts']['r2']
                if a is not None and b is not None:
                    pairs[row['seed']] = a - b
            is_primary = mode == 'bf' and group == 'A1'
            inference = paired_estimate(list(pairs.values()), minimum=0.03,
                                        confidence=1 - 0.05 / 3 if is_primary else 0.95)
            confirmed = is_primary and confirmatory and len(pairs) >= 20 and len(pairs) == len(seeds)
            if not confirmed:
                for claim in ('supports_positive_practical', 'supports_at_least_minimum', 'rules_out_minimum'):
                    inference[claim] = None
            comparisons[f'{group}:{name}'] = dict(
                primary=is_primary, confirmatory=confirmed,
                feature='spike_counts', metric='r2', paired_differences=pairs,
                missing_seeds=sorted(set(seeds).difference(pairs)), **inference)
    return comparisons


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True, help='runner results directory or its manifest.json')
    p.add_argument('--out', type=Path, help='new JSON output file (default: stdout)')
    p.add_argument('--mode', choices=('bf', 'c-forward', 'c-gate'), default='bf')
    p.add_argument('--profile', choices=tuple(PROFILES), help='default: source run profile')
    p.add_argument('--groups', type=parse_groups, help='comma-separated checkpoint groups')
    p.add_argument('--seeds', type=parse_seeds, help='comma-separated subset of runner seeds')
    p.add_argument('--count', type=int, help='checkpoint count; default: runner training endpoint')
    p.add_argument('--readout-delay-ms', type=float)
    p.add_argument('--teaching-delay-ms', type=float)
    p.add_argument('--train-trials', type=int)
    p.add_argument('--validation-trials', type=int)
    p.add_argument('--eval-trials', type=int, help='held-out probe or virtual-step evaluation size')
    p.add_argument('--gate-trials', type=int, default=32, help='supervised same-trajectory C gate samples')
    p.add_argument('--bptt-trials', type=int, default=0, help='optional surrogate-BPTT reference sample count')
    p.add_argument('--virtual-step', action='store_true', help='evaluate one equal-norm virtual step on probe_update')
    p.add_argument('--gate-forward', choices=FORWARD_NAMES, default='local')
    p.add_argument('--minimum-norm', type=float, default=1e-10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--threads', type=int, default=2)
    return p


def data_seed(seed, split):
    if split == 'probe_pilot_holdout':  # independent of both alpha selection and confirmatory test
        return int(np.random.SeedSequence([seed, 90, 231029]).generate_state(1)[0])
    return split_seed(seed, split)


def source_hash_status(recorded):
    recorded = {name.replace('\\', '/'): value for name, value in recorded.items()}
    statuses = {}
    for name in ('model.py', 'task.py', 'run.py'):
        expected = recorded.get(f'nsan/{name}')
        actual = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        statuses[name] = 'absent' if expected is None else 'match' if expected == actual else 'different'
    return statuses


def choose_groups(mode, groups, conditions):
    if groups:
        return groups
    if mode == 'bf':
        return tuple(g for g in ('A1', 'B1') if g in conditions)
    local = 'C-L' if 'C-L' in conditions else 'B3'
    wanted = (local, 'C-S') if mode == 'c-forward' else (local,)
    return tuple(g for g in wanted if g in conditions)


def run(args):
    manifest_path = args.run if args.run.is_file() else args.run / 'manifest.json'
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    options = manifest['options']
    source_profile = options['profile']
    profile = args.profile or source_profile
    if profile == 'confirm' and source_profile != 'confirm':
        raise ValueError('confirmation requires a confirm runner manifest')
    count = options['train_trials'] if args.count is None else args.count
    seeds = args.seeds or tuple(options['seeds'])
    if count < 0 or not seeds or set(seeds).difference(options['seeds']):
        raise ValueError('checkpoint count must be nonnegative and seeds must be in the manifest')
    if profile == 'confirm' and set(seeds) & set(PROFILES['pilot']['seeds'] + PROFILES['smoke']['seeds']):
        raise ValueError('confirmation cannot reuse pilot or smoke seeds')
    groups = choose_groups(args.mode, args.groups, manifest['conditions'])
    if not groups or set(groups).difference(manifest['conditions']):
        raise ValueError('choose checkpoint groups present in the manifest with --groups')
    sizes = tuple(default if value is None else value for default, value in zip(
        SIZES[profile], (args.train_trials, args.validation_trials, args.eval_trials)))
    if min(*sizes, args.gate_trials, args.batch_size, args.threads) < 1:
        raise ValueError('sample counts, batch size and thread count must be positive')
    if args.bptt_trials < 0 or args.bptt_trials > args.gate_trials:
        raise ValueError('BPTT trial count must be between zero and the gate sample count')
    if args.mode != 'c-gate' and (args.bptt_trials or args.virtual_step):
        raise ValueError('BPTT and virtual-step diagnostics require --mode c-gate')
    if not math.isfinite(args.minimum_norm) or args.minimum_norm <= 0:
        raise ValueError('minimum norm must be finite and positive')
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    task = TaskConfig(**{**manifest['task'], **{
        key: value for key, value in (('readout_delay_ms', args.readout_delay_ms),
                                      ('teaching_delay_ms', args.teaching_delay_ms)) if value is not None}})
    config = ModelConfig(**{**manifest['model'], 'grid_shape': tuple(manifest['model']['grid_shape'])})
    if config.n_inputs != 32 or config.dt_ms != task.dt_ms or config.update_steps != task.update_steps:
        raise ValueError('checkpoint model is incompatible with the seven-cue task timing')
    hashes = source_hash_status(manifest.get('experiment_sources', {}))
    confirmation_checks = dict(
        confirm_profile=profile == 'confirm' and source_profile == 'confirm',
        primary_bf=args.mode == 'bf' and 'A1' in groups,
        full_seed_set=len(seeds) >= 20 and set(seeds) == set(options['seeds']),
        standard_probe_sizes=sizes == CONFIRM_SIZES,
        fixed_endpoint=count == options['train_trials'],
        main_timing=(task.readout_delay_ms, task.teaching_delay_ms) == (200, 0) and config.probe_ms == 50
        and (manifest['task']['readout_delay_ms'], manifest['task']['teaching_delay_ms']) == (200, 0),
        same_sources=all(value == 'match' for value in hashes.values()),
    )
    confirmatory = all(confirmation_checks.values())
    if args.mode == 'c-gate':
        splits = {'train': ('probe_train', args.gate_trials)}
        if args.virtual_step:
            splits['update'] = ('probe_update', sizes[2])
    else:
        splits = dict(train=('probe_train', sizes[0]), validation=('probe_validation', sizes[1]),
                      evaluation=('probe_test' if confirmatory else 'probe_pilot_holdout', sizes[2]))
    seed_records, rows = {}, []
    for seed in seeds:
        seed_records[seed] = {split: data_seed(seed, split) for split, _ in splits.values()}
        data = {name: make_trials(task, size, seed_records[seed][split])
                for name, (split, size) in splits.items()}
        for group in groups:
            row = dict(seed=seed, group=group, status='ok')
            try:
                model, path = load_checkpoint(manifest_path.parent, config, seed, group, count, device)
                row['checkpoint'] = str(path.resolve())
                source = Condition(**manifest['conditions'][group])
                if args.mode == 'c-gate':
                    row['gate'] = gate_probe(model, task, source, data['train'], batch_size=args.batch_size,
                                             minimum_norm=args.minimum_norm, forward_name=args.gate_forward,
                                             bptt_trials=args.bptt_trials, update=data.get('update'),
                                             lr_rec=options['lr_rec'], lr_out=options['lr_out'])
                else:
                    variants = forward_variants(source, args.mode)
                    row['variants'] = forward_probe(model, task, variants, data, args.batch_size, ALPHAS)
            except (FileNotFoundError, FloatingPointError, ValueError, KeyError, RuntimeError) as exc:
                row.update(status='failed', error=str(exc))
            rows.append(row)
    window_start = max(0, task.decision_idx + 1 - math.ceil(config.probe_ms / task.dt_ms))
    return dict(mode=args.mode, profile=profile, source_profile=source_profile,
                confirmatory=confirmatory, confirmation_checks=confirmation_checks,
                manifest=str(manifest_path.resolve()), manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
                source_hash_status=hashes,
                checkpoint_count=count, device=device, task=asdict(task), decision_idx=task.decision_idx,
                injection_idx=task.injection_idx, probe_window=dict(start_idx=window_start,
                    end_idx=task.decision_idx, overlaps_cues=any(
                        t // task.cue_slot_steps < 7 and t % task.cue_slot_steps < task.cue_active_steps
                        for t in range(window_start, task.decision_idx + 1))),
                splits={name: dict(partition=split, n=size) for name, (split, size) in splits.items()},
                split_seeds=seed_records, alpha_grid=ALPHAS if args.mode != 'c-gate' else None,
                gate_settings=dict(minimum_norm=args.minimum_norm, bptt_trials=args.bptt_trials,
                                   virtual_step=args.virtual_step, lr_rec=options['lr_rec'],
                                   lr_out=options['lr_out']) if args.mode == 'c-gate' else None,
                rows=rows, comparisons=summary(rows, seeds, args.mode, groups, confirmatory)
                if args.mode != 'c-gate' else {})


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.out is not None and args.out.exists():
        p.error('--out must be a new file')
    try:
        report = run(args)
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.out is None:
            print(text)
        else:
            with args.out.open('x', encoding='utf-8') as stream:
                stream.write(text + '\n')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    return int(any(row['status'] != 'ok' for row in report['rows']))


if __name__ == '__main__':
    raise SystemExit(main())
