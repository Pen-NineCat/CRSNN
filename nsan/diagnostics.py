"""Stage-0 stability/impulse and Stage-A controlled teaching diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nsan.model import Condition, ModelConfig, RSNN, moore_matrix
from nsan.run import atomic_json, split_seed, tensor_trials
from nsan.task import TaskConfig, make_trials


def configure_device(arg, threads):
    torch.set_num_threads(threads)
    if arg == 'auto':
        arg = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(arg)


def stable_frozen(model, task, x, condition):
    result = model.simulate(x, decision_idx=task.decision_idx, condition=condition, diagnostics=True)
    d = result.diagnostics
    end = task.decision_idx + 1
    z = d.spikes[:, :end]
    rate = z.mean(dim=(1, 2)) * (1000 / task.dt_ms)
    avg = rate.mean().item()
    silence = (~z.bool().any(dim=1).any(dim=0)).double().mean().item()
    checks = dict(finite=all(bool(t.isfinite().all()) for t in (result.logits, d.voltage, d.receptor,
                                                               d.concentration, d.threshold)),
                  c_nonnegative=bool((d.concentration >= 0).all()),
                  r_in_bounds=bool(((d.receptor >= 0) & (d.receptor <= 1)).all()),
                  active=bool(z.any()), avoids_high_rate=avg <= 50,
                  mask_clean=not bool(model.w_rec[~model.m_rec].count_nonzero()) and
                  not bool(model.w_out[~model.m_out].count_nonzero()))
    return dict(mean_hz=avg, p90_trial_hz=torch.quantile(rate, .90).item(),
                inactive_unit_fraction=silence, silence_warning=silence > .5,
                concentration_max=d.concentration.max().item(), receptor_max=d.receptor.max().item(),
                threshold_max=d.threshold.max().item(), checks=checks)


def impulse_plot(path, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(10, 4), layout='constrained')
    for row, (where, arrays) in enumerate(history.items()):
        for column, array in enumerate(arrays):
            ax = axes[row, column]
            artist = ax.imshow(array, vmin=0, vmax=1, cmap='magma')
            ax.set_title(f'{where}: +{column} step')
            ax.set_axis_off()
    fig.colorbar(artist, ax=axes, label='Teaching-field amount', shrink=.85)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def preflight(path, device, trials, seeds, input_gain=1.0):
    task, model_config = TaskConfig(), ModelConfig(input_gain=input_gain)
    dynamics = []
    for seed in seeds:
        model = RSNN(model_config, seed, device)
        x, _, _ = tensor_trials(task, trials, split_seed(seed, 'calibration'), device)
        blank = torch.zeros_like(x[:1])
        at_rest = model.simulate(blank, decision_idx=task.decision_idx,
                                 condition=Condition.for_group('B3'), diagnostics=True).diagnostics
        zero_input_rest = not bool(at_rest.spikes.count_nonzero() or at_rest.concentration.count_nonzero())
        for name in ('A1', 'B3'):
            stats = stable_frozen(model, task, x, Condition.for_group(name))
            stats['checks']['zero_input_rest'] = zero_input_rest
            dynamics.append(dict(seed=seed, arm=name, **stats))
    matrix = moore_matrix((5, 5), dtype=torch.float64)
    history = {}
    checks = dict(unit_rows=torch.allclose(matrix.sum(1), torch.ones(25, dtype=torch.float64)),
                  unit_cols=torch.allclose(matrix.sum(0), torch.ones(25, dtype=torch.float64)),
                  symmetric=torch.equal(matrix, matrix.T))
    for name, idx in (('center', 12), ('corner', 0)):
        src = torch.zeros(25, dtype=torch.float64)
        src[idx] = 1
        values = [src]
        for _ in range(4):
            values.append(model_config.lambda_m * (matrix @ values[-1]))
        history[name] = [item.view(5, 5).tolist() for item in values]
        checks[f'{name}_decay'] = all(abs(float(v.sum()) - model_config.lambda_m ** i) < 1e-12
                                       for i, v in enumerate(values))
    corner = np.asarray(history['corner'][1])
    checks['corner_retention'] = bool(abs(corner[0, 0] - model_config.lambda_m * (6 / 9)) < 1e-12)
    checks['no_wrap'] = not corner[2:, :].any() and not corner[:, 2:].any()
    passed = all(checks.values()) and all(all(r['checks'].values()) for r in dynamics)
    atomic_json(path / 'preflight.json', dict(passed=passed, impulse_checks=checks, impulse=history,
                dynamics=dynamics, config=asdict(model_config), task=asdict(task),
                diagnostic_trials=trials, device=str(device)))
    impulse_plot(path / 'impulse.png', history)
    return passed


def load_recorded_model(run, model_config, seed, group, checkpoint, device):
    model = RSNN(model_config, seed=seed, device=device)
    candidates = sorted((run / f'seed-{seed}' / group).glob('checkpoint-*.pt'))
    if not candidates:
        raise FileNotFoundError(f'no checkpoints for seed {seed} / {group}')
    if checkpoint == 'init':
        selected = candidates[0]
    elif checkpoint == 'mid':
        selected = candidates[len(candidates) // 2]
    elif checkpoint == 'final':
        selected = candidates[-1]
    else:
        raise ValueError(f'unknown checkpoint {checkpoint!r}')
    saved = torch.load(selected, map_location=device, weights_only=True)
    model.w_rec.copy_(saved['w_rec'])
    model.w_out.copy_(saved['w_out'])
    return model, int(saved['count'])


def direction_snapshot(model, x, y, task, cond, explicit):
    w = model.w_rec.detach().clone().requires_grad_()
    logits = model.bptt_logits(x, decision_idx=task.decision_idx, condition=cond, w_rec=w)
    true_logits = model.simulate(x, decision_idx=task.decision_idx, condition=cond).logits
    torch.testing.assert_close(logits, true_logits, rtol=3e-5, atol=3e-6)
    g_true, = torch.autograd.grad(F.cross_entropy(logits, y), w)
    bptt = g_true[model.rec_dst, model.rec_src]
    explicit = explicit.mean(dim=0)
    na, nb = explicit.norm().item(), bptt.norm().item()
    return dict(cos=float(torch.dot(explicit, bptt)) / (na * nb) if min(na, nb) > 1e-12 else None,
                rule_norm=na, bptt_norm=nb, norm_ratio=na / nb if nb > 1e-12 else None)


def teaching_snapshot(model, task, x, y, margins, result, minimum=1e-10):
    d = result.diagnostics
    any_active = d.teaching.abs() > minimum
    support = d.feedback_support
    missing = ~support
    edge_missing = missing.index_select(0, model.rec_dst)
    h, w = model.config.grid_shape
    positions = torch.arange(h * w, device=x.device)
    coordinates = torch.stack((positions // w, positions % w), dim=1)
    distance = (coordinates[:, None] - coordinates[None, :]).abs().amax(-1)
    dist = torch.where(any_active[:, :1], distance[None], max(h, w)).amin(dim=2)
    first = torch.where(any_active.any(dim=1), any_active.to(torch.int64).argmax(dim=1), -1)
    pulse = d.teaching.index_select(2, model.rec_dst)
    trace = d.decision_trace[:, None, :] * d.trace_decay[None, :, None]
    gated = trace * pulse * d.gate.index_select(2, model.rec_dst)
    numerical = gated.abs() > minimum
    sum_abs = gated.abs().sum(dim=1)
    by_distance = []
    for distance_value in torch.unique(dist).tolist():
        nodes = dist == distance_value
        edges = nodes.index_select(1, model.rec_dst)
        crossed = nodes & (first >= 0)
        times = first[crossed]
        by_distance.append(dict(grid_steps=distance_value, node_trials=nodes.sum().item(),
                                hits=times.numel(), first_mean_step=times.double().mean().item() if times.numel() else None,
                                teaching_l1=d.teaching.abs().transpose(1, 2)[nodes].sum().item(),
                                cached_trace_l2=d.decision_trace[edges].norm().item(),
                                update_l2=result.g_rec[edges].norm().item()))
    by_margin = []
    for margin in (1, 3, 5, 7):
        take = margins.abs() == margin
        if take.any():
            by_margin.append(dict(margin=margin, trials=take.sum().item(),
                                  update_l2=result.g_rec[take].norm().item(),
                                  teaching_l2=d.teaching[take].norm().item(),
                                  trace_l2=d.decision_trace[take].norm().item()))
    values = d.teaching[:, :, missing].abs().flatten()
    return dict(connection_fraction=model.b.ne(0).float().mean().item(),
                structural_direct_fraction=support.float().mean().item(),
                actual_injection_fraction=any_active[:, 0].float().mean().item(),
                missing_position_trial_hits=(first[:, missing] >= 0).sum().item(),
                missing_edge_trial_hits=numerical[:, :, edge_missing].any(dim=1).sum().item(),
                missing_edge_nonzero_updates=(result.g_rec[:, edge_missing].abs() > minimum).sum().item(),
                missing_teaching_quantiles=(torch.quantile(values, torch.tensor([.5, .9, .99],
                                               device=x.device, dtype=values.dtype)).tolist() if values.numel() else []),
                missing_position_step_coverage=any_active[:, :, missing].float().mean(dim=(0, 2)).tolist(),
                teaching_l1_by_step=d.teaching.abs().sum(dim=(0, 2)).tolist(),
                eligibility_l2_by_step=(d.decision_trace.norm() * d.trace_decay).tolist(),
                actual_product_l2_by_step=gated.square().sum(dim=(0, 2)).sqrt().tolist(),
                actual_batch_gradient_l2=result.g_rec.mean(dim=0).norm().item(),
                raw_recurrent_ss=result.g_rec.square().sum().item(),
                magnitude_before_cancellation=sum_abs.sum().item(),
                accumulated_l1=result.g_rec.abs().sum().item(), by_distance=by_distance, by_margin=by_margin)


def teaching_plot(path, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    groups = defaultdict(list)
    for record in records:
        if record['checkpoint'] == 'final':
            groups[record['arm']].append(record)
    for arm, points in groups.items():
        a.plot(np.mean([p['missing_position_step_coverage'] for p in points], axis=0), label=arm)
        b.plot(np.mean([p['actual_product_l2_by_step'] for p in points], axis=0), label=arm)
    for ax in (a, b):
        ax.set_xlabel('Steps after teaching injection')
        ax.legend()
    a.set_ylabel('Coverage in positions without direct feedback')
    b.set_ylabel('L2 of per-step teaching × eligibility')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def stage_a(run, path, device, trials, with_direction):
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    model_config = ModelConfig(**{**manifest['model'], 'grid_shape': tuple(manifest['model']['grid_shape'])})
    task = TaskConfig(**manifest['task'])
    seeds = manifest['options']['seeds']
    groups = ('A0', 'A1', 'A-ret')
    rows, identities, accumulators = [], [], defaultdict(float)
    for seed in seeds:
        data_seed = split_seed(seed, 'calibration')
        x, y, margin = tensor_trials(task, trials, data_seed, device)
        for checkpoint in ('init', 'mid', 'final'):
            # Shared weights and input trajectories isolate the teaching operator.
            model, count = load_recorded_model(run, model_config, seed, 'A1', checkpoint, device)
            for name in groups:
                condition = Condition.for_group(name)
                result = model.simulate(x, y, decision_idx=task.decision_idx,
                                        injection_idx=task.injection_idx, condition=condition,
                                        diagnostics=True)
                report = teaching_snapshot(model, task, x, y, margin, result)
                if with_direction:
                    report['bptt'] = direction_snapshot(model, x[:8], y[:8], task, condition, result.g_rec[:8])
                rows.append(dict(seed=seed, arm=name, checkpoint=checkpoint, training_trials=count, **report))
                accumulators[name] += report['raw_recurrent_ss']
                if name == 'A1' and checkpoint == 'final':
                    shifted = replace(task, teaching_delay_ms=task.teaching_delay_ms + 50)
                    xx, yy, _ = tensor_trials(shifted, trials, data_seed, device)
                    shifted_result = model.simulate(xx, yy, decision_idx=shifted.decision_idx,
                            injection_idx=shifted.injection_idx, condition=condition, diagnostics=True)
                    identities.append(dict(seed=seed,
                        logits_identical=torch.equal(result.logits, shifted_result.logits),
                        trace_identical=torch.equal(result.diagnostics.decision_trace,
                                                   shifted_result.diagnostics.decision_trace),
                        shifted_max_abs_error=(shifted_result.g_rec -
                             result.g_rec * model.config.lambda_e ** round(50 / task.dt_ms)).abs().max().item()))
    scale = (math.sqrt(accumulators['A1'] / accumulators['A0']) if accumulators['A0'] > 1e-24 else None)
    checks = dict(no_updates_from_missing_in_direct=all(not r['missing_edge_nonzero_updates']
                   for r in rows if r['arm'] != 'A1'),
                  updates_from_missing_in_diffusion=all(r['missing_edge_nonzero_updates'] > 0
                   for r in rows if r['arm'] == 'A1'),
                  delay_identities=all(row['logits_identical'] and row['trace_identical'] and
                      row['shifted_max_abs_error'] <= 3e-6 for row in identities))
    atomic_json(path / 'teaching.json', dict(trials=trials, split='calibration', epsilon_threshold=1e-10,
                comparisons_use_a1_weights=True, propagation_checks=checks,
                matched_direct_scale=scale, delay_identities=identities, records=rows, run=str(run)))
    teaching_plot(path / 'teaching.png', rows)
    return all(checks.values())


def frozen_timing(run, path, device, n):
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    config = ModelConfig(**{**manifest['model'], 'grid_shape': tuple(manifest['model']['grid_shape'])})
    base = TaskConfig(**manifest['task'])
    conditions = [(float(d), 0.) for d in (0, 200, 400)] + [(200., float(d)) for d in (50, 100, 200)]
    rows, inputs = [], []
    for seed in manifest['options']['seeds']:
        model, count = load_recorded_model(run, config, seed, 'A1', 'final', device)
        calibration_seed = split_seed(seed, 'calibration')
        trials = make_trials(base, n, calibration_seed)
        x = torch.as_tensor(trials.spikes, device=device)
        y = torch.as_tensor(trials.labels, device=device)
        ref = model.simulate(x, y, decision_idx=base.decision_idx,
                             injection_idx=base.injection_idx, diagnostics=True)
        decoded = []
        for cue in range(7):
            begin = cue * base.cue_slot_steps
            cue_x = trials.spikes[:, begin:begin + base.cue_active_steps]
            votes = cue_x[:, :, :16].sum(axis=(1, 2)) - cue_x[:, :, 16:].sum(axis=(1, 2))
            decoded.append(votes > 0)
        inputs.append(dict(seed=seed,
            input_majority_accuracy=float(((np.stack(decoded).sum(0) >= 4) == trials.labels).mean()),
            final_true_cue_accuracy=float(((trials.cues[:, -1] > 0) == trials.labels).mean()),
            template_vote_correct=float((np.stack(decoded).T == (trials.cues > 0)).mean())))
        for dr, dm in conditions:
            task = replace(base, readout_delay_ms=dr, teaching_delay_ms=dm)
            xx, yy, _ = tensor_trials(task, n, calibration_seed, device)
            result = model.simulate(xx, yy, decision_idx=task.decision_idx,
                                    injection_idx=task.injection_idx, diagnostics=True)
            residue = None
            if dr == base.readout_delay_ms:
                delta_steps = task.injection_idx - base.injection_idx
                residue = (result.g_rec - ref.g_rec * config.lambda_e ** delta_steps).abs().max().item()
            rows.append(dict(seed=seed, trained_trials=count, readout_delay_ms=dr, teaching_delay_ms=dm,
                validation_like_accuracy=(result.logits.argmax(1) == yy).float().mean().item(),
                cross_entropy=F.cross_entropy(result.logits, yy).item(),
                fixed_decision_exact=torch.equal(result.logits, ref.logits),
                impulse_delay_formula_max_error=residue,
                error_onset_trace_l2=(result.diagnostics.decision_trace.norm() *
                                      result.diagnostics.trace_decay[0]).item(),
                accumulated_gradient_l2=result.g_rec.norm().item()))
    atomic_json(path / 'timing.json', dict(profile='exploratory_frozen', split='calibration',
                trials=n, source=str(run), conditions=rows, input_identifiability=inputs))
    return all(r['fixed_decision_exact'] and r['impulse_delay_formula_max_error'] <= 3e-6
               for r in rows if r['impulse_delay_formula_max_error'] is not None)


def b_gate_verification(a_run, b_run, path, device, trials):
    manifests = [json.loads((run / 'manifest.json').read_text(encoding='utf-8')) for run in (a_run, b_run)]
    a, b = manifests
    if a['model'] != b['model'] or a['task'] != b['task']:
        raise ValueError('stage-A and stage-B pilot configurations differ')
    base = TaskConfig(**a['task'])
    config = ModelConfig(**{**a['model'], 'grid_shape': tuple(a['model']['grid_shape'])})
    late = replace(base, teaching_delay_ms=base.teaching_delay_ms + 100)
    rows = []
    for seed in sorted(set(a['options']['seeds']) & set(b['options']['seeds'])):
        rseed = split_seed(seed, 'calibration')
        x, y, _ = tensor_trials(base, trials, rseed, device)
        xx, yy, _ = tensor_trials(late, trials, rseed, device)
        for run, plain, gated in ((a_run, 'A1', 'B2'), (b_run, 'B1', 'B3')):
            model, _ = load_recorded_model(run, config, seed, plain, 'final', device)
            options = dict(decision_idx=base.decision_idx, diagnostics=True)
            cond = Condition.for_group(gated)
            ref = model.simulate(x, y, injection_idx=base.injection_idx,
                                 condition=Condition.for_group(plain), **options)
            active = model.simulate(x, y, injection_idx=base.injection_idx, condition=cond, **options)
            perm = model.simulate(x, y, injection_idx=base.injection_idx,
                                  condition=replace(cond, shuffle_gate=True), **options)
            no_feedback = model.simulate(x, y, injection_idx=base.injection_idx,
                                         condition=replace(cond, feedback='off'), **options)
            delayed = model.simulate(xx, yy, condition=cond, injection_idx=late.injection_idx, **options)
            d = active.diagnostics
            gp = d.gate
            checks = dict(decisions_equal=torch.equal(ref.logits, active.logits) and
                         torch.equal(active.logits, delayed.logits),
                         activity_equal=torch.equal(ref.diagnostics.spikes, d.spikes) and
                         torch.equal(perm.diagnostics.spikes, d.spikes),
                         teaching_equal=torch.equal(d.teaching, perm.diagnostics.teaching),
                         gate_distribution_equal=torch.equal(gp.sort(-1).values,
                                                             perm.diagnostics.gate.sort(-1).values),
                         gate_bounded=bool((gp >= 1).all() and (gp <= 1.5).all()),
                         zero_feedback=not bool(no_feedback.g_rec.count_nonzero()))
            shift = (delayed.g_rec - active.g_rec * config.lambda_e **
                     (late.injection_idx - base.injection_idx)).norm().item()
            rows.append(dict(seed=seed, comparison=f'{plain} vs {gated}', checks=checks,
                             gate_mean=gp.mean().item(), gate_min=gp.min().item(), gate_max=gp.max().item(),
                             delayed_gate_residual_l2=shift))
    passed = bool(rows) and all(all(r['checks'].values()) for r in rows)
    atomic_json(path / 'gates.json', dict(passed=passed, partition='calibration', records=rows))
    return passed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('preflight', 'a', 'timing', 'b-gate'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--run', type=Path)
    p.add_argument('--run-alt', type=Path, help='stage-B pilot directory for the b-gate check')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    p.add_argument('--trials', type=int, default=32)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--with-direction', action='store_true')
    p.add_argument('--input-gain', type=float, default=1.0, help='stability configuration for preflight')
    args = p.parse_args(argv)
    if args.trials < 8 or args.threads < 1:
        p.error('at least eight trials and a positive thread count are required')
    if args.kind != 'preflight' and args.run is None:
        p.error('recorded-run diagnostics require --run')
    if args.kind == 'b-gate' and args.run_alt is None:
        p.error('b-gate checks require the stage-B pilot with --run-alt')
    args.out.mkdir(parents=True, exist_ok=False)
    device = configure_device(args.device, args.threads)
    if args.kind == 'preflight':
        passed = preflight(args.out, device, args.trials, (7101, 7102, 7103), args.input_gain)
    elif args.kind == 'a':
        passed = stage_a(args.run, args.out, device, args.trials, args.with_direction)
    elif args.kind == 'timing':
        passed = frozen_timing(args.run, args.out, device, args.trials)
    else:
        passed = b_gate_verification(args.run, args.run_alt, args.out, device, args.trials)
    print(f'{args.kind}: {"PASS" if passed else "FAIL"} ({args.out})', flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
