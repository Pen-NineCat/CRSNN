"""Train paired experimental arms with locked splits and write machine-readable artifacts."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from nsan.analysis import first_sustained_threshold, paired_estimate
from nsan.model import Condition, ModelConfig, RSNN
from nsan.task import TaskConfig, make_trials


PROFILES = {
    'smoke': dict(train_trials=64, val_trials=64, test_trials=0, eval_every=32, seeds=(7001,)),
    'pilot': dict(train_trials=3200, val_trials=400, test_trials=0, eval_every=640,
                  seeds=(7101, 7102, 7103)),
    'confirm': dict(train_trials=12800, val_trials=400, test_trials=1600, eval_every=1280,
                    seeds=tuple(range(7201, 7221))),
}
GROUPS = {'A': ('A0', 'A1', 'A-ret'), 'B': ('A1', 'B1', 'B2', 'B3'),
          'C': ('C-L', 'C-S', 'C-I')}
ALLOWED = set().union(*GROUPS.values(), {'A-scale', 'A-dense-direct', 'A-dense-diffuse',
                                        'B2-constant', 'B3-constant', 'B2-shuffled', 'B3-shuffled',
                                        'C-S-matched', 'C-I-matched', 'C-L-gate-only', 'C-S-gate-only'})


def parse_seeds(text):
    values = tuple(int(x) for x in text.split(','))
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise argparse.ArgumentTypeError('seeds must be unique, non-negative integers')
    return values


def parse_groups(text):
    groups = tuple(text.split(','))
    if not groups or len(set(groups)) != len(groups) or set(groups).difference(ALLOWED):
        raise argparse.ArgumentTypeError(f'invalid groups; allowed: {", ".join(sorted(ALLOWED))}')
    return groups


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=GROUPS, default='A')
    p.add_argument('--profile', choices=PROFILES, default='smoke')
    p.add_argument('--out', type=Path, required=True, help='new results directory')
    p.add_argument('--groups', type=parse_groups)
    p.add_argument('--seeds', type=parse_seeds)
    for key in ('train_trials', 'val_trials', 'test_trials', 'eval_every'):
        p.add_argument('--' + key.replace('_', '-'), type=int)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--readout-delay-ms', type=float, default=200)
    p.add_argument('--teaching-delay-ms', type=float, default=0)
    p.add_argument('--lr-rec', type=float, default=1e-3)
    p.add_argument('--lr-out', type=float, default=1e-2)
    p.add_argument('--input-gain', type=float, default=1.0)
    p.add_argument('--rec-gain', type=float, default=0.5)
    p.add_argument('--out-gain', type=float, default=0.2)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--cuda-graph', choices=('auto', 'on', 'off'), default='auto')
    p.add_argument('--scale', type=float, help='independently calibrated A-scale teaching multiplier')
    p.add_argument('--constant-gate', type=float, help='independently calibrated fixed gate')
    p.add_argument('--condition-overrides', type=Path, help='independent calibration JSON by group name')
    p.add_argument('--reuse-run', type=Path, help='reuse identical A1/B3 training from a previous stage')
    p.add_argument('--no-checkpoints', action='store_true')
    return p


def atomic_json(path, value):
    target = Path(path)
    scratch = target.with_suffix(target.suffix + '.tmp')
    scratch.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                       encoding='utf-8')
    scratch.replace(target)


def append_json(path, value):
    with Path(path).open('a', encoding='utf-8') as file:
        file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def split_seed(seed, partition):
    """Derive disjoint, repeatable RNG streams across data uses."""
    keys = {'train': 10, 'validation': 20, 'test': 30, 'calibration': 40,
            'probe_train': 50, 'probe_validation': 60, 'probe_test': 70, 'probe_update': 80}
    return int(np.random.SeedSequence([seed, keys[partition], 231029]).generate_state(1)[0])


def condition_for(name, args, overrides):
    changes = overrides.get(name, {})
    if name == 'A-scale':
        scale = changes.get('teaching_scale', args.scale)
        if scale is None or scale <= 0:
            raise ValueError('A-scale requires a positive independently calibrated teaching multiplier')
        base = Condition.for_group('A0', teaching_scale=scale)
    elif name.startswith('A-dense-'):
        base = Condition.for_group('A0' if name.endswith('direct') else 'A1', feedback='dense')
    elif name.endswith('-constant'):
        value = changes.get('constant_gate', args.constant_gate)
        if value is None or value <= 0:
            raise ValueError('constant gate requires positive independent calibration')
        base = Condition.for_group(name[:2], constant_gate=value)
    elif name.endswith('-shuffled'):
        base = Condition.for_group(name[:2], shuffle_gate=True)
    elif name.endswith('-matched'):
        if not {'beta', 'gamma'}.issubset(changes):
            raise ValueError(f'{name} requires beta and gamma from independent calibration')
        base = Condition.for_group(name[:3])
    elif name.endswith('-gate-only'):
        base = Condition.for_group(name[:3], beta=0.0)
    else:
        base = Condition.for_group(name)
    return replace(base, **changes)


class BatchExecution:
    """Optional fixed-shape CUDA capture with persistent inputs and weights."""
    def __init__(self, model, task, condition, train, args):
        self.model = model
        self.task = task
        self.condition = condition
        self.train = train
        self.args = args
        self.graph = None
        self.can_graph = model.w_rec.is_cuda and args.cuda_graph != 'off'
        self.graph_shape = None
        self.graph_status = 'unused' if self.can_graph else 'eager'

    def forward(self, x, y):
        return self.model.simulate(x, y if self.train else None,
                                   decision_idx=self.task.decision_idx,
                                   injection_idx=self.task.injection_idx,
                                   condition=self.condition, diagnostics=False)

    def commit(self, result):
        if self.train:
            self.model.step(result, self.args.lr_rec, self.args.lr_out)

    def capture(self, x, y):
        self.static_x, self.static_y = x.clone(), y.clone()
        weights = tuple(w.clone() for w in (self.model.w_rec, self.model.w_out))
        device = x.device
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                expected = self.forward(self.static_x, self.static_y)
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.forward(self.static_x, self.static_y)
                self.commit(output)
            for w, state in zip((self.model.w_rec, self.model.w_out), weights):
                w.copy_(state)
            graph.replay()
            # A one-time comparison prevents a silently stale or inexact capture.
            torch.testing.assert_close(output.logits, expected.logits, rtol=2e-4, atol=3e-5)
            if self.train:
                for actual, reference in ((output.g_rec, expected.g_rec), (output.g_out, expected.g_out)):
                    torch.testing.assert_close(actual, reference, rtol=2e-4, atol=3e-5)
                captured = tuple(w.clone() for w in (self.model.w_rec, self.model.w_out))
                for w, state in zip((self.model.w_rec, self.model.w_out), weights):
                    w.copy_(state)
                self.commit(expected)
                for w, snapshot in zip((self.model.w_rec, self.model.w_out), captured):
                    torch.testing.assert_close(w, snapshot, rtol=2e-4, atol=3e-6)
                # The first batch was checked and applied exactly once, in eager mode.
            self.graph, self.graph_output = graph, output
            self.graph_shape = x.shape
            self.graph_status = 'captured-and-checked'
            return expected

    def __call__(self, x, y):
        if self.graph is not None and x.shape == self.graph_shape:
            self.static_x.copy_(x)
            self.static_y.copy_(y)
            self.graph.replay()
            return self.graph_output
        if self.can_graph and self.graph is None and len(x) == self.args.batch_size:
            snapshots = tuple(w.clone() for w in (self.model.w_rec, self.model.w_out))
            try:
                return self.capture(x, y)
            except (RuntimeError, AssertionError) as exc:
                for w, state in zip((self.model.w_rec, self.model.w_out), snapshots):
                    w.copy_(state)
                if self.args.cuda_graph == 'on':
                    raise
                self.can_graph = False
                self.graph_status = 'eager-fallback: ' + str(exc).splitlines()[0]
                print(self.graph_status, file=sys.stderr, flush=True)
        output = self.forward(x, y)
        self.commit(output)
        return output


def tensor_trials(task, n, seed, device):
    trial = make_trials(task, n, seed)
    return tuple(torch.as_tensor(x, device=device) for x in (trial.spikes, trial.labels, trial.delta))


def batches(tensors, size):
    for i in range(0, len(tensors[0]), size):
        yield tuple(t[i:i + size] for t in tensors)


def evaluate(execution, data, batch):
    logits = torch.cat([execution(x, y).logits.clone() for x, y, _ in batches(data, batch)])
    _, gold, diff = data
    correct = logits.argmax(1) == gold
    acc = correct.float().mean().item()
    loss = F.cross_entropy(logits, gold).item()
    if not math.isfinite(loss):
        raise FloatingPointError('non-finite cross-entropy at checkpoint')
    levels = {}
    for level in (1, 3, 5, 7):
        mask = diff.abs() == level
        n = mask.sum().item()
        levels[str(level)] = {'n': n, 'accuracy': (correct & mask).sum().item() / n if n else None}
    return dict(accuracy=acc, cross_entropy=loss, by_margin=levels)


def checkpoint(directory, model, count):
    if count is None:
        return
    torch.save({'w_rec': model.w_rec.detach().cpu(), 'w_out': model.w_out.detach().cpu(),
                'count': count}, directory / f'checkpoint-{count:05d}.pt')


def train_arm(args, task, model_config, device, seed, group, condition, data):
    directory = args.out / f'seed-{seed}' / group
    directory.mkdir(parents=True)
    journal = directory / 'metrics.jsonl'
    model = RSNN(model_config, seed=seed, device=device)
    trainer = BatchExecution(model, task, condition, True, args)
    evaluator = BatchExecution(model, task, condition, False, args)
    rng = time.monotonic()
    history, count, norm_count = [], 0, 0
    norm_total = torch.zeros((), device=device)
    last_norm = None

    def record(split, values):
        row = dict(seed=seed, group=group, trials=count, split=split,
                   time_s=round(time.monotonic() - rng, 3), **values)
        append_json(journal, row)
        print(f"{seed:5d} {group:16s} {count:5d} {split:10s} "
              f"acc={values['accuracy']:.3f} ce={values['cross_entropy']:.4f}", flush=True)

    try:
        val = evaluate(evaluator, data['validation'], args.batch_size)
        record('validation', val)
        if not args.no_checkpoints:
            checkpoint(directory, model, 0)
        next_eval = args.eval_every
        for x, y, _ in batches(data['train'], args.batch_size):
            result = trainer(x, y)
            norm_total.add_(result.g_rec.square().sum(1).sum())
            norm_count += len(x)
            count += len(x)
            if count >= next_eval or count == args.train_trials:
                val = evaluate(evaluator, data['validation'], args.batch_size)
                history.append((count, val['accuracy']))
                last_norm = math.sqrt(norm_total.item() / norm_count)
                if not math.isfinite(last_norm):
                    raise FloatingPointError('non-finite raw recurrent update at checkpoint')
                record('validation', dict(val, raw_recurrent_rms=last_norm))
                next_eval += args.eval_every
                norm_total.zero_()
                norm_count = 0
            if (not args.no_checkpoints and
                    count in (args.train_trials, args.train_trials // (2 * args.batch_size) * args.batch_size)):
                checkpoint(directory, model, count)
        test = None
        if 'test' in data:
            test = evaluate(evaluator, data['test'], args.batch_size)
            record('test', test)
        result = dict(seed=seed, group=group, status='ok', validation=val,
                      test=test, trials=count, reached_at=first_sustained_threshold(history),
                      raw_recurrent_rms=last_norm, time_s=round(time.monotonic() - rng, 3),
                      graph_train=trainer.graph_status, graph_eval=evaluator.graph_status)
    except FloatingPointError as exc:
        result = dict(seed=seed, group=group, status='non-finite', trials=count, error=str(exc))
    atomic_json(directory / 'result.json', result)
    return result


def summarize(results, stage, profile, seeds, groups, standard_budget):
    view = {(item['seed'], item['group']): item for item in results if item['status'] == 'ok'}
    arms = {g: [r for (s, name), r in view.items() if name == g]
            for g in sorted({r['group'] for r in results})}
    primary_split = 'test' if profile == 'confirm' else 'validation'
    definitions = {
        'A': [('A1-A0', {'A1': 1, 'A0': -1})],
        'B': [('B2-A1', {'B2': 1, 'A1': -1}),
              ('interaction', {'B3': 1, 'B1': -1, 'B2': -1, 'A1': 1})],
        'C': [('C-L-C-S', {'C-L': 1, 'C-S': -1}), ('C-L-C-I', {'C-L': 1, 'C-I': -1})],
    }
    ci = 1 - .05 / {'A': 1, 'B': 3, 'C': 2}[stage]
    comparisons = {}
    complete = len(results) == len(seeds) * len(groups)
    confirmation = (profile == 'confirm' and standard_budget and len(seeds) >= 20 and complete and
                    all(r['status'] == 'ok' for r in results))
    for label, weights in definitions[stage]:
        paired = {s: sum(value * view[s, g][primary_split]['accuracy'] for g, value in weights.items())
                  for s in seeds if all((s, g) in view for g in weights)}
        row = dict(paired_estimate(list(paired.values()), confidence=ci), paired_differences=paired)
        if not confirmation or row['n'] < 20:
            for name in ('supports_positive_practical', 'supports_at_least_minimum', 'rules_out_minimum'):
                row[name] = None
        comparisons[label] = row
    return dict(profile=profile, stage=stage, primary_split=primary_split, complete=complete,
                confirmatory=(confirmation and all(c['n'] >= 20 for c in comparisons.values())), arms={
                    g: dict(n=len(rs), median_accuracy=(float(np.median(
                        [r[primary_split]['accuracy'] for r in rs])) if rs else None),
                        n_reached=sum(r['reached_at'] is not None for r in rs)) for g, rs in arms.items()},
                comparisons=comparisons)


def reuse_arm(source, target, seed, group, different_name, no_checkpoints):
    original = source / f'seed-{seed}' / different_name
    record = json.loads((original / 'result.json').read_text(encoding='utf-8'))
    if record['status'] != 'ok':
        raise ValueError(f'cannot reuse failed result {original}')
    output = target / f'seed-{seed}' / group
    output.mkdir(parents=True)
    record = dict(record, group=group, reused_from=str(original))
    for line in (original / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
        append_json(output / 'metrics.jsonl', dict(json.loads(line), group=group, reused_from=str(original)))
    if not no_checkpoints:
        for path in original.glob('checkpoint-*.pt'):
            shutil.copy2(path, output / path.name)
    atomic_json(output / 'result.json', record)
    print(f'{seed}: {group} reused {different_name} at {source}', flush=True)
    return record


def validate_reuse(args, manifest):
    mapping = {'A1': 'A1', 'C-L': 'B3'}
    selected = {name: mapping[name] for name in args.groups if name in mapping}
    past = json.loads((args.reuse_run / 'manifest.json').read_text(encoding='utf-8'))
    current = json.loads(json.dumps(manifest))
    for name in ('train_trials', 'val_trials', 'test_trials', 'eval_every', 'batch_size', 'lr_rec',
                 'lr_out', 'seeds', 'profile'):
        if past['options'][name] != current['options'][name]:
            raise ValueError(f'reused run differs in {name}')
    if past['task'] != current['task'] or past['model'] != current['model']:
        raise ValueError('reused run differs in task or model configuration')
    for name in ('nsan/task.py', 'nsan/model.py', 'nsan/run.py'):
        old = past['experiment_sources'].get(str(Path(name)))
        new = current['experiment_sources'].get(str(Path(name)))
        if old is None or old != new:
            raise ValueError(f'reused run differs in {name} source')
    for local, origin in selected.items():
        if current['conditions'][local] != past['conditions'].get(origin):
            raise ValueError(f'reused run differs in {local} condition')
        for seed in args.seeds:
            prefix = args.reuse_run / f'seed-{seed}' / origin
            needed = [prefix / 'result.json', prefix / 'metrics.jsonl']
            if not args.no_checkpoints:
                needed.append(prefix / f'checkpoint-{args.train_trials:05d}.pt')
            if not all(path.is_file() for path in needed):
                raise FileNotFoundError(f'incomplete reused arm: {prefix}')
    return selected


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    defaults = PROFILES[args.profile]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.groups = args.groups or GROUPS[args.stage]
    if min(args.train_trials, args.val_trials, args.batch_size, args.eval_every, args.threads) < 1:
        p.error('training sizes, validation size, and CPU thread count must be positive')
    if min(args.lr_rec, args.lr_out, args.input_gain, args.rec_gain, args.out_gain) < 0:
        p.error('gains and learning rates must be non-negative')
    if args.train_trials % args.batch_size or args.eval_every % args.batch_size:
        p.error('training size and checkpoint interval must be multiples of batch size')
    if args.profile == 'confirm' and args.test_trials < 1:
        p.error('confirm profile requires an independent test split')
    if args.profile != 'confirm' and args.test_trials != 0:
        p.error('test split must be unused in smoke and pilot profiles')
    if args.profile == 'confirm' and set(args.seeds) & set().union(PROFILES['pilot']['seeds'], PROFILES['smoke']['seeds']):
        p.error('confirmation must not reuse built-in pilot or smoke seeds')
    torch.set_num_threads(args.threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    if device.type == 'cpu' and args.cuda_graph == 'on':
        p.error('CUDA Graph requires CUDA')
    task = TaskConfig(readout_delay_ms=args.readout_delay_ms,
                      teaching_delay_ms=args.teaching_delay_ms)
    mc = ModelConfig(input_gain=args.input_gain, rec_gain=args.rec_gain, out_gain=args.out_gain)
    try:
        overrides = (json.loads(args.condition_overrides.read_text(encoding='utf-8'))
                     if args.condition_overrides else {})
        conditions = {g: condition_for(g, args, overrides) for g in args.groups}
    except (TypeError, ValueError) as exc:
        p.error(str(exc))
    root = Path(__file__).resolve().parent.parent
    options = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    standard_budget = all(getattr(args, key) == PROFILES['confirm'][key] for key in
                          ('train_trials', 'val_trials', 'test_trials', 'eval_every')) and args.batch_size == 32
    manifest = dict(options=options, task=asdict(task),
                    model=asdict(mc), conditions={g: asdict(c) for g, c in conditions.items()},
                    experiment_sources={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in sorted((root / 'nsan').glob('*.py'))},
                    environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                     numpy=np.__version__, platform=platform.platform(), device=str(device),
                                     cuda_build=torch.version.cuda,
                                     gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None))
    reuse = validate_reuse(args, manifest) if args.reuse_run else {}
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / 'manifest.json', manifest)
    results = []
    with torch.no_grad():
        for seed in args.seeds:
            data = {name: tensor_trials(task, n, split_seed(seed, name), device) for name, n in
                    {'train': args.train_trials, 'validation': args.val_trials, 'test': args.test_trials}.items()
                    if n > 0} if any(g not in reuse for g in args.groups) else {}
            for group, condition in conditions.items():
                result = (reuse_arm(args.reuse_run, args.out, seed, group, reuse[group], args.no_checkpoints)
                          if group in reuse else train_arm(args, task, mc, device, seed, group, condition, data))
                results.append(result)
                atomic_json(args.out / 'summary.json', summarize(results, args.stage, args.profile,
                            args.seeds, args.groups, standard_budget))
    if any(r['status'] != 'ok' for r in results):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
