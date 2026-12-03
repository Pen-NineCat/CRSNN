"""Seven-cue majority task and trial timing (experiment plan §2.1)."""

from dataclasses import dataclass
from itertools import product
import math
import operator

import numpy as np


_N_CUES = 7
_CHANNELS_PER_SIDE = 16
_SLOT_MS = 100.0
_ACTIVE_MS = 50.0
_CUE_RATE_HZ = 40.0
_BACKGROUND_RATE_HZ = 2.0
_MARGINS = np.arange(-_N_CUES, _N_CUES + 1, 2, dtype=np.int64)
_TEMPLATES = np.array(list(product((-1, 1), repeat=_N_CUES)), dtype=np.int8)
_TEMPLATES_BY_MARGIN = tuple(
    _TEMPLATES[_TEMPLATES.sum(axis=1) == margin] for margin in _MARGINS
)


@dataclass(frozen=True)
class TaskConfig:
    """Timing parameters; all durations must be exact multiples of ``dt_ms``."""

    dt_ms: float = 5.0
    readout_delay_ms: float = 200.0
    teaching_delay_ms: float = 0.0
    update_steps: int = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.dt_ms) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        self._to_steps(_SLOT_MS, "cue slot")
        self._to_steps(_ACTIVE_MS, "cue activation")
        self._to_steps(self.readout_delay_ms, "readout_delay_ms")
        self._to_steps(self.teaching_delay_ms, "teaching_delay_ms")
        if operator.index(self.update_steps) <= 0:
            raise ValueError("update_steps must be a positive integer")

    def _to_steps(self, duration_ms: float, name: str) -> int:
        steps = duration_ms / self.dt_ms
        if not math.isfinite(steps) or duration_ms < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        rounded = round(steps)
        if (duration_ms > 0 and rounded == 0) or not math.isclose(
            steps, rounded, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(f"{name} must be an exact multiple of dt_ms")
        return rounded

    @property
    def cue_slot_steps(self) -> int:
        return self._to_steps(_SLOT_MS, "cue slot")

    @property
    def cue_active_steps(self) -> int:
        return self._to_steps(_ACTIVE_MS, "cue activation")

    @property
    def last_cue_idx(self) -> int:
        """Index of the seventh cue's last active step, not its slot's end."""
        return (_N_CUES - 1) * self.cue_slot_steps + self.cue_active_steps - 1

    @property
    def decision_idx(self) -> int:
        return self.last_cue_idx + self._to_steps(self.readout_delay_ms, "readout_delay_ms")

    @property
    def injection_idx(self) -> int:
        return self.decision_idx + self._to_steps(self.teaching_delay_ms, "teaching_delay_ms")

    @property
    def n_steps(self) -> int:
        """Number of simulated steps, through the inclusive end of the update window."""
        return self.injection_idx + operator.index(self.update_steps)


@dataclass(frozen=True)
class TrialSet:
    """Binary input spikes (left channels first), labels, margins, and ordered cues.

    A cue of +1 means left and -1 means right; the label is 1 for a left
    majority and 0 otherwise. Margins are the signed sum of each trial's cues.
    """

    spikes: np.ndarray
    labels: np.ndarray
    delta: np.ndarray
    cues: np.ndarray


def make_trials(cfg: TaskConfig, n_trials: int, seed: int) -> TrialSet:
    """Draw balanced trials, using the same trial and per-step RNGs across delays.

    Every signed margin gets the same quota, with any remainder assigned to
    randomly selected distinct margins. Each slot in a margin's quota samples
    a template uniformly with replacement. Use different seeds for independent
    data splits, and reuse the same seed and size to pair delay conditions.
    """
    n_trials = operator.index(n_trials)
    if n_trials < 0:
        raise ValueError("n_trials must be nonnegative")

    template_seed, spike_seed = np.random.SeedSequence(operator.index(seed)).spawn(2)
    template_rng = np.random.default_rng(template_seed)
    base, remainder = divmod(n_trials, len(_MARGINS))
    quotas = np.full(len(_MARGINS), base, dtype=np.int64)
    if remainder:
        quotas[template_rng.choice(len(_MARGINS), size=remainder, replace=False)] += 1

    cues = np.empty((n_trials, _N_CUES), dtype=np.int8)
    begin = 0
    for quota, pool in zip(quotas, _TEMPLATES_BY_MARGIN):
        end = begin + quota
        cues[begin:end] = pool[template_rng.integers(len(pool), size=quota)]
        begin = end
    template_rng.shuffle(cues, axis=0)
    delta = cues.sum(axis=1, dtype=np.int64)
    labels = (delta > 0).astype(np.int64)

    step_seconds = cfg.dt_ms / 1000.0
    cue_prob = -math.expm1(-_CUE_RATE_HZ * step_seconds)
    background_prob = -math.expm1(-_BACKGROUND_RATE_HZ * step_seconds)
    left_prob = np.where(cues == 1, cue_prob, background_prob)
    right_prob = np.where(cues == -1, cue_prob, background_prob)
    n_steps = cfg.n_steps
    shape = (n_trials, 2 * _CHANNELS_PER_SIDE)
    spikes = np.empty((n_trials, n_steps, shape[1]), dtype=np.bool_)
    slot_steps, active_steps = cfg.cue_slot_steps, cfg.cue_active_steps
    for t, time_seed in enumerate(spike_seed.spawn(n_steps)):
        # Sampling a complete time slice from its own stream makes longer
        # trials extend the existing input rather than resample earlier steps.
        draws = np.random.default_rng(time_seed).random(shape)
        cue, step_in_slot = divmod(t, slot_steps)
        if cue < _N_CUES and step_in_slot < active_steps:
            channels = _CHANNELS_PER_SIDE
            np.less(draws[:, :channels], left_prob[:, cue, None], out=spikes[:, t, :channels])
            np.less(draws[:, channels:], right_prob[:, cue, None], out=spikes[:, t, channels:])
        else:
            np.less(draws, background_prob, out=spikes[:, t, :])
    return TrialSet(spikes=spikes, labels=labels, delta=delta, cues=cues)
