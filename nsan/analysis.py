"""Paired-seed summaries; samples within a training seed are not repeats."""
from __future__ import annotations

import numpy as np


def paired_estimate(values, *, confidence=0.95, minimum=0.02, draws=10_000, seed=1941):
    differences = np.asarray(values, dtype=np.float64)
    if differences.ndim != 1 or not np.isfinite(differences).all():
        raise ValueError("expected a finite one-dimensional vector of paired differences")
    if not 0 < confidence < 1 or draws < 2 or minimum <= 0:
        raise ValueError("invalid inference settings")
    result = dict(n=len(differences), point=None, interval=None, confidence=confidence,
                  minimum=minimum, supports_positive_practical=None,
                  supports_at_least_minimum=None, rules_out_minimum=None)
    if len(differences) == 0:
        return result
    result["point"] = float(differences.mean())
    if len(differences) < 2:
        return result
    samples = np.random.default_rng(seed).choice(differences, (draws, len(differences)))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(samples.mean(axis=1), [alpha, 1 - alpha]).tolist()
    result.update(interval=[low, high],
                  supports_positive_practical=bool(result["point"] >= minimum and low > 0),
                  supports_at_least_minimum=bool(low >= minimum),
                  rules_out_minimum=bool(high < minimum))
    return result


def first_sustained_threshold(history, threshold=0.75):
    """Return first checkpoint of the first consecutive pair above threshold."""
    previous = None
    for step, score in history:
        if score >= threshold:
            if previous is not None:
                return previous
            previous = step
        else:
            previous = None
    return None
