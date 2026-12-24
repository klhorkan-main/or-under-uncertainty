"""Summaries across independent synthetic worlds."""

import numpy as np


def bootstrap_ci(values, level=0.95, n_boot=10_000, seed=0):
    """Percentile bootstrap interval for the mean. Each value is one world."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("need a one-dimensional array with at least two worlds")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(n_boot, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def summarize(values):
    """Mean, 95% interval, median and share of worlds above zero."""
    values = np.asarray(values, dtype=float)
    low, high = bootstrap_ci(values)
    return {
        "mean": float(values.mean()),
        "ci_low": low,
        "ci_high": high,
        "median": float(np.median(values)),
        "share_positive": float((values > 0).mean()),
        "worlds": len(values),
    }
