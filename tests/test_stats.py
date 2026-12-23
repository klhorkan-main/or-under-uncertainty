import numpy as np
import pytest

from orlab.stats import bootstrap_ci, summarize


def test_interval_is_close_to_normal_theory():
    values = np.random.default_rng(0).normal(3, 2, 400)
    low, high = bootstrap_ci(values)
    half = 1.96 * values.std(ddof=1) / 20
    assert (low, high) == pytest.approx((values.mean() - half, values.mean() + half), abs=0.03)


def test_one_world_is_rejected():
    with pytest.raises(ValueError):
        summarize([1.0])
