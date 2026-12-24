from dataclasses import replace

import numpy as np
import pytest

from orlab import ordering as od


@pytest.fixture(scope="module")
def world():
    return od.make_world(np.random.default_rng(0))


def test_tier_profits_add_up_to_the_chain(world):
    order = world.mean[4, 0]
    result = od.settle_month(
        order,
        world.demand[4, 0],
        world.retail_shares[4, 0],
        world.plant_shares[4, 0],
        world.retail_shares[3].mean(axis=0),
        world.plant_shares[3].mean(axis=0),
    )
    tiers = result["retailers"] + result["distributors"] + result["plants"]
    assert tiers == pytest.approx(result["chain"])


def test_hand_computed_single_line():
    one = np.ones((1, 1))
    demand = np.array([[80.0], [120.0]])
    result = od.settle_month(np.array([100.0]), demand, one, one, one, one)
    made = 100 * 1.05 * 1.05
    assert result["retailers"] == pytest.approx(12 * 90 - 6 * 100)
    assert result["chain"] == pytest.approx(12 * 90 - 1.5 * made)


def test_shortage_is_shared_by_buyers():
    """A distributor that expected half its orders ships that half, plus the buffer."""
    order = np.array([100.0, 100.0])
    demand = np.full((1, 2), 1e6)
    shares = np.array([[1.0, 0.0], [1.0, 0.0]])
    guess = np.array([[0.5, 0.5], [0.5, 0.5]])
    one = np.ones((2, 1))
    result = od.settle_month(order, demand, shares, one, guess, one)
    assert result["retailers"] == pytest.approx((12 - 6) * 105)


def test_each_fractile_is_best_for_its_owner():
    """Sweep one retailer's order through the chain with no sourcing noise."""
    demand = np.random.default_rng(1).gamma(16, 100 / 16, (200_000, 1))
    one = np.ones((1, 1))
    levels = np.arange(0.3, 0.99, 0.02)
    results = [
        od.settle_month(np.quantile(demand, [f]), demand, one, one, one, one) for f in levels
    ]
    best = {t: levels[int(np.argmax([r[t] for r in results]))] for t in ("retailers", "chain")}
    assert best["retailers"] == pytest.approx(od.RETAILER_FRACTILE, abs=0.03)
    # The upstream buffers raise the cost of a unit, so the optimum sits just below.
    assert best["chain"] == pytest.approx(od.CHAIN_FRACTILE, abs=0.04)


def test_upstream_guesses_ignore_the_scored_months_shares(world, monkeypatch):
    guesses, settle = [], od.settle_month

    def spy(order, demand, retail, plant, retail_guess, plant_guess):
        guesses.append((retail_guess.copy(), plant_guess.copy()))
        return settle(order, demand, retail, plant, retail_guess, plant_guess)

    monkeypatch.setattr(od, "settle_month", spy)
    od.score_year(world, 4, od.pooled_mean)
    retail, plant = world.retail_shares.copy(), world.plant_shares.copy()
    retail[4, 5:], plant[4, 5:] = 0.25, 0.5  # from month 5 of the scored year
    od.score_year(replace(world, retail_shares=retail, plant_shares=plant), 4, od.pooled_mean)
    before, after = guesses[:12], guesses[12:]
    for month in range(6):
        assert np.array_equal(before[month][0], after[month][0])
        assert np.array_equal(before[month][1], after[month][1])
    assert not np.array_equal(before[6][0], after[6][0])


def test_rules_never_see_the_month_they_order_for(world):
    seen = []

    def spy(past, month):
        seen.append((len(past), month))
        return od.pooled_mean(past, month)

    od.score_year(world, 4, spy)
    assert seen == [(48 + m, m) for m in range(12)]


def test_tuning_does_not_depend_on_the_test_year(monkeypatch):
    before = od.run_world(3)["tuned"]
    original = od.make_world

    def other_test_year(rng):
        world = original(rng)
        demand = world.demand.copy()
        demand[4] *= 0.2  # year 5, the test year
        return replace(world, demand=demand)

    monkeypatch.setattr(od, "make_world", other_test_year)
    after = od.run_world(3)["tuned"]
    assert after["setting"] == before["setting"]
    assert after["validation"] == before["validation"]
    assert after["test"] != before["test"]


def test_smooth_quantile_recovers_a_clean_wave():
    t = np.arange(36)
    mean = 100 + 20 * np.cos(2 * np.pi * t / 12)
    past = np.repeat(mean[:, None, None], 30, axis=1)
    assert od.smooth_quantile(past, 6, 0.9) == pytest.approx([80.0])


def test_smooth_quantile_adds_the_noise_quantile():
    noise = np.random.default_rng(2).gamma(16, 1 / 16, (36, 2000, 1))
    past = 100 * noise
    expected = 100 * np.quantile(noise, 0.9)
    assert od.smooth_quantile(past, 6, 0.9) == pytest.approx([expected], rel=0.01)
