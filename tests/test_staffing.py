import math

import numpy as np
import pytest

from orlab import staffing as st


def erlang_c_wait(load, servers):
    """Mean number waiting in a stationary M/M/k queue."""
    blocking = 1.0
    for k in range(1, servers + 1):
        blocking = load * blocking / (k + load * blocking)
    rho = load / servers
    p_wait = blocking / (1 - rho * (1 - blocking))
    return p_wait * rho / (1 - rho)


@pytest.mark.parametrize("rate,servers", [(80, 10), (180, 20)])
def test_simulator_matches_erlang_c(rate, servers):
    rng = np.random.default_rng(1)
    days = 3000
    steps = st.HOURS * st.SLOTS * st.STEPS
    arrivals = rng.poisson(rate * st.DT, (days, steps))
    plan = np.full((days, st.HOURS, st.SLOTS), servers)
    cost = st.simulate(arrivals, plan, rng).mean()
    waiting = (cost / st.HOURS - st.SERVER_COST * servers) / st.WAIT_COST
    # Discrete steps and the empty start both bias this slightly.
    assert waiting == pytest.approx(erlang_c_wait(rate * st.MEAN_SERVICE, servers), rel=0.08)


def test_offered_load_settles_at_rate_times_service():
    load = st.offered_load(np.full((1, 24), 100.0))
    assert load[0, -1] == pytest.approx(np.full(st.SLOTS, 10.0))
    assert load[0, 0, 0] < 10.0  # starts empty


def test_no_arrivals_costs_only_servers():
    plan = np.ones((2, 24, st.SLOTS), dtype=int)
    arrivals = np.zeros((2, 24 * st.SLOTS * st.STEPS), dtype=int)
    cost = st.simulate(arrivals, plan, np.random.default_rng(0))
    assert cost == pytest.approx([24 * st.SERVER_COST] * 2)


def test_adaptive_forecast_uses_only_finished_hours():
    rng = np.random.default_rng(2)
    world = st.make_world(rng)
    days = st.sample_days(world, 3, rng)
    before = st.adaptive_forecast(world.profile, 20.0, days).load
    changed = days.arrivals.copy()
    changed[:, 12 * st.SLOTS * st.STEPS :] += 5  # from noon on
    after = st.adaptive_forecast(world.profile, 20.0, st.Days(days.weekday, days.rate, changed)).load
    assert np.array_equal(before[:, :13], after[:, :13])
    assert not np.array_equal(before[:, 13:], after[:, 13:])


def test_busyness_update_by_hand():
    # Prior shape 20. Hour 0 brings 30 jobs where 10 were expected, so the rate for hour 1 is scaled by 50/30.
    profile = np.full((7, 24), 10.0)
    arrivals = np.zeros((1, 24 * st.SLOTS * st.STEPS), dtype=int)
    arrivals[0, 0] = 30
    days = st.Days(np.array([0]), np.full((1, 24), 10.0), arrivals)
    forecast = st.adaptive_forecast(profile, 20.0, days)
    believed = np.full((1, 24), 10.0)
    believed[0, 1] = 10 * 50 / 30
    seen = days.counts.astype(float)
    load = st.offered_load(seen, believed)[0, 1]
    assert forecast.load[0, 1] == pytest.approx(load)
    assert forecast.spread[0, 1] == pytest.approx(np.sqrt(load + load**2 / 50))


def test_settings_do_not_depend_on_the_test_days(monkeypatch):
    before = st.run_world(3, n_fit=21, n_validate=5, n_test=5)
    original, calls = st.sample_days, []

    def busier_test_days(world, n, rng):
        days = original(world, n, rng)
        calls.append(n)
        return st.Days(days.weekday, days.rate, days.arrivals * 3) if len(calls) == 3 else days

    monkeypatch.setattr(st, "sample_days", busier_test_days)
    after = st.run_world(3, n_fit=21, n_validate=5, n_test=5)
    assert len(calls) == 3
    for name in ("constant", "calendar", "adaptive"):
        assert after[name]["setting"] == before[name]["setting"]
        assert after[name]["test"] != before[name]["test"]


def test_day_shape_is_recovered():
    rng = np.random.default_rng(3)
    world = st.World(np.full((7, 24), 200.0), day_shape=20.0, hour_sigma=0.0)
    history = st.sample_days(world, 1400, rng)
    assert st.fit_day_shape(history, st.fit_profile(history)) == pytest.approx(20, rel=0.15)


def test_margin_grows_with_beta():
    forecast = st.Forecast(np.full((1, 24, 4), 16.0), np.full((1, 24, 4), 4.0))
    assert (st.staff(forecast, 0.0) == 16).all()
    assert (st.staff(forecast, 1.5) == math.ceil(22)).all()
