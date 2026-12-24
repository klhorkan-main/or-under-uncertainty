from itertools import combinations

import numpy as np
import pytest

from orlab import fleet as fl


def random_trips(seed, n=12):
    rng = np.random.default_rng(seed)
    trips = []
    for _ in range(n):
        route = tuple(int(p) for p in rng.choice(np.arange(1, 7), rng.integers(1, 3), replace=False))
        trips.append(fl.Trip(route, 1.0, float(rng.uniform(-1, 8)), float(rng.uniform(0, 0.6))))
    return trips


def total(trips, price):
    return sum(t.profit - price * t.late for t in trips)


@pytest.mark.parametrize("seed", range(8))
def test_exact_selection_matches_brute_force(seed):
    trips, price, ships = random_trips(seed), 3.0, 3
    best = 0.0
    for size in range(1, ships + 1):
        for group in combinations(trips, size):
            stops = [p for t in group for p in t.route]
            if len(stops) == len(set(stops)):
                best = max(best, total(group, price))
    chosen = fl.pick_exact(trips, ships, price)
    assert total(chosen, price) == pytest.approx(best)
    assert total(chosen, price) >= total(fl.pick_greedy(trips, ships, price), price) - 1e-9


def test_greedy_by_port_beats_highest_profit_first():
    # The two-stop trip has the highest profit but blocks two good single stops.
    trips = [fl.Trip((1,), 1, 5.0, 0), fl.Trip((2,), 1, 5.0, 0), fl.Trip((1, 2), 1, 6.0, 0)]
    assert total(fl.pick_greedy(trips, 2), 0) == 6
    assert total(fl.pick_greedy_by_port(trips, 2), 0) == total(fl.pick_exact(trips, 2), 0) == 10


def test_trip_profit_by_hand():
    demand, margin = np.array([[1.0, 0.3]]), np.array([[5.0, 8.0]])
    profit = fl.trip_profit(demand, margin, np.array([50.0]), load=1.5)
    assert profit == pytest.approx([5 + 8 * 0.3 - 2 * 0.2 - 0.07 * 50])


def test_late_distribution_matches_binomial():
    trips = [fl.Trip((i,), 1.0, 1.0, 0.3) for i in range(1, 4)]
    expected = [0.343, 0.441, 0.189, 0.027, 0, 0]
    assert fl.late_distribution(trips) == pytest.approx(expected)


def test_lookahead_gives_up_profit_to_avoid_lateness():
    """Late ships cost next quarter's trip, so the slightly richer late trip loses."""
    trips = [[fl.Trip((p,), 1.0, 5.0, 0.0) for p in range(1, 6)]
             + [fl.Trip((p,), 1.0, 5.5, 0.9) for p in range(1, 6)]] * 4
    assert all(t.late == 0.9 for t in fl.pick_exact(trips[0], 5))
    assert all(t.late == 0.0 for t in fl.plan_lookahead(trips)[0, 5])


def test_markov_chain_matches_direct_simulation():
    rng = np.random.default_rng(5)
    near = fl.make_world(rng, ports=6)
    # Long legs, so that ships are often late and the fleet keeps changing size.
    world = fl.World(near.demand_mean, near.margin_mean + 5, np.full((4, 7, 7), 42.0))
    routes = [(p,) for p in range(1, 7)]
    trips = [fl.price_trips(world, s, routes, 500, rng) for s in range(4)]
    policy = {(s, k): fl.pick_greedy(trips[s], k) for s in range(4) for k in range(6)}
    computed, late_share = fl.average_profit(policy, world, rng, {}, quarters=8, n=40_000)
    assert 0.3 < late_share < 0.7

    totals = []
    for _ in range(3000):
        ships, earned = fl.SHIPS, 0.0
        for quarter in range(8):
            late = 0
            for trip in policy[quarter % 4, ships]:
                demand, margin, days = world.draw(quarter % 4, trip.route, 1, rng)
                earned += fl.trip_profit(demand, margin, days, trip.load)[0]
                late += int(days[0] > fl.QUARTER_DAYS)
            ships = fl.SHIPS - late
        totals.append(earned / 8)
    error = np.std(totals) / np.sqrt(len(totals))
    assert computed == pytest.approx(np.mean(totals), abs=4 * error)


def test_policies_share_trip_values():
    rng = np.random.default_rng(7)
    world = fl.make_world(rng, ports=6)
    trips = [fl.price_trips(world, s, [(p,) for p in range(1, 7)], 200, rng) for s in range(4)]
    policy = {(s, k): fl.pick_greedy(trips[s], k) for s in range(4) for k in range(6)}
    priced = {}
    first = fl.average_profit(policy, world, rng, priced, n=500)
    assert fl.average_profit(dict(policy), world, rng, priced, n=500) == first


def test_sample_draws_come_from_the_planners_data():
    rng = np.random.default_rng(6)
    sample = fl.observe(fl.make_world(rng, ports=4), 5, rng)
    demand, _, _ = sample.draw(2, (3,), 200, rng)
    assert set(demand[:, 0]) <= set(sample.demand[2, 2])
