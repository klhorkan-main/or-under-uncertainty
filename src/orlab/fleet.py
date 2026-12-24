"""Routing a small tanker fleet when a late ship misses the next quarter.

Each quarter the planner assigns ships to round trips with one or two stops
and picks each cargo size. Demand, margins and travel times are random. A trip
longer than the quarter still pays, but the ship is unavailable for the next
one. The planner sees a limited sample of past outcomes, never the truth.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SEASONS = 4
SHIPS = 5
CAPACITY = 2.0  # million barrels
LOADS = np.arange(0.25, CAPACITY + 1e-9, 0.25)
QUARTER_DAYS = 90.0
PORT_DAYS = 4.0
DAY_COST = 0.07  # $ million per ship-day
UNSOLD_COST = 2.0  # $ per barrel brought back
DISCOUNT = 0.97  # per quarter
LATE_PRICES = np.array([0.0, 0.5, 1, 2, 3, 4, 6, 8, 12, 20])  # $ million


@dataclass(frozen=True)
class World:
    """The true distributions."""

    demand_mean: np.ndarray  # (4, ports), million barrels
    margin_mean: np.ndarray  # (4, ports), $ per barrel
    leg_days: np.ndarray  # (4, ports + 1, ports + 1); index 0 is home
    demand_sigma: float = 0.35
    margin_sd: float = 1.5
    travel_sigma: float = 0.15

    def draw(self, season, route, n, rng):
        """Demand and margin at each stop, and total days, for n trips."""
        stops = np.array(route)
        shape = (n, len(stops))
        s = self.demand_sigma
        demand = self.demand_mean[season, stops - 1] * rng.lognormal(-s * s / 2, s, shape)
        margin = rng.normal(self.margin_mean[season, stops - 1], self.margin_sd, shape)
        path = np.array([0, *route, 0])
        legs = self.leg_days[season, path[:-1], path[1:]]
        t = self.travel_sigma
        days = legs * rng.lognormal(-t * t / 2, t, (n, len(legs)))
        return demand, margin, days.sum(axis=1) + PORT_DAYS * len(stops)


@dataclass(frozen=True)
class Sample:
    """What the planner has: past outcomes, resampled with replacement."""

    demand: np.ndarray  # (4, ports, n)
    margin: np.ndarray  # (4, ports, n)
    legs: np.ndarray  # (4, ports + 1, ports + 1, n)

    def draw(self, season, route, n, rng):
        stops = np.array(route)
        size = self.demand.shape[-1]
        # Demand and margin at a port come from the same past visit.
        pick = rng.integers(size, size=(n, len(stops)))
        demand = self.demand[season, stops - 1, pick]
        margin = self.margin[season, stops - 1, pick]
        path = np.array([0, *route, 0])
        pick = rng.integers(size, size=(n, len(path) - 1))
        days = self.legs[season, path[:-1], path[1:], pick]
        return demand, margin, days.sum(axis=1) + PORT_DAYS * len(stops)


def make_world(rng, ports=10):
    bearing = rng.uniform(0, np.pi, ports)
    radius = rng.uniform(16, 40, ports)
    xy = np.vstack([[0, 0], np.c_[radius * np.cos(bearing), radius * np.sin(bearing)]])
    distance = np.maximum(np.linalg.norm(xy[:, None] - xy[None], axis=-1), 3.0)
    weather = np.array([1.12, 1.0, 0.95, 1.05])
    demand = rng.uniform(0.5, 1.8, ports) * rng.uniform(0.75, 1.25, (SEASONS, ports))
    margin = rng.uniform(4, 9, ports) + rng.normal(0, 0.7, (SEASONS, ports))
    return World(demand, margin, weather[:, None, None] * distance)


def observe(world, n, rng):
    """Draw n past outcomes for every season, port and leg."""
    ports = world.demand_mean.shape[1]
    s, t = world.demand_sigma, world.travel_sigma
    shape = (SEASONS, ports, n)
    demand = world.demand_mean[..., None] * rng.lognormal(-s * s / 2, s, shape)
    margin = rng.normal(world.margin_mean[..., None], world.margin_sd, shape)
    legs = world.leg_days[..., None] * rng.lognormal(-t * t / 2, t, (*world.leg_days.shape, n))
    return Sample(demand, margin, legs)


# ---------- one trip ----------


def trip_profit(demand, margin, days, load):
    """Profit in $ million for each simulated trip."""
    remaining = np.full(len(days), float(load))
    profit = -DAY_COST * days
    for stop in range(demand.shape[1]):
        sold = np.minimum(remaining, demand[:, stop])
        profit = profit + margin[:, stop] * sold
        remaining = remaining - sold
    return profit - UNSOLD_COST * remaining


@dataclass(frozen=True)
class Trip:
    route: tuple
    load: float
    profit: float  # expected
    late: float  # probability of missing the next quarter


def price_trips(source, season, routes, n, rng):
    """Best load for each route, with its expected profit and chance of being late."""
    trips = []
    for route in routes:
        demand, margin, days = source.draw(season, route, n, rng)
        means = [trip_profit(demand, margin, days, load).mean() for load in LOADS]
        best = int(np.argmax(means))
        late = float((days > QUARTER_DAYS).mean())
        trips.append(Trip(route, float(LOADS[best]), float(means[best]), late))
    return trips


def reprice(source, season, trip, n, rng):
    """Same route and load, evaluated on another source."""
    demand, margin, days = source.draw(season, trip.route, n, rng)
    profit = trip_profit(demand, margin, days, trip.load).mean()
    return Trip(trip.route, trip.load, float(profit), float((days > QUARTER_DAYS).mean()))


# ---------- choosing trips for a quarter ----------


def pick_greedy(trips, ships, late_price=0.0):
    """Highest score first, skipping ports already served."""
    chosen, used = [], set()
    for trip in sorted(trips, key=lambda t: t.profit - late_price * t.late, reverse=True):
        if len(chosen) == ships or trip.profit - late_price * trip.late <= 0:
            break
        if used.isdisjoint(trip.route):
            chosen.append(trip)
            used.update(trip.route)
    return tuple(chosen)


def pick_greedy_by_port(trips, ships, charges=np.linspace(0, 1, 11)):
    """Greedy, but each trip pays for the ports it uses up.

    A port costs `charge` times the profit of serving it alone. The best of
    several charges is kept, judged on the planner's own estimates. Added after
    the held-out run as a tougher baseline (see scripts/posthoc.py).
    """
    alone = {t.route[0]: max(t.profit, 0.0) for t in trips if len(t.route) == 1}
    plans = []
    for charge in charges:
        chosen, used = [], set()
        ranked = sorted(trips, key=lambda t: t.profit - charge * sum(alone[p] for p in t.route), reverse=True)
        for trip in ranked:
            if len(chosen) == ships:
                break
            if trip.profit > 0 and used.isdisjoint(trip.route):
                chosen.append(trip)
                used.update(trip.route)
        plans.append(tuple(chosen))
    return max(plans, key=lambda plan: sum(t.profit for t in plan))


def pick_exact(trips, ships, late_price=0.0):
    """Best set of trips that share no port, by integer programming."""
    if ships == 0:
        return ()
    score = np.array([t.profit - late_price * t.late for t in trips])
    ports = max(max(t.route) for t in trips)
    serves = np.array([[p in t.route for t in trips] for p in range(1, ports + 1)], dtype=float)
    limits = np.vstack([serves, np.ones(len(trips))])
    upper = np.r_[np.ones(ports), ships]
    solution = milp(
        -score,
        constraints=LinearConstraint(limits, -np.inf, upper),
        integrality=np.ones(len(trips)),
        bounds=Bounds(0, 1),
    )
    if not solution.success:
        raise RuntimeError(f"route selection failed: {solution.message}")
    return tuple(t for t, x in zip(trips, solution.x) if x > 0.5)


# ---------- quarters linked by late ships ----------


def late_distribution(trips):
    """P(number of late ships = 0, 1, ..., SHIPS)."""
    dist = np.zeros(SHIPS + 1)
    dist[0] = 1.0
    for trip in trips:
        dist = dist * (1 - trip.late) + np.r_[0.0, dist[:-1]] * trip.late
    return dist


def plan_lookahead(trips_by_season, sweeps=5_000, tol=1e-6):
    """Dynamic program over (season, ships available).

    Candidate actions are the exact selections at several prices for lateness.
    The program then picks among them by total discounted value. Ships late
    this quarter sit out the next, so the next state is SHIPS minus late.
    """
    actions = {
        (s, k): list(dict.fromkeys(pick_exact(trips_by_season[s], k, c) for c in LATE_PRICES))
        for s in range(SEASONS)
        for k in range(SHIPS + 1)
    }
    reward = {key: np.array([sum(t.profit for t in a) for a in acts]) for key, acts in actions.items()}
    late = {key: np.array([late_distribution(a) for a in acts]) for key, acts in actions.items()}
    value = np.zeros((SEASONS, SHIPS + 1))
    for _ in range(sweeps):
        new = np.empty_like(value)
        for s, k in actions:
            follow = value[(s + 1) % SEASONS, ::-1]  # indexed by number late
            new[s, k] = (reward[s, k] + DISCOUNT * late[s, k] @ follow).max()
        change = np.abs(new - value).max()
        value = new
        if change < tol:
            break
    else:
        raise RuntimeError("value iteration did not converge")
    policy = {}
    for s, k in actions:
        follow = value[(s + 1) % SEASONS, ::-1]
        policy[s, k] = actions[s, k][int((reward[s, k] + DISCOUNT * late[s, k] @ follow).argmax())]
    return policy


def average_profit(policy, source, rng, priced, quarters=40, n=20_000):
    """Expected profit per quarter and share of trips late, starting with all ships.

    Trips are priced by simulation. The number of ships available then follows
    a Markov chain, which is computed exactly.

    `priced` is a dict that keeps each trip's value on this source. Pass the
    same one for every policy, so that policies sharing a trip share its value.
    """
    for (season, _), trips in policy.items():
        for trip in trips:
            key = (season, trip.route, trip.load)
            if key not in priced:
                priced[key] = reprice(source, season, trip, n, rng)
    available = np.zeros(SHIPS + 1)
    available[SHIPS] = 1.0
    profit = sailed = late = 0.0
    for quarter in range(quarters):
        season = quarter % SEASONS
        following = np.zeros(SHIPS + 1)
        for ships, weight in enumerate(available):
            if weight == 0:
                continue
            trips = [priced[season, t.route, t.load] for t in policy[season, ships]]
            dist = late_distribution(trips)
            profit += weight * sum(t.profit for t in trips)
            sailed += weight * len(trips)
            late += weight * sum(t.late for t in trips)
            following += weight * dist[::-1]
        available = following
    return profit / quarters, late / max(sailed, 1e-12)


# ---------- experiment ----------


def run_world(seed, history=30, n_plan=2_000):
    """Plan from a sample, then score on that sample and on the truth."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    world = make_world(streams[0])
    sample = observe(world, history, streams[1])
    ports = range(1, world.demand_mean.shape[1] + 1)
    single = [(p,) for p in ports]
    routes = single + list(permutations(ports, 2))

    trips = [price_trips(sample, s, routes, n_plan, streams[2]) for s in range(SEASONS)]
    states = [(s, k) for s in range(SEASONS) for k in range(SHIPS + 1)]
    policies = {
        "one_stop_greedy": {(s, k): pick_greedy(trips[s][: len(single)], k) for s, k in states},
        "two_stop_greedy": {(s, k): pick_greedy(trips[s], k) for s, k in states},
        "two_stop_exact": {(s, k): pick_exact(trips[s], k) for s, k in states},
        "lookahead": plan_lookahead(trips),
    }
    result = {}
    on_sample, on_truth = {}, {}
    for name, policy in policies.items():
        planned, _ = average_profit(policy, sample, streams[3], on_sample)
        actual, late = average_profit(policy, world, streams[4], on_truth)
        result[name] = {"planned": planned, "test": actual, "late_share": late}
    # Upper reference: the same look-ahead planner given the true distributions.
    truth_rng = np.random.default_rng([seed, 99])
    true_trips = [price_trips(world, s, routes, n_plan, truth_rng) for s in range(SEASONS)]
    actual, late = average_profit(plan_lookahead(true_trips), world, streams[4], on_truth)
    result["true_distributions"] = {"planned": None, "test": actual, "late_share": late}
    return result
