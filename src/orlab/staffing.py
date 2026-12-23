"""Server staffing for a queue whose arrival rate changes through the day.

At the start of each hour the planner sets the number of servers for each
quarter hour. Jobs arrive at random, wait in one line and take an exponential
service time. The planner pays for servers and for time spent waiting.
"""

from dataclasses import dataclass

import numpy as np

HOURS = 24
SLOTS = 4  # staffing changes per hour
STEPS = 60  # simulation steps per slot (15 seconds each)
DT = 1.0 / (SLOTS * STEPS)  # hours

MEAN_SERVICE = 0.1  # hours
SERVER_COST = 2.0  # per server-hour
WAIT_COST = 10.0  # per job-hour in line
BETAS = np.round(np.arange(0.0, 12.01, 0.25), 2)


@dataclass(frozen=True)
class World:
    """The truth, which no policy except the oracle sees."""

    profile: np.ndarray  # (7, 24) mean jobs per hour
    day_shape: float  # gamma shape of the day's busyness
    hour_sigma: float  # lognormal noise added to each hour


@dataclass(frozen=True)
class Days:
    weekday: np.ndarray  # (days,)
    rate: np.ndarray  # (days, 24) realized jobs-per-hour rate
    arrivals: np.ndarray  # (days, 24 * SLOTS * STEPS) counts per step

    @property
    def counts(self):
        """Arrivals per hour, which is all a planner observes."""
        return self.arrivals.reshape(len(self.weekday), HOURS, -1).sum(axis=2)


def make_world(rng):
    hours = np.arange(HOURS)
    peak = rng.uniform(13, 17)
    shape = 0.15 + np.exp(-0.5 * ((hours - peak) / rng.uniform(3, 4.5)) ** 2)
    shape += rng.uniform(0.2, 0.6) * np.exp(-0.5 * ((hours - 9.5) / 1.5) ** 2)
    weekday = np.array([1, 1, 1, 1, 1, 0.6, 0.5]) * rng.uniform(0.9, 1.1, 7)
    profile = rng.uniform(150, 300) * weekday[:, None] * shape
    return World(profile, day_shape=rng.uniform(12, 40), hour_sigma=0.1)


def sample_days(world, n_days, rng, first_weekday=0):
    weekday = (first_weekday + np.arange(n_days)) % 7
    busy = rng.gamma(world.day_shape, 1 / world.day_shape, n_days)
    noise = np.exp(rng.normal(-world.hour_sigma**2 / 2, world.hour_sigma, (n_days, HOURS)))
    rate = world.profile[weekday] * busy[:, None] * noise
    arrivals = rng.poisson(np.repeat(rate, SLOTS * STEPS, axis=1) * DT)
    return Days(weekday, rate, arrivals)


# ---------- forecasts ----------


@dataclass(frozen=True)
class Forecast:
    """Expected jobs in service by slot, and the spread a safety margin covers."""

    load: np.ndarray  # (days, 24, SLOTS)
    spread: np.ndarray  # (days, 24, SLOTS)


def _load_within_hour(start, rate):
    """Mean busy servers in each slot if capacity were unlimited.

    The load follows m' = rate - m / MEAN_SERVICE, so it lags the arrival rate.
    Returns the slot averages and the load at the end of the hour.
    """
    target = rate * MEAN_SERVICE
    edges = np.arange(SLOTS + 1) / SLOTS
    decay = np.exp(-edges / MEAN_SERVICE)
    gap = (start - target)[..., None]
    area = MEAN_SERVICE * (decay[:-1] - decay[1:]) * SLOTS
    return target[..., None] + gap * area, target + gap[..., 0] * decay[-1]


def offered_load(rate, believed=None):
    """Load by slot from hourly rates (days, 24).

    `believed` is what the planner expects for each hour when it starts. The
    load carried into that hour comes from `rate`.
    """
    believed = rate if believed is None else believed
    state = np.zeros(len(rate))
    load = np.empty((len(rate), HOURS, SLOTS))
    for hour in range(HOURS):
        load[:, hour], _ = _load_within_hour(state, believed[:, hour])
        _, state = _load_within_hour(state, rate[:, hour])
    return load


def fit_profile(history):
    """Average arrivals by weekday and hour."""
    return np.stack([history.counts[history.weekday == d].mean(axis=0) for d in range(7)])


def fit_day_shape(history, profile):
    """Moment estimate of the gamma shape of day-to-day busyness."""
    total = history.counts.sum(axis=1)
    mean = profile[history.weekday].sum(axis=1)
    # Seven weekday means were fitted on the same days.
    correction = len(total) / (len(total) - 7)
    excess = ((total - mean) ** 2).sum() * correction - mean.sum()
    return float(np.clip((mean**2).sum() / max(excess, 1e-9), 1.0, 1e4))


def calendar_forecast(profile, day_shape, days):
    """Weekday-and-hour averages, with a spread that allows for busy days."""
    load = offered_load(profile[days.weekday])
    return Forecast(load, np.sqrt(load + load**2 / day_shape))


def adaptive_forecast(profile, day_shape, days):
    """Rescale the calendar forecast by how busy today has been so far.

    Busyness has a gamma prior with mean one, so after observing `seen` jobs
    where `expected` were forecast its posterior is gamma as well.
    """
    base = profile[days.weekday]
    counts = days.counts
    seen = np.cumsum(counts, axis=1) - counts  # hours already finished
    expected = np.cumsum(base, axis=1) - base
    shape, scale = day_shape + seen, day_shape + expected
    believed = base * shape / scale
    load = offered_load(counts.astype(float), believed)
    return Forecast(load, np.sqrt(load + load**2 / shape[..., None]))


def oracle_forecast(days):
    """Knows each hour's true arrival rate, but not the individual jobs."""
    load = offered_load(days.rate)
    return Forecast(load, np.sqrt(load))


def staff(forecast, beta):
    """Square-root staffing: expected load plus `beta` spreads."""
    return np.maximum(1, np.ceil(forecast.load + beta * forecast.spread)).astype(int)


# ---------- simulation ----------


def simulate(arrivals, servers, rng):
    """Cost per day. Each day starts empty.

    arrivals: (days, steps). servers: (..., days, 24, SLOTS), where leading
    axes are alternative plans facing the same arrivals.

    Service is exponential, so the number of jobs in the system is all the
    state needed, and removing a server mid-job loses no information.
    """
    plans = servers.reshape(*servers.shape[:-2], -1)
    finish = DT / MEAN_SERVICE  # keeps the mean service time exact in discrete steps
    in_system = np.zeros(plans.shape[:-1], dtype=np.int64)
    cost = np.zeros(plans.shape[:-1])
    for step in range(arrivals.shape[1]):
        k = plans[..., step // STEPS]
        in_system = in_system + arrivals[:, step]
        busy = np.minimum(in_system, k)
        cost += (SERVER_COST * k + WAIT_COST * (in_system - busy)) * DT
        in_system = in_system - rng.binomial(busy, finish)
    return cost


# ---------- experiment ----------


def run_world(seed, n_fit=56, n_validate=28, n_test=84):
    """Fit on one block of days, tune on the next, score on the last."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    world = make_world(streams[0])
    fit = sample_days(world, n_fit, streams[1])
    validate = sample_days(world, n_validate, streams[2])
    test = sample_days(world, n_test, streams[3])

    profile = fit_profile(fit)
    shape = fit_day_shape(fit, profile)
    mean_load = profile.mean() * MEAN_SERVICE
    levels = np.arange(max(1, int(mean_load)), int(4 * mean_load) + 2)

    def candidates(days):
        """Every tunable setting of each policy, as (setting, plan) arrays."""
        n = len(days.weekday)
        flat = np.broadcast_to(levels[:, None, None, None], (len(levels), n, HOURS, SLOTS))
        plans = {"constant": (levels, flat)}
        forecasts = {
            "calendar": calendar_forecast(profile, shape, days),
            "adaptive": adaptive_forecast(profile, shape, days),
            "oracle": oracle_forecast(days),
        }
        for name, forecast in forecasts.items():
            plans[name] = (BETAS, np.stack([staff(forecast, b) for b in BETAS]))
        return plans

    tuning, scoring = candidates(validate), candidates(test)
    result = {}
    # No safety margin, nothing to tune.
    result["calendar_no_margin"] = {
        "setting": 0.0,
        "validation": None,
        "test": float(simulate(test.arrivals, scoring["calendar"][1][0], streams[5]).mean()),
    }
    for name, (settings, plans) in tuning.items():
        costs = simulate(validate.arrivals, plans, streams[4]).mean(axis=1)
        best = int(costs.argmin())
        chosen = scoring[name][1][best]
        result[name] = {
            "setting": float(settings[best]),
            "validation": float(costs[best]),
            "test": float(simulate(test.arrivals, chosen, streams[5]).mean()),
        }
    return result
