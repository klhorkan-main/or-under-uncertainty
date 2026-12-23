"""Daily order quantities in a three-tier supply chain for a perishable good.

Plants supply distributors, which supply retailers. Before each month every
retailer commits to a daily quantity. Unsold units are lost. The question is
which quantile of demand to order: the one that is best for the retailer, or
the one that is best for the chain.
"""

from dataclasses import dataclass

import numpy as np

MONTHS = 12
DAYS = 30

RETAIL_PRICE = 12.0
WHOLESALE_PRICE = 6.0
PLANT_PRICE = 3.3
UNIT_COST = 1.5

RETAILER_FRACTILE = 1 - WHOLESALE_PRICE / RETAIL_PRICE  # 0.5
CHAIN_FRACTILE = 1 - UNIT_COST / RETAIL_PRICE  # 0.875
UPSTREAM_BUFFER = 0.05
FRACTILES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)


@dataclass(frozen=True)
class World:
    demand: np.ndarray  # (years, 12, 30, retailers)
    mean: np.ndarray  # (years, 12, retailers), true mean demand
    noise_shape: np.ndarray  # (retailers,), gamma shape of daily noise
    shelf: np.ndarray  # (retailers,), most a retailer can stock
    retail_shares: np.ndarray  # (years, 12, retailers, distributors)
    plant_shares: np.ndarray  # (years, 12, distributors, plants)


def make_world(rng, years=5, retailers=12, distributors=4, plants=2):
    base = rng.lognormal(np.log(100), 0.4, retailers)
    angle = 2 * np.pi * np.arange(MONTHS)[:, None] / MONTHS
    swing, peak = rng.uniform(0.1, 0.4, retailers), rng.uniform(0, 2 * np.pi, retailers)
    bumps = rng.normal(0, 0.05, (MONTHS, retailers))
    season = 1 + swing * np.cos(angle - peak) + bumps
    growth = np.exp(np.cumsum(rng.normal(0.01, 0.04, (years, retailers)), axis=0))
    mean = base * season * growth[:, None, :]
    shape = rng.uniform(8, 30, retailers)
    demand = mean[:, :, None, :] * rng.gamma(shape, 1 / shape, (years, MONTHS, DAYS, retailers))

    def shares(buyers, sellers):
        usual = rng.dirichlet(np.full(sellers, 3.0), buyers)
        return rng.gamma(200 * usual + 1e-3, 1.0, (years, MONTHS, buyers, sellers))

    retail, plant = shares(retailers, distributors), shares(distributors, plants)
    return World(
        demand=demand,
        mean=mean,
        noise_shape=shape,
        shelf=base * rng.uniform(1.3, 2.2, retailers),
        retail_shares=retail / retail.sum(axis=-1, keepdims=True),
        plant_shares=plant / plant.sum(axis=-1, keepdims=True),
    )


# ---------- order rules: past months (t, 30, retailers) -> quantity ----------


def pooled_mean(past, month):
    return past.mean(axis=(0, 1))


def seasonal_mean(past, month):
    return past[month::MONTHS].mean(axis=(0, 1))


def seasonal_quantile(past, month, fractile):
    """Quantile of the same calendar month in earlier years."""
    same = past[month::MONTHS]
    return np.quantile(same.reshape(-1, past.shape[-1]), fractile, axis=0)


def smooth_quantile(past, month, fractile):
    """Fit one yearly wave to the mean, then scale by a pooled noise quantile.

    Every past month informs the noise, not only the few that share the
    calendar month.
    """
    t = np.arange(len(past))

    def design(when):
        angle = 2 * np.pi * np.asarray(when) / MONTHS
        return np.stack([np.ones_like(angle), np.cos(angle), np.sin(angle)], axis=-1)

    coef, *_ = np.linalg.lstsq(design(t), past.mean(axis=1), rcond=None)
    fitted = np.maximum(design(t) @ coef, 1e-9)
    ratio = (past / fitted[:, None, :]).reshape(-1, past.shape[-1])
    return np.maximum(design(month) @ coef, 0) * np.quantile(ratio, fractile, axis=0)


# ---------- the chain ----------


def settle_month(order, demand, retail_shares, plant_shares, retail_guess, plant_guess):
    """Average profit per day by tier for one month.

    order: (retailers,). demand: (30, retailers). Distributors and plants stock
    what they expect to be asked for, from last year's sourcing shares, plus a
    small buffer. If they fall short, every buyer is cut by the same fraction.
    """
    asked_d = order @ retail_shares
    stock_d = (1 + UPSTREAM_BUFFER) * (order @ retail_guess)
    asked_p = stock_d @ plant_shares
    made_p = (1 + UPSTREAM_BUFFER) * (stock_d @ plant_guess)

    sent_p = np.minimum(asked_p, made_p)
    got_d = stock_d * (plant_shares @ (sent_p / np.maximum(asked_p, 1e-12)))
    sent_d = np.minimum(asked_d, got_d)
    got_r = order * (retail_shares @ (sent_d / np.maximum(asked_d, 1e-12)))
    sold = np.minimum(demand, got_r).sum(axis=1).mean()

    return {
        "retailers": RETAIL_PRICE * sold - WHOLESALE_PRICE * got_r.sum(),
        "distributors": WHOLESALE_PRICE * sent_d.sum() - PLANT_PRICE * got_d.sum(),
        "plants": PLANT_PRICE * sent_p.sum() - UNIT_COST * made_p.sum(),
        "chain": RETAIL_PRICE * sold - UNIT_COST * made_p.sum(),
    }


def score_year(world, year, rule):
    """Average daily profit by tier over a year, replanning every month."""
    months = world.demand.reshape(-1, DAYS, world.demand.shape[-1])
    r_shares = world.retail_shares.reshape(-1, *world.retail_shares.shape[2:])
    p_shares = world.plant_shares.reshape(-1, *world.plant_shares.shape[2:])
    totals = []
    for month in range(MONTHS):
        now = year * MONTHS + month
        order = np.clip(rule(months[:now], month), 0, world.shelf)
        totals.append(
            settle_month(
                order,
                months[now],
                r_shares[now],
                p_shares[now],
                r_shares[now - MONTHS : now].mean(axis=0),
                p_shares[now - MONTHS : now].mean(axis=0),
            )
        )
    return {tier: float(np.mean([m[tier] for m in totals])) for tier in totals[0]}


def oracle_rule(world, year):
    """Orders the chain's fractile of the true demand distribution."""
    from scipy.stats import gamma

    unit = gamma.ppf(CHAIN_FRACTILE, world.noise_shape, scale=1 / world.noise_shape)
    return lambda past, month: world.mean[year, month] * unit


def run_world(seed, validate_year=3, test_year=4):
    """Tune the fractile on one year and score on the next."""
    world = make_world(np.random.default_rng(seed))

    def at(rule, fractile):
        return lambda past, month: rule(past, month, fractile)

    fixed = {
        "pooled_mean": pooled_mean,
        "seasonal_mean": seasonal_mean,
        "seasonal_retailer_fractile": at(seasonal_quantile, RETAILER_FRACTILE),
        "seasonal_chain_fractile": at(seasonal_quantile, CHAIN_FRACTILE),
        "smooth_retailer_fractile": at(smooth_quantile, RETAILER_FRACTILE),
        "smooth_chain_fractile": at(smooth_quantile, CHAIN_FRACTILE),
        "oracle": oracle_rule(world, test_year),
    }
    result = {name: {"test": score_year(world, test_year, rule)} for name, rule in fixed.items()}

    # Tune the rule and the fractile together, by chain profit.
    grid = [(rule, f) for rule in (seasonal_quantile, smooth_quantile) for f in FRACTILES]
    scores = [score_year(world, validate_year, at(*choice))["chain"] for choice in grid]
    rule, fractile = grid[int(np.argmax(scores))]
    result["tuned"] = {
        "setting": {"rule": rule.__name__, "fractile": fractile},
        "validation": float(max(scores)),
        "test": score_year(world, test_year, at(rule, fractile)),
    }
    # Descriptive only: how each tier fares as the smooth rule's fractile rises.
    result["sweep"] = [
        {"fractile": f, "test": score_year(world, test_year, at(smooth_quantile, f))}
        for f in FRACTILES
    ]
    return result
