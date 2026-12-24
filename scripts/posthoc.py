"""A tougher greedy baseline for the fleet study, on the same 40 held-out worlds.

Added in December 2026, after the held-out results were known, so it is
descriptive and not part of PROTOCOL.md. Writes results/fleet_posthoc.json.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orlab import fleet as fl  # noqa: E402
from orlab.stats import summarize  # noqa: E402


def run_world(seed):
    """Same world, sample and trip estimates as fleet.run_world."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    world = fl.make_world(streams[0])
    sample = fl.observe(world, 30, streams[1])
    ports = range(1, world.demand_mean.shape[1] + 1)
    routes = [(p,) for p in ports] + list(permutations(ports, 2))
    trips = [fl.price_trips(sample, s, routes, 2_000, streams[2]) for s in range(fl.SEASONS)]
    pickers = {"greedy": fl.pick_greedy, "greedy_by_port": fl.pick_greedy_by_port, "exact": fl.pick_exact}
    priced, rng = {}, np.random.default_rng([seed, 5])
    return {
        name: fl.average_profit(
            {(s, k): pick(trips[s], k) for s in range(fl.SEASONS) for k in range(fl.SHIPS + 1)}, world, rng, priced
        )[0]
        for name, pick in pickers.items()
    }


def main():
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        worlds = list(pool.map(run_world, range(1000, 1040)))
    profit = {name: np.array([w[name] for w in worlds]) for name in worlds[0]}
    summary = {
        f"exact_vs_{name}_pct": summarize(100 * (profit["exact"] / profit[name] - 1))
        for name in ("greedy", "greedy_by_port")
    }
    out = {"note": "Added after the held-out run. Descriptive.", "summary": summary, "worlds": worlds}
    (ROOT / "results" / "fleet_posthoc.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
