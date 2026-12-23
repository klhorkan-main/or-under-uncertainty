"""Run one study, or all of them, across independent synthetic worlds.

python scripts/run.py staffing          # held-out seeds, writes results/staffing.json
python scripts/run.py all --dev         # development seeds, writes results/dev/
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orlab import fleet, ordering, staffing  # noqa: E402

STUDIES = {"staffing": staffing.run_world, "ordering": ordering.run_world, "fleet": fleet.run_world}
WORLDS = {"staffing": 40, "ordering": 200, "fleet": 40}
DEV_SEEDS = range(8)
FIRST_HELD_OUT_SEED = 1000  # fixed in PROTOCOL.md


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("study", choices=[*STUDIES, "all"])
    parser.add_argument("--dev", action="store_true", help="use the development seeds")
    args = parser.parse_args()

    out = ROOT / "results" / ("dev" if args.dev else "")
    out.mkdir(parents=True, exist_ok=True)
    for name in STUDIES if args.study == "all" else [args.study]:
        first = FIRST_HELD_OUT_SEED
        seeds = list(DEV_SEEDS if args.dev else range(first, first + WORLDS[name]))
        start = time.time()
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
            worlds = list(pool.map(STUDIES[name], seeds))
        payload = {"study": name, "seeds": [seeds[0], seeds[-1]], "worlds": worlds}
        (out / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
        print(f"{name}: {len(seeds)} worlds in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
