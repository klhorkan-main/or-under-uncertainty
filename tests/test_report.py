import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import report  # noqa: E402


def test_summary_matches_the_results_for_every_world():
    saved = json.loads((ROOT / "results" / "summary.json").read_text())["main"]
    worlds = {s: json.loads((ROOT / "results" / f"{s}.json").read_text())["worlds"] for s in ("staffing", "ordering", "fleet")}
    pairs = {
        "staffing_adaptive_vs_calendar_pct": [(w["adaptive"]["test"], w["calendar"]["test"]) for w in worlds["staffing"]],
        "ordering_chain_profit_pct": [
            (w["smooth_chain_fractile"]["test"]["chain"], w["smooth_retailer_fractile"]["test"]["chain"])
            for w in worlds["ordering"]
        ],
        "ordering_retailer_profit_pct": [
            (w["smooth_chain_fractile"]["test"]["retailers"], w["smooth_retailer_fractile"]["test"]["retailers"])
            for w in worlds["ordering"]
        ],
        "fleet_lookahead_vs_exact_pct": [(w["lookahead"]["test"], w["two_stop_exact"]["test"]) for w in worlds["fleet"]],
    }
    assert set(pairs) == set(saved)
    for name, values in pairs.items():
        new, old = np.array(values).T
        change = 100 * (new / old - 1)
        assert saved[name]["mean"] == pytest.approx(change.mean())
        assert saved[name]["median"] == pytest.approx(np.median(change))
        assert report.summarize_all(ROOT / "results")["main"][name]["mean"] == pytest.approx(change.mean())
