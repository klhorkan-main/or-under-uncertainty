"""Turn results/*.json into results/summary.json and the figures.

python scripts/report.py          # held-out results
python scripts/report.py --dev    # development results, written to results/dev/
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orlab import ordering  # noqa: E402
from orlab.stats import summarize  # noqa: E402

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#c2c2c2"

STAFFING_LABELS = {
    "constant": "Constant level",
    "calendar": "Calendar forecast + margin",
    "adaptive": "Adaptive forecast + margin",
    "oracle": "Knows the true rate",
}
FLEET_LABELS = {
    "one_stop_greedy": "One stop, greedy",
    "two_stop_greedy": "Two stops, greedy",
    "two_stop_exact": "Two stops, exact",
    "lookahead": "Two stops, look-ahead",
    "true_distributions": "Look-ahead, true distributions",
}


def load(folder, study):
    return json.loads((folder / f"{study}.json").read_text())["worlds"]


def column(worlds, *path):
    values = []
    for world in worlds:
        for key in path:
            world = world[key]
        values.append(world)
    return np.array(values, dtype=float)


def percent_change(new, old):
    return 100 * (new / old - 1)


def summarize_all(folder):
    staffing, orders, fleet = (load(folder, s) for s in ("staffing", "ordering", "fleet"))
    names = list(STAFFING_LABELS)
    cost = {n: column(staffing, n, "test") for n in ["calendar_no_margin", *names]}
    rules = [n for n in orders[0] if n != "sweep"]
    chain = {n: column(orders, n, "test", "chain") for n in rules}
    fleet_profit = {n: column(fleet, n, "test") for n in FLEET_LABELS}
    own, whole = "smooth_retailer_fractile", "smooth_chain_fractile"

    return {
        "main": {
            "staffing_adaptive_vs_calendar_pct": summarize(
                percent_change(cost["adaptive"], cost["calendar"])
            ),
            "ordering_chain_profit_pct": summarize(percent_change(chain[whole], chain[own])),
            "ordering_retailer_profit_pct": summarize(
                percent_change(
                    column(orders, whole, "test", "retailers"),
                    column(orders, own, "test", "retailers"),
                )
            ),
            "fleet_lookahead_vs_exact_pct": summarize(
                percent_change(fleet_profit["lookahead"], fleet_profit["two_stop_exact"])
            ),
        },
        "descriptive": {
            "staffing_cost_per_day": {n: float(v.mean()) for n, v in cost.items()},
            "staffing_test_over_validation_pct": {
                n: summarize(percent_change(cost[n], column(staffing, n, "validation")))
                for n in names
            },
            "staffing_settings": {n: np.unique(column(staffing, n, "setting")).tolist()
                                  for n in names if n != "constant"},
            "staffing_adaptive_vs_oracle_pct": summarize(
                percent_change(cost["adaptive"], cost["oracle"])
            ),
            "ordering_profit_per_day": {
                n: {t: float(column(orders, n, "test", t).mean()) for t in orders[0][n]["test"]}
                for n in rules
            },
            "ordering_smooth_vs_seasonal_pct": summarize(
                percent_change(chain[whole], chain["seasonal_chain_fractile"])
            ),
            "ordering_tuned_vs_theory_pct": summarize(percent_change(chain["tuned"], chain[whole])),
            "ordering_tuned_fractiles": {
                str(f): sum(w["tuned"]["setting"]["fractile"] == f for w in orders)
                for f in ordering.FRACTILES
            },
            "fleet_profit_per_quarter": {n: float(v.mean()) for n, v in fleet_profit.items()},
            "fleet_late_share": {n: float(column(fleet, n, "late_share").mean()) for n in FLEET_LABELS},
            "fleet_exact_vs_greedy_pct": summarize(
                percent_change(fleet_profit["two_stop_exact"], fleet_profit["two_stop_greedy"])
            ),
            "fleet_two_stops_vs_one_pct": summarize(
                percent_change(fleet_profit["two_stop_greedy"], fleet_profit["one_stop_greedy"])
            ),
            "fleet_planned_over_actual_pct": {
                n: summarize(percent_change(column(fleet, n, "planned"), fleet_profit[n]))
                for n in FLEET_LABELS if n != "true_distributions"
            },
        },
    }


# ---------- figures ----------


def new_axes(height, title, subtitle):
    fig, ax = plt.subplots(figsize=(8, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    fig.text(0.02, 0.97, title, fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.97 - 0.27 / height, subtitle, fontsize=10, color=MUTED, va="top")
    return fig, ax


def bars(path, values, labels, highlight, title, subtitle, fmt):
    height = 1.3 + 0.42 * len(labels)
    fig, ax = new_axes(height, title, subtitle)
    names = list(labels)[::-1]
    data = [values[n] for n in names]
    ax.barh(range(len(names)), data, height=0.55, color=[BLUE if n == highlight else GRAY for n in names])
    for row, value in enumerate(data):
        ax.text(value + max(data) * 0.01, row, fmt.format(value), va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xticks([])
    ax.set_xlim(0, max(data) * 1.1)
    fig.subplots_adjust(left=0.30, right=0.97, top=1 - 0.75 / height, bottom=0.04)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def ordering_figure(path, worlds, title):
    fractiles = np.array(ordering.FRACTILES)
    base = list(fractiles).index(ordering.RETAILER_FRACTILE)
    sweep = {
        tier: np.array([[point["test"][tier] for point in w["sweep"]] for w in worlds]).mean(axis=0)
        for tier in ("chain", "distributors", "plants", "retailers")
    }
    sweep["suppliers"] = sweep["distributors"] + sweep["plants"]
    fig, ax = new_axes(4.4, title, "Change in average daily profit against ordering the retailer's own fractile (0.5)")
    ends = {"suppliers": ("Distributors + plants", AQUA), "chain": ("Whole chain", BLUE), "retailers": ("Retailers", ORANGE)}
    for tier, (label, color) in ends.items():
        change = sweep[tier] - sweep[tier][base]
        ax.plot(fractiles, change, color=color, lw=2, marker="o", ms=5, mec=SURFACE, mew=1)
        ax.text(fractiles[-1] + 0.012, change[-1], label, color=INK, va="center", fontsize=10)
    ax.axhline(0, color=MUTED, lw=0.8)
    for x, label in ((ordering.RETAILER_FRACTILE, "Retailer's\nfractile"), (ordering.CHAIN_FRACTILE, "Chain's\nfractile")):
        ax.axvline(x, color=GRAY, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.annotate(label, (x, 0.0), xycoords=("data", "axes fraction"), xytext=(-5, 6),
                    textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+,.0f}".replace("-", "−") if v else "0")
    ax.set_xlabel("Quantile of demand ordered", color=MUTED, fontsize=10)
    ax.set_xlim(0.39, 0.985)
    fig.subplots_adjust(left=0.09, right=0.80, top=0.83, bottom=0.12)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    dev = "--dev" in sys.argv[1:]
    folder = ROOT / "results" / ("dev" if dev else "")
    figures = folder if dev else ROOT / "figures"
    summary = summarize_all(folder)
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = summary["descriptive"]
    bars(figures / "staffing.png", text["staffing_cost_per_day"], STAFFING_LABELS, "adaptive",
         "Staffing: cost per day", "Servers plus waiting, average over held-out days", "{:,.0f}")
    ordering_figure(figures / "ordering.png", load(folder, "ordering"),
                    "Ordering: retailers pay for the stock the chain wants")
    bars(figures / "fleet.png", text["fleet_profit_per_quarter"], FLEET_LABELS, "lookahead",
         "Fleet: profit per quarter", "$ million, scored on the true distributions", "{:.1f}")
    for name, row in summary["main"].items():
        print(f"{name:40s} {row['mean']:+7.2f}%  [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
              f"  positive in {row['share_positive']:.0%} of {row['worlds']}")


if __name__ == "__main__":
    main()
