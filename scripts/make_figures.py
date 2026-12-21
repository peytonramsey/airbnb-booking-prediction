"""Build the README figures from the CSVs in reports/tables/.

Needs no raw data, so it runs in CI. Part I tables come from
scripts/part1_summary.py; Popincourt tables come from
scripts/extract_report_tables.py (values copied from the final report).

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from airbnb_booking.plotting import ACCENT, NEUTRAL, TEXT, TEXT_MUTED, apply_style, save

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"

BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#8fbdf0", ACCENT, "#0d4a8f"])


def pct(s: pd.Series) -> pd.Series:
    """Convert strings like '59.1%' to floats like 0.591."""
    return s.str.rstrip("%").astype(float) / 100


def fig_host_price_heatmap() -> None:
    """Hero: Popincourt booking rate for each host type x price tier cell."""
    t = pd.read_csv(TABLES / "popincourt_host_type_by_price_tier.csv")
    t["rate"] = pct(t["Avg Booking Rate"])
    hosts = ["Casual", "Semi-pro", "Commercial"]
    tiers = ["Budget", "Mid", "Premium"]
    grid = t.pivot(index="Host Type", columns="Price Tier", values="rate").loc[hosts, tiers]
    n = t.pivot(index="Host Type", columns="Price Tier", values="N").loc[hosts, tiers]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.imshow(grid.values, cmap=BLUES, vmin=0, vmax=0.65, aspect="auto")
    for i in range(len(hosts)):
        for j in range(len(tiers)):
            v = grid.iat[i, j]
            color = "white" if v > 0.4 else TEXT
            ax.text(
                j,
                i - 0.08,
                f"{v:.1%}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=color,
            )
            ax.text(
                j,
                i + 0.22,
                f"n = {n.iat[i, j]:,}",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
    ax.set_xticks(range(len(tiers)), [f"{x} price" for x in tiers])
    ax.set_yticks(range(len(hosts)), [f"{h} host" for h in hosts])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    best, worst = grid.values.max(), grid.values.min()
    ax.set_title(
        f"Popincourt: casual budget listings book {best / worst:.1f}x more than commercial premium"
    )
    fig.text(
        0.01,
        -0.04,
        "Share of listing-months with high_booking = 1; n = listing-months per "
        "cell. Price tiers are thirds of the Popincourt price distribution.\nSource: "
        "Popincourt final report (docs/popincourt-final-report.html).",
        color=TEXT_MUTED,
        fontsize=9,
    )
    save(fig, "popincourt_host_type_by_price_tier")


def _bars(ax, labels, values, colors) -> None:
    x = np.arange(len(labels))
    ax.bar(x, values, width=0.6, color=colors)
    for xi, v in zip(x, values, strict=True):
        ax.text(xi, v + 0.01, f"{v:.1%}", ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)


def fig_part1_price_tier() -> None:
    """US booking rate by nightly price tier."""
    t = pd.read_csv(TABLES / "part1_booking_by_price_tier.csv")
    edges = {"budget": "< $50", "mid": "$50-99", "premium": "$100-199", "luxury": "$200+"}
    labels = [
        f"{tier.title()}\n{edges[tier]}\nn={n:,}" for tier, n in zip(t.price_tier, t.n, strict=True)
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _bars(ax, labels, t.booking_rate, [ACCENT] * len(t))
    ax.set_ylim(0, t.booking_rate.max() * 1.25)
    ax.set_ylabel("High-booking rate")
    ax.set_title("US: booking rate falls steadily as nightly price rises")
    save(fig, "part1_booking_by_price_tier")


def fig_part1_response_tier() -> None:
    """US booking rate by host response tier, with missing shown separately."""
    t = pd.read_csv(TABLES / "part1_booking_by_response_tier.csv")
    names = {
        "perfect": "100%",
        "near_perfect": "90-99%",
        "underperforming": "< 90%",
        "missing": "Missing",
    }
    labels = [f"{names[k]}\nn={n:,}" for k, n in zip(t.host_response_tier, t.n, strict=True)]
    colors = [ACCENT if k == "missing" else NEUTRAL for k in t.host_response_tier]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _bars(ax, labels, t.booking_rate, colors)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Host response rate")
    ax.set_ylabel("High-booking rate")
    ax.set_title("US: a missing response rate is the strongest raw signal")
    fig.text(
        0.01,
        -0.09,
        "The models keep this as a separate missing-value flag; the Popincourt "
        "report treats the same signal as a data artifact, not a lever.",
        color=TEXT_MUTED,
        fontsize=9,
    )
    save(fig, "part1_booking_by_response_tier")


def fig_popincourt_shap() -> None:
    """Mean |SHAP| for the features listed in the Popincourt report."""
    t = pd.read_csv(TABLES / "popincourt_shap_ranking.csv")
    t = t.iloc[::-1]
    actionable = t["Investor-Actionable?"].str.startswith("Yes")
    labels = [f"#{r}  {f}" for r, f in zip(t.Rank, t.Feature, strict=True)]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        labels, t["Mean |SHAP|"], height=0.6, color=[ACCENT if a else NEUTRAL for a in actionable]
    )
    for i, v in enumerate(t["Mean |SHAP|"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, t["Mean |SHAP|"].max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP| on the holdout set")
    ax.set_title("Popincourt model: what drives predicted booking")
    fig.text(
        0.01,
        -0.03,
        "Blue: investor-actionable. Gray: data or time artifacts and weak "
        "signals. Ranks as reported; features not listed in the report are omitted.",
        color=TEXT_MUTED,
        fontsize=9,
    )
    save(fig, "popincourt_shap_ranking")


def main() -> None:
    """Build every figure."""
    apply_style()
    fig_host_price_heatmap()
    fig_part1_price_tier()
    fig_part1_response_tier()
    fig_popincourt_shap()
    print("Wrote figures to reports/figures/")


if __name__ == "__main__":
    main()
