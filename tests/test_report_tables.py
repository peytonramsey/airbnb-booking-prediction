"""Check that the README's headline Popincourt numbers match the source tables."""

from pathlib import Path

import pandas as pd
import pytest

TABLES = Path(__file__).resolve().parents[1] / "reports" / "tables"


def pct(s: str) -> float:
    return float(s.rstrip("%")) / 100


def test_six_x_gap():
    t = pd.read_csv(TABLES / "popincourt_host_type_by_price_tier.csv")
    rate = {
        (h, p): pct(r)
        for h, p, r in zip(t["Host Type"], t["Price Tier"], t["Avg Booking Rate"], strict=True)
    }
    best, worst = rate[("Casual", "Budget")], rate[("Commercial", "Premium")]
    assert best == pytest.approx(0.591)
    assert worst == pytest.approx(0.095)
    assert best / worst > 6


def test_casual_beats_commercial_in_every_price_tier():
    t = pd.read_csv(TABLES / "popincourt_host_type_by_price_tier.csv")
    t["rate"] = t["Avg Booking Rate"].map(pct)
    grid = t.pivot(index="Host Type", columns="Price Tier", values="rate")
    assert (grid.loc["Casual"] > grid.loc["Commercial"]).all()


def test_model_metrics():
    t = pd.read_csv(TABLES / "popincourt_model_metrics.csv").set_index("Metric")["Value"]
    assert t["Holdout ROC AUC"] == pytest.approx(0.96631)
    assert t["Optimal threshold (max F1)"] == pytest.approx(0.54)


def test_part1_overview():
    t = pd.read_csv(TABLES / "part1_overview.csv").set_index("metric")["value"]
    assert t["rows (listing-months)"] == 374_796
    assert t["unique listings"] == 25_533
