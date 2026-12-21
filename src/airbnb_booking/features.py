"""Reusable feature logic from the modeling notebooks.

Each function reproduces a definition used in
``notebooks/part1-us-national/08-catboost-final-model.qmd`` or
``notebooks/part2-popincourt/04-catboost-shap.qmd`` so it can be tested in isolation.
"""

from __future__ import annotations

import math

import polars as pl

#: Strings the raw CSVs use for "missing".
NULL_MARKERS: list[str] = ["", "NA", "N/A", "n/a", "-"]

#: Gentrification anchors in Popincourt, Paris (latitude, longitude).
OBERKAMPF: tuple[float, float] = (48.8667, 2.3667)
BASTILLE: tuple[float, float] = (48.8533, 2.3692)
ROQUETTE: tuple[float, float] = (48.8567, 2.3790)

#: Bayesian shrinkage strength for neighbourhood median price.
SHRINKAGE_LAMBDA: int = 30


def parse_price(col: str = "price") -> pl.Expr:
    """Turn a price string such as ``"$1,250.00"`` into a float."""
    return pl.col(col).str.replace_all(r"[\$,]", "").cast(pl.Float64)


def parse_percent(col: str) -> pl.Expr:
    """Turn a percentage string such as ``"95%"`` into a float (95.0)."""
    return pl.col(col).str.replace("%", "", literal=True).cast(pl.Float64)


def price_tier(price: pl.Expr) -> pl.Expr:
    """Bucket nightly price: budget < $50, mid < $100, premium < $200, else luxury."""
    return (
        pl.when(price < 50)
        .then(pl.lit("budget"))
        .when(price < 100)
        .then(pl.lit("mid"))
        .when(price < 200)
        .then(pl.lit("premium"))
        .otherwise(pl.lit("luxury"))
    )


def host_response_tier(rate: pl.Expr) -> pl.Expr:
    """Bucket response rate (0-100): perfect >= 100, near_perfect >= 90, else underperforming."""
    return (
        pl.when(rate >= 100)
        .then(pl.lit("perfect"))
        .when(rate >= 90)
        .then(pl.lit("near_perfect"))
        .otherwise(pl.lit("underperforming"))
    )


def host_type(listings_count: pl.Expr) -> pl.Expr:
    """Classify hosts by scale: casual (1 listing), semi-pro (2-5), commercial (6+)."""
    return (
        pl.when(listings_count == 1)
        .then(pl.lit("casual"))
        .when((listings_count >= 2) & (listings_count <= 5))
        .then(pl.lit("semi-pro"))
        .when(listings_count > 5)
        .then(pl.lit("commercial"))
        .otherwise(None)
    )


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two (lat, lon) points."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def shrunk_median(
    n: float, raw_median: float, global_median: float, lam: float = SHRINKAGE_LAMBDA
) -> float:
    """Pull a small-sample neighbourhood median toward the global median.

    ``(n * raw_median + lam * global_median) / (n + lam)``: with few listings the
    estimate stays near the global median; with many it approaches the raw median.
    """
    return (n * raw_median + lam * global_median) / (n + lam)
