"""Descriptive summary tables for Part I from the Kaggle training data.

No model is fit. Reads data/raw/airbnb-project-msba-kaggle-train.csv (not in the
repo; see data/README.md) and writes small CSVs to reports/tables/.

Usage:
    python scripts/part1_summary.py
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from airbnb_booking.features import (
    NULL_MARKERS,
    host_response_tier,
    parse_percent,
    parse_price,
    price_tier,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("AIRBNB_DATA_DIR", ROOT / "data" / "raw"))
TRAIN = DATA_DIR / "airbnb-project-msba-kaggle-train.csv"
OUT_DIR = ROOT / "reports" / "tables"

TIER_ORDER = ["budget", "mid", "premium", "luxury"]
RESPONSE_ORDER = ["perfect", "near_perfect", "underperforming", "missing"]


def booking_rate_by(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Share of rows with high_booking = 1, plus row count, for each level of ``col``."""
    return (
        df.group_by(col)
        .agg(
            pl.col("high_booking").mean().alias("booking_rate"),
            pl.len().alias("n"),
        )
        .sort(col)
    )


def main() -> None:
    """Compute the Part I summary tables."""
    df = (
        pl.scan_csv(TRAIN, null_values=NULL_MARKERS, infer_schema_length=0)
        .select("high_booking", "price", "room_type", "host_response_rate", "listing_url")
        .with_columns(
            pl.col("high_booking").cast(pl.Int32),
            parse_price("price").alias("price"),
            parse_percent("host_response_rate").alias("host_response_rate"),
        )
        .collect()
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    overview = pl.DataFrame(
        {
            "metric": ["rows (listing-months)", "unique listings", "high_booking rate"],
            "value": [
                float(v)
                for v in [
                    df.height,
                    df["listing_url"].n_unique(),
                    round(df["high_booking"].mean(), 4),
                ]
            ],
        }
    )
    overview.write_csv(OUT_DIR / "part1_overview.csv")

    priced = df.filter(pl.col("price") > 0).with_columns(
        price_tier(pl.col("price")).alias("price_tier")
    )
    by_tier = booking_rate_by(priced, "price_tier")
    by_tier = by_tier.sort(pl.col("price_tier").replace_strict(TIER_ORDER, range(4)))
    by_tier.write_csv(OUT_DIR / "part1_booking_by_price_tier.csv")

    booking_rate_by(df.drop_nulls("room_type"), "room_type").sort("n", descending=True).write_csv(
        OUT_DIR / "part1_booking_by_room_type.csv"
    )

    resp = df.with_columns(
        pl.when(pl.col("host_response_rate").is_null())
        .then(pl.lit("missing"))
        .otherwise(host_response_tier(pl.col("host_response_rate")))
        .alias("host_response_tier")
    )
    by_resp = booking_rate_by(resp, "host_response_tier")
    by_resp = by_resp.sort(pl.col("host_response_tier").replace_strict(RESPONSE_ORDER, range(4)))
    by_resp.write_csv(OUT_DIR / "part1_booking_by_response_tier.csv")

    print(overview)
    print(by_tier)
    print(by_resp)


if __name__ == "__main__":
    main()
