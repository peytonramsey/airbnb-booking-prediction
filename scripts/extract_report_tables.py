"""Save the tables in the rendered Popincourt report as CSV files.

The Popincourt dataset is no longer available, so the Part II numbers in the
README come from the report the analysis produced (docs/popincourt-final-report.html).
This script copies those tables out verbatim; nothing is recomputed.

Usage:
    python scripts/extract_report_tables.py
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "popincourt-final-report.html"
OUT_DIR = ROOT / "reports" / "tables"

# Order of the tables as they appear in the report.
NAMES = [
    "popincourt_research_questions",
    "popincourt_price_tier",
    "popincourt_host_segment",
    "popincourt_host_type_by_price_tier",
    "popincourt_entire_home_share",
    "popincourt_min30_share",
    "popincourt_min30_booking",
    "popincourt_model_metrics",
    "popincourt_shap_ranking",
    "popincourt_threshold_sweep",
]


def main() -> None:
    """Parse every <table> in the report and write one CSV per table."""
    tables = pd.read_html(StringIO(REPORT.read_text(encoding="utf-8")))
    if len(tables) != len(NAMES):
        raise SystemExit(f"Expected {len(NAMES)} tables in the report, found {len(tables)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in zip(NAMES, tables, strict=True):
        table.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"reports/tables/{name}.csv  ({len(table)} rows)")


if __name__ == "__main__":
    main()
