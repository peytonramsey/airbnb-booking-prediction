# Data

No data is committed to this repository. The files are large, were provided for a course
competition, and contain host names and profile text.

| File | Used by | Source |
|---|---|---|
| `raw/airbnb-project-msba-kaggle-train.csv` | Part I notebooks, `scripts/part1_summary.py` | Course Kaggle competition, built from Inside Airbnb US listings (374,796 listing-months, 25,533 listings, 95 columns) |
| `raw/airbnb-project-msba-kaggle-test.csv` | Part I notebooks | Same competition, test set (no labels) |
| `raw/airbnb-project-paris-sampled-Popincourt.csv` | Part II notebooks | Inside Airbnb Paris panel, Popincourt only (93,578 listing-months, 2015-2024). **No longer available**: Part II results are taken from `docs/popincourt-final-report.html`. |
| `processed/train_clean_for_r.csv` | `09-causal-discovery.qmd` | Written by `08-catboost-final-model.qmd` |

Public Inside Airbnb snapshots are available at <https://insideairbnb.com/get-the-data/>.

To use data stored elsewhere, set `AIRBNB_DATA_DIR` for the Python scripts, or symlink the
files into `data/raw/`.
