# Airbnb Booking Prediction and Market Study

**A first-place Kaggle classifier for US Airbnb booking success, reused to answer an investor question in Paris: does the professional "many premium listings" playbook work in a gentrifying neighbourhood? (It doesn't.)**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![R](https://img.shields.io/badge/R-tidymodels-276DC3)
![CatBoost](https://img.shields.io/badge/model-CatBoost-yellow)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![CI](https://github.com/peytonramsey/airbnb-booking-prediction/actions/workflows/ci.yml/badge.svg)

---

## Problem

An investment firm wants to build a portfolio of recently listed Airbnb properties that will achieve **high booking rates**, because listings with a strong booking history sell at a premium. The project has two parts:

- **Part I, US national model (prediction).** Given a listing's attributes, predict whether it reaches `high_booking`: a booking conversion rate above 5% in a given month. Scored by AUC in a class Kaggle competition.
- **Part II, Popincourt, Paris (explanation).** Reuse the framework in one gentrifying neighbourhood (the 11th arrondissement, around Oberkampf and Bastille) to explain *why* some listings book and others don't, and turn that into investor guidance.

Part II asks three questions:

1. Is **price** the main lever for booking success?
2. Does **host type** (casual, semi-pro, commercial) explain performance on its own, or is it just a proxy for pricing?
3. Does **location within the neighbourhood** create micro-markets worth paying for?

## Key results

![Popincourt booking rate by host type and price tier: casual budget listings book at 59.1%, commercial premium listings at 9.5%](reports/figures/popincourt_host_type_by_price_tier.png)

| | Result |
|---|---|
| **Kaggle competition** | Final private-leaderboard **AUC 0.8668, 1st place**, on ~375k US listing-months. |
| **Host type beats the playbook** | In Popincourt, casual hosts out-book commercial hosts **at every price tier**. The best cell (casual, budget: 59.1%) books **6.2x** the worst (commercial, premium: 9.5%). |
| **Price is the main lever** | Booking falls monotonically with price: **54.3%** for the cheapest third of listings vs **22.1%** for the most expensive third. |
| **Location is not a lever** | Spatial clusters inside Popincourt barely move booking (about 4 points between clusters; correlation **0.018**). |

## Data

| | Part I: US national | Part II: Popincourt, Paris |
|---|---|---|
| Source | Course Kaggle competition built from [Inside Airbnb](https://insideairbnb.com/) US listings | Inside Airbnb Paris panel, Popincourt only |
| Size | **374,796 listing-months** of **25,533 listings**, 95 columns | 93,578 listing-months, 2015-2024 (86,871 after removing zero prices and the top 1%) |
| Target | `high_booking` = 1 for 25.8% of rows | `high_booking` = 1 for 41.5% of rows |
| In this repo? | No (size, course data, host personal info). See [`data/README.md`](data/README.md). | No, and **the file is no longer available**; see below. |

Each listing appears in about 15 monthly snapshots, so rows are listing-months, not independent listings. Price fields arrive as strings (`"$1,250.00"`) and missing values use five different spellings; both are handled at load time.

**Reproducibility note.** The Popincourt CSV was lost after the project ended. Every Part II number in this README comes from the report the analysis produced ([`docs/popincourt-final-report.html`](docs/popincourt-final-report.html)). Its tables are extracted verbatim into [`reports/tables/`](reports/tables/) by a script, so each figure traces back to a file. The Part II notebooks are complete but cannot be re-run without the data.

**Ethics.** The raw data includes host names, profile text and photo URLs. None of it is committed. All analysis is at the listing or segment level, and no individual host is identified.

## Approach

```mermaid
flowchart TB
    subgraph P1[Part I: US national]
        A[Kaggle train/test CSVs] --> B[Clean: null markers, price strings,<br/>domain-informed imputation]
        B --> C[75+ features: pricing, host quality,<br/>regulatory, amenities, text completeness]
        C --> D[Per-fold TF-IDF + SVD text features<br/>Out-of-fold neighbourhood rates, shrinkage λ=30]
        D --> E[CatBoost, 5-fold stratified CV]
        E --> F[Kaggle submission: AUC 0.8668, 1st place]
    end
    subgraph P2[Part II: Popincourt]
        G[Popincourt panel] --> H[Same cleaning + features<br/>+ host type, anchor distances, 30-night flag]
        H --> I[EDA: price tiers, host type,<br/>spatial clustering]
        H --> J[Logistic regression]
        H --> K[CatBoost, depth 9, 44 features]
        K --> L[SHAP rankings]
        I --> M[Investor recommendations]
        J --> M
        L --> M
    end
    C -. framework reused .-> H
```

**Part I.** Over 75 features were engineered in nine groups. Neighbourhood aggregates and the text features were computed **inside each cross-validation fold**, so no validation rows leak into their own encodings:

- **Pricing:** total cost including fees, price per person and per bedroom, weekly and monthly discount ratios, and price tier.
- **Host quality:** response rate and tier plus a missing-rate flag, acceptance rate, and tenure proxies taken from profile-URL formats.
- **Regulatory:** whether a listing is configured to dodge short-stay rules (30+ night minimums, "no maximum" defaults).
- **Amenities and text completeness.**
- **Text:** TF-IDF (5,000 terms, 1-2 grams) reduced to 40 SVD components.
- **Neighbourhood:** booking rates and median prices with Bayesian shrinkage, so small neighbourhoods don't get extreme estimates.

CatBoost was chosen for native categorical handling and ordered target statistics. Its hyperparameters came from an earlier 40-trial Optuna search.

**Part II.** The same pipeline gained four Popincourt-specific features:

- Haversine distances to three gentrification anchors: Rue Oberkampf, Place de la Bastille and Rue de la Roquette.
- A host-type classifier: casual (1 listing), semi-pro (2-5), commercial (6+).
- A 30-night-minimum flag. At 30 nights a listing escapes Paris's 120-night annual cap on short-term rentals.
- Snapshot and cohort years.

Descriptive analysis answered the three questions, logistic regression gave an interpretable baseline, and CatBoost with SHAP ranked what drives predicted booking.

## Results and analysis

### Part I: what predicts booking across the US

![US booking rate by price tier: 31.8% under $50 falling to 21.6% at $200 and above](reports/figures/part1_booking_by_price_tier.png)

Even nationally, cheaper listings book more often: 31.8% under $50 against 21.6% at $200 and above.

![US booking rate by host response rate: about 8-14% when a rate is reported, 67.5% when it is missing](reports/figures/part1_booking_by_response_tier.png)

The strongest single raw signal is a **missing** host response rate: 67.5% of those listing-months are high-booking, against 8.5-13.7% when a rate is reported. The models keep it as a separate flag next to an imputed rate. The same flag tops the Popincourt SHAP ranking, where the report treats it as a data artifact rather than something an investor can act on.

### Part II: Popincourt

**Q1: Price is the main lever.**

| Price tier (thirds) | Avg price/night | Booking rate | Listing-months |
|---|---|---|---|
| Budget | $48.60 | 54.3% | 26,266 |
| Mid | $78.90 | 43.4% | 29,091 |
| Premium | $167.00 | 22.1% | 31,514 |

Logistic regression agrees: `log_price` is the strongest single predictor (coefficient -1.126, p < 0.001). Gentrification multiplied premium supply, but demand didn't follow.

**Q2: Host type matters beyond price.**

| Host segment | Share of market | Booking rate | Avg price/night | Share of revenue* |
|---|---|---|---|---|
| Casual (1 listing) | 77.7% | 44.2% | $96 | 62.5% |
| Semi-pro (2-5) | 14.9% | 27.2% | $110 | 18.7% |
| Commercial (6+) | 7.5% | 11.5% | $144 | 15.1% |

<sub>*Estimated revenue, as computed in the final report.</sub>

Commercial hosts charge 50% more per night but capture only 15.1% of estimated revenue. The heatmap above shows the gap holds **within** every price tier, so it isn't just commercial hosts pricing higher.

![Entire-home booking rate by host type and year, 2015-2024: casual hosts lead commercial hosts every year](reports/figures/part2-original/entire_home_booking_rate_by_host_type_year.png)

The gap is **structural**. Casual hosts out-book commercial hosts in every year from 2015 to 2024, and commercial hosts have been in the market since 2009-2011, not in a recent wave. (2024 is a partial-year snapshot.)

The 30-night workaround doesn't rescue commercial hosts either. They use it more often (14.3% vs 8.3% for casual hosts), yet commercial listings with a 30-night minimum book at **6.3%**, the lowest rate in the data. Casual listings with the same setting book at **69.7%**, the highest.

| New hosts by year and type | Share of listings with a 30+ night minimum |
|---|---|
| ![New host entries by year, 2008-2024, by host type: commercial hosts present from the start, never a late wave](reports/figures/part2-original/new_hosts_by_year_and_type.png) | ![Share of listings with minimum nights of 30 or more by host type and year, rising for all types after 2020](reports/figures/part2-original/min_30_night_share_by_host_type.png) |

**Q3: Location is not a lever.**

| Booking rate | Average price |
|---|---|
| ![Hexbin map of high-booking rate across Popincourt, with high and low cells scattered throughout](reports/figures/part2-original/hexbin_high_booking_rate.png) | ![Hexbin map of average listing price across Popincourt, mostly uniform with scattered high-price cells](reports/figures/part2-original/hexbin_avg_price.png) |

High-booking and high-price listings are scattered, not clustered. K-means on location (k = 3 and 4) gives about 4 points of booking variation between clusters and a 0.018 correlation with the target.

*The R charts in this section are the original renders from the analysis, so their styling differs from the rest of the README.*

### Investor recommendations (from the final report)

1. **Price conservatively.** Budget to mid pricing ($49-79/night) is the most reliable lever for booking conversion.
2. **Operate resident-style.** Reviews per month is the top actionable SHAP feature, and host type carries signal even after four price features.
3. **Don't pay a location or room-type premium.** Location within Popincourt barely matters, and 91.5% of casual listings are already entire homes.
4. **Avoid commercial scale at premium prices.** At 9.5% booking it is the worst segment, and the 30-night workaround makes it worse (6.3%).

## Model evaluation

### Part I: Kaggle

| Metric | Value |
|---|---|
| Final private-leaderboard AUC | **0.8668** |
| Final ranking | **1st** |

The Kaggle test labels are hidden, so this score can't be recomputed from the repo. It's the best measure of out-of-sample performance in the project, because the test set was scored by Kaggle on rows the model never saw. (The Part II notebooks print 0.86071, the leaderboard score at the time that analysis ran.)

### Part II: Popincourt CatBoost

| Metric | Value |
|---|---|
| Holdout ROC AUC | 0.966 |
| Accuracy / precision / recall / F1 at threshold 0.50 | 0.91 / 0.88 / 0.88 / 0.88 |
| F1-maximizing threshold | 0.54 |
| Precision / recall / F1 at 0.54 | 0.893 / 0.870 / 0.882 |

The threshold was chosen for a binary acquire-or-pass decision. At 0.54 the model flags 87% of high-booking listings, and 89% of its flags are correct.

![SHAP feature ranking for the Popincourt model: host_response_rate_missing and snapshot_year lead as artifacts; reviews_per_month, price_per_bedroom and log_price lead the actionable features; host_type ranks 11th](reports/figures/popincourt_shap_ranking.png)

**Reading the SHAP ranking.** The top two features are artifacts. `host_response_rate_missing` stands in for inactive or new listings, and `snapshot_year` reflects the panel structure (2021 peak, 2024 partial). The useful signal starts at #3: reviews per month, then three price features. `host_type` still ranks #11 after those price features, which supports the Q2 finding. `min_30_flag` ranks #42, because the continuous `minimum_nights` already captures it.

**Limitations.** These are worth knowing before trusting the 0.966:

- **Optimistic holdout.** The Popincourt model early-stops on the same holdout it is scored on (`eval_set` = holdout, `use_best_model=True`), so 0.966 is an upper bound.
- **Row-level splits on panel data.** Listings appear in many monthly snapshots, and both models split by row, not by listing. The same listing can sit in training and validation, which inflates in-sample validation scores. The Kaggle score is not affected.
- **Part II can't be re-run.** The source data is gone, so its numbers come from the saved report, not a fresh run.
- **Associations, not causes.** The host-type gap holds within price tiers, but other differences between host types (photos, responsiveness, listing age) aren't fully controlled.

## How to run

Requires Python 3.10+. The Part I and II notebooks also need R (tidyverse, tidymodels, bonsai, data.table) and [Quarto](https://quarto.org/).

```bash
git clone https://github.com/peytonramsey/airbnb-booking-prediction.git
cd airbnb-booking-prediction
python -m venv .venv && source .venv/bin/activate
make install      # dev dependencies + local package
make test         # 22 unit tests, < 1 second
make figures      # rebuilds every chart in reports/figures/ from reports/tables/
```

With the Kaggle files in `data/raw/` (see [`data/README.md`](data/README.md)):

```bash
make tables       # re-extracts the Popincourt report tables and recomputes the Part I summaries
pip install -r requirements.txt
quarto render notebooks/part1-us-national/08-catboost-final-model.qmd   # full model: hours on CPU
```

Expected output of `make figures`: `Wrote figures to reports/figures/`, with the four charts under `reports/figures/`.

## Repository structure

```
airbnb-booking-prediction/
├── notebooks/
│   ├── part1-us-national/
│   │   ├── 01-initial-eda.qmd                 # first look at the Kaggle data
│   │   ├── 02-data-loading.qmd                # load + column selection (R)
│   │   ├── 03-data-cleaning.qmd               # null markers, parsing, imputation (R)
│   │   ├── 04-feature-engineering.qmd         # feature prototypes (R)
│   │   ├── 05-catboost-r-pipeline.qmd         # first CatBoost model (R)
│   │   ├── 06-lightgbm-challenger.qmd         # LightGBM challenger (R)
│   │   ├── 07-description-text-analysis.qmd   # description text exploration (R)
│   │   ├── 08-catboost-final-model.qmd        # final model + Kaggle submission (Python)
│   │   └── 09-causal-discovery.qmd            # exploratory causal structure (R)
│   └── part2-popincourt/
│       ├── 01-eda-narrative.qmd               # Q1-Q3 descriptive analysis (R)
│       ├── 02-eda-spatial.qmd                 # maps and spatial clustering (R)
│       ├── 03-logistic-regression.qmd         # interpretable baseline (R)
│       ├── 04-catboost-shap.qmd               # CatBoost + SHAP (Python)
│       └── 05-final-report.qmd                # investor report source
├── src/airbnb_booking/                        # shared feature logic + chart style
├── scripts/
│   ├── part1_summary.py                       # Part I descriptive tables (needs data)
│   ├── extract_report_tables.py               # Popincourt report tables -> CSV
│   └── make_figures.py                        # all README charts from reports/tables/
├── reports/
│   ├── tables/                                # every number in this README, as CSV
│   └── figures/                               # charts (part2-original/ = original renders)
├── docs/popincourt-final-report.html          # rendered Part II report
├── data/README.md                             # where to get the data
├── tests/                                     # feature logic + headline-number checks
├── Makefile
└── .github/workflows/ci.yml                   # lint, tests, table/figure rebuild
```

## Future work

- **Group splits by listing.** Re-run validation with `GroupKFold` on listing ID to get an honest in-sample estimate.
- **Separate early-stopping data.** Hold out a validation set for early stopping so the Popincourt test AUC is unbiased.
- **Revenue, not just bookings.** Model revenue per available night, so price recommendations account for the higher rate on fewer bookings.
- **Re-acquire Popincourt data.** Inside Airbnb publishes Paris snapshots, so Part II could be rebuilt and re-run end to end.

## Lessons learned

- **Domain research comes before heavy modeling.** Understanding how Inside Airbnb structures its snapshots made it possible to pull snapshot dates and cohort years from photo URLs and date fields, and to design regulatory features that weren't obvious from the column names.
- **Leakage prevention is a design problem.** Keeping TF-IDF fits, neighbourhood aggregates and shrinkage inside the fold structure was critical. Reviewing this project for publication also surfaced two leaks that remain (row-level splits on panel data, early stopping on the test set), and they're documented above.
- **Let the data overturn the story.** The starting hypothesis emphasized location and premium positioning. The data said conservative pricing and resident-style hosting win in Popincourt.

## Author

**Peyton Ramsey** · [GitHub](https://github.com/peytonramsey)

Completed for DS 810 (MSBA) as part of a three-person course team. I built the data pipeline, feature engineering, models and analysis.
