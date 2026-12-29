# Predicting how long a New York taxi trip will take

CMP6202 — Artificial Intelligence and Machine Learning · individual coursework

| | |
|---|---|
| Data | NYC TLC Yellow Taxi trip records, 2017–2025 (524,382,204 trips) |
| Task | Regression: predict trip duration in minutes, at the moment of pickup |
| Split | By date: train 2022–2023, validate 2024, test 2025 |
| Final model | XGBoost, 97 features — test MAE 3.06 min, R² 0.86 |

## Start here

```bash
jupyter notebook notebooks/CMP6202_NYC_Taxi.ipynb
```

That notebook is the whole analysis. It reads one file,
`data/nyc_taxi_slim.parquet` (2.5 million trips, features already built), and
the model results in the report come from it. It uses the GPU for XGBoost if one is
free and falls back to the CPU otherwise; nothing else changes.

## Getting the data

**The modelling file** — `data/nyc_taxi_slim.parquet`, 213 MB. It is larger than
GitHub's 100 MB per-file limit, so it is attached to the repository's
[Releases](../../releases) page rather than committed. Download it into `data/`.

**The raw source** — the 108 monthly files (7.4 GB) are not stored here either.
`data/urls.txt` lists the exact TLC download link for every month:

```bash
xargs -n 1 -P 4 curl -sfL -O --output-dir data < data/urls.txt
```

The TLC publishes this as open data for free public use:
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>

## Running it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m pytest tests -q                              # 28 checks; 4 are skipped without the raw data
jupyter nbconvert --execute --inplace notebooks/CMP6202_NYC_Taxi.ipynb
```

The notebook takes about one and a half hours with a GPU and longer without one.

The reported numbers come from a run on an NVIDIA RTX A5000. The scikit-learn
models and CatBoost run on the CPU. XGBoost on another GPU model, or on the CPU, can differ in the third decimal place (for example 3.056 instead of
3.058 for the final test MAE); the ranking and the conclusions do not change.

## What the notebook does

1. Loads the data; checks types, missing values and duplicates
2. Looks at the target, and at outliers (box plots, IQR counts, duration against distance)
3. Sets out which columns may be used — the data leakage rule
4. Splits by date, imputes and scales using training data only
5. Tests which feature groups earn their place
6. Trains six models (Ridge, KNN, Decision Tree, Random Forest, XGBoost, CatBoost); compares seen and unseen data
7. Tunes the models with the same search budget and picks the final one on the validation year
8. Forward-chaining cross-validation, feature importance, error by trip type
9. Quantile models: a prediction interval instead of a single number

## Three things worth knowing before reading the code

**Columns written after the trip are banned.** The fare, tolls, surcharges and
payment type only exist once the meter stops, and the fare in particular almost
restates the answer. They are excluded, and `tests/test_pipeline.py` asserts it.

**The split is by date.** A random split lets the model learn from trips that
happen after the ones it is tested on. The notebook runs both and reports the
difference (2.81 against 3.06 minutes with the same settings).

**The live-traffic features are causal.** They summarise trips that had already
*finished* before each pickup. They are built from the dropoff timestamp, over
windows that close before the pickup, so no trip can see itself or the future.

## Repository layout

```
notebooks/CMP6202_NYC_Taxi.ipynb   the analysis (start here)
data/                              urls.txt, the cleaning audit, and the modelling file
src/                               the library the data file was built with
  io_utils.py                        reads the 108 files; reconciles 8 schema variants
  features.py                        cleaning rules, calendar / spatial features, encodings
  traffic.py                         causal live-traffic, weather and route features
  eda.py, datasets.py, models.py, evaluate.py, viz.py, config.py
scripts/                           the stages that turn raw files into the modelling file
tests/test_pipeline.py             28 automated checks
tools/export_slim_dataset.py       writes data/nyc_taxi_slim.parquet
tools/build_slim_notebook.py       generates the notebook
tools/draw_report_figures.py       draws the charts used in the report
reference/                         TLC taxi-zone lookup and shapefile
```

## Rebuilding the modelling file from the raw data

Only needed to reproduce `nyc_taxi_slim.parquet` itself; the notebook does not
require it. With the raw files in `data/`:

```bash
python scripts/01_run_eda.py                    # full-feed profile, all 524M rows (~10 min)
python scripts/03_build_datasets.py             # clean, sample, engineer features
python scripts/12_build_augmented_features.py   # live traffic, weather, route features
python tools/export_slim_dataset.py             # -> data/nyc_taxi_slim.parquet
```

Scripts 04–11 and 13 are earlier, larger experiments (21 million training rows,
a second scenario without route distance, a tipping classifier, conformal
intervals). They are kept for reference and are not needed for the report.
