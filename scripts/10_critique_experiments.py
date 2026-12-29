#!/usr/bin/env python
"""
Stage 10 - three experiments that settle open criticisms with measurements.

Each of these questions was raised against the study and answered so far only by
argument. Arguments are cheap; all three are testable, so they are tested.

**A. Why do the historical encodings add only 0.017 minutes?**
Two incompatible explanations are on the table. Either (i) they leak the target
during training, so the model leans on them in-sample and gains nothing
out-of-sample, or (ii) they are simply redundant, because gradient-boosted trees
reconstruct zone-pair behaviour from the raw zone identifiers by themselves.
The two predict opposite things for a *linear* model: a leak would help Ridge no
more than it helps the trees, while redundancy-for-trees would leave Ridge with
a large gain, because Ridge cannot split on a zone identifier at all. So the
feature ladder is run twice, once per model family.

**B. Is the in-sample target leakage real, and does it matter?**
The encodings were fitted on all training years and then applied to rows drawn
from those same years, so each row contributed to its own feature value. The
rigorous alternative is an expanding window: encode 2018 using 2017 only, 2019
using 2017-2018, and so on, so no row can ever inform its own encoding. Both
variants are trained on identical rows and scored on the same untouched test
year. If the leak matters, the expanding-window model must score better.

**C. Why is the mean residual negative for every model?**
The L1 objective fits the conditional *median*. Trip duration is strongly
right-skewed, so the conditional median sits below the conditional mean, and a
mean residual computed against it is negative *by construction* - before any
distribution shift is invoked. Fitting the same model with squared error targets
the conditional mean instead, which separates the statistical cause from the
real-world one.

    python scripts/10_critique_experiments.py

Outputs: artifacts/tables/critique_{ladder,encoding,objective}.csv
         artifacts/figures/fig28_critique_experiments.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, features, io_utils, models, viz  # noqa: E402

FEATURES = config.FEATURES_SCENARIO_B

GROUPS = [
    ("calendar", config.TIME_FEATURES),
    ("+ trip metadata", config.TRIP_FEATURES),
    ("+ geography", config.SPATIAL_FEATURES),
    ("+ historical encodings", config.HISTORY_FEATURES),
    ("+ route distance", ["trip_distance", "log_trip_distance"]),
]


def fit_xgb(X, y, **kw):
    m = models.xgboost_regressor(n_estimators=500, **kw)
    m.fit(X, y)
    return m


def fit_ridge(X, y):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    m = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    m.fit(X, y)
    return m


# --------------------------------------------------------------------------- #
# A. feature ladder, trees vs linear
# --------------------------------------------------------------------------- #
def experiment_ladder(mats, n_rows) -> pd.DataFrame:
    print("\n=== A. feature ladder: gradient boosting vs linear ===", flush=True)
    X_test, y_test = mats["test"]
    rows, used = [], []
    for label, group in GROUPS:
        used += [c for c in group if c in FEATURES]
        idx = [FEATURES.index(c) for c in used]
        Xg, yg = models.subsample(mats["train"][0][:, idx], mats["train"][1],
                                  n_rows, config.RANDOM_STATE)
        for family, fit in (("XGBoost", fit_xgb), ("Ridge", fit_ridge)):
            m = fit(Xg, yg)
            mae = models.regression_metrics(
                y_test, models.predict_in_batches(m, X_test[:, idx])
            )["MAE"]
            rows.append({"feature_set": label, "n_features": len(used),
                         "model": family, "test_MAE": mae})
            print(f"  {label:<24} {family:<8} MAE {mae:.3f}", flush=True)
            del m
        del Xg
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# B. expanding-window encodings
# --------------------------------------------------------------------------- #
def build_expanding_encodings(rows_per_month: int, verbose: bool = True) -> pl.DataFrame:
    """
    Re-encode every training year using only the years strictly before it.

    Returns one row per (year, zone pair / zone hour) lookup, already joined
    back onto the cached training rows, so the caller gets a frame of the same
    height and column names as the pooled encodings it replaces.
    """
    zones = features.zone_reference()
    cols = ["PULocationID", "DOLocationID", "pu_borough_code", "do_borough_code",
            "pickup_hour", "trip_duration_min", "trip_distance", "avg_speed_mph"]

    # Reduced population, one frame per year, collected once.
    per_year: dict[int, pl.DataFrame] = {}
    for year in config.TRAIN_YEARS:
        parts = []
        for mf in io_utils.discover_months(years=[year]):
            df = features.build_base_frame(
                io_utils.scan_month(mf), [year], zones=zones
            ).select(cols).collect()
            if df.height > rows_per_month:
                df = df.sample(n=rows_per_month, seed=config.RANDOM_STATE)
            parts.append(df)
        per_year[year] = pl.concat(parts, how="vertical")
        if verbose:
            print(f"    {year}: {per_year[year].height:,} trips collected", flush=True)

    train = datasets.load_split("train")
    encoded_parts = []
    for year in config.TRAIN_YEARS:
        rows_this_year = train.filter(pl.col("src_year") == year)
        prior = [per_year[y] for y in config.TRAIN_YEARS if y < year]
        if prior:
            population = pl.concat(prior, how="vertical")
        else:
            # 2017 has no prior year. It is encoded from its own global medians
            # only - three scalars over 24M trips, where one row's contribution
            # is about one part in ten million. The per-pair statistics, which
            # are the ones that could actually memorise, are not used for 2017.
            population = per_year[year]
        enc = features.HistoryEncoder(smoothing=50.0).fit(population.lazy())
        if not prior:
            gs = enc.global_stats
            enc.pair_stats = enc.pair_stats.with_columns(
                pl.lit(gs["g_duration"], dtype=pl.Float32).alias("pair_hist_duration_med"),
                pl.lit(gs["g_distance"], dtype=pl.Float32).alias("pair_hist_distance_med"),
                pl.lit(gs["g_speed"], dtype=pl.Float32).alias("pair_hist_speed_med"),
                pl.lit(0.0, dtype=pl.Float32).alias("pair_hist_count_log"),
            )
        stripped = rows_this_year.drop(
            [c for c in config.HISTORY_FEATURES if c in rows_this_year.columns]
        )
        encoded_parts.append(enc.transform(stripped.lazy()).collect())
        if verbose:
            print(f"    {year}: encoded from "
                  f"{'2017-' + str(year - 1) if prior else 'its own global medians'} "
                  f"({population.height:,} trips)", flush=True)
        del population, enc
    return pl.concat(encoded_parts, how="vertical")


def experiment_encoding(mats, frames, n_rows, rows_per_month) -> pd.DataFrame:
    print("\n=== B. pooled vs expanding-window target encoding ===", flush=True)
    expanding = build_expanding_encodings(rows_per_month)

    X_test, y_test = mats["test"]
    rows = []
    sources = {
        "pooled (fitted on all of 2017-2023)": frames["train"],
        "expanding window (year t uses years < t)": expanding,
    }
    for label, frame in sources.items():
        X, y = datasets.to_xy(frame, FEATURES, config.REG_TARGET)
        Xs, ys = models.subsample(X, y, n_rows, config.RANDOM_STATE)
        m = fit_xgb(Xs, ys)
        mets = models.regression_metrics(y_test, models.predict_in_batches(m, X_test))
        rows.append({"encoding": label, "train_rows": int(Xs.shape[0]), **mets})
        print(f"  {label:<42} test MAE {mets['MAE']:.4f}  bias {mets['bias_min']:+.3f}",
              flush=True)
        del X, Xs, m
    del expanding
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# C. L1 versus L2 objective
# --------------------------------------------------------------------------- #
def experiment_objective(mats, n_rows) -> pd.DataFrame:
    print("\n=== C. does the L1 objective explain the negative bias? ===", flush=True)
    X_test, y_test = mats["test"]
    Xs, ys = models.subsample(*mats["train"], n_rows, config.RANDOM_STATE)
    rows = []
    for label, obj in [("absolute error (fits the conditional median)", "reg:absoluteerror"),
                       ("squared error (fits the conditional mean)", "reg:squarederror")]:
        m = fit_xgb(Xs, ys, objective=obj)
        mets = models.regression_metrics(y_test, models.predict_in_batches(m, X_test))
        rows.append({"objective": label, **mets})
        print(f"  {label:<45} MAE {mets['MAE']:.3f}  RMSE {mets['RMSE']:.3f}  "
              f"bias {mets['bias_min']:+.3f}", flush=True)
        del m
    # How much of the gap is arithmetic rather than drift? Compare the test
    # year's own mean and median: the difference is the bias a perfectly fitted
    # median model would still show.
    rows.append({
        "objective": "reference: test-year mean minus median",
        "bias_min": float(np.mean(y_test) - np.median(y_test)),
    })
    print(f"  test-year mean - median = "
          f"{np.mean(y_test) - np.median(y_test):+.3f} minutes", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=4_000_000,
                    help="training rows per fit, held constant across all comparisons")
    ap.add_argument("--encoder-rows-per-month", type=int, default=500_000)
    args = ap.parse_args()

    viz.use_house_style()
    t0 = time.time()

    needed = sorted(set(FEATURES) | {config.REG_TARGET, "src_year"})
    frames = {s: datasets.load_split(s) if s == "train"
              else datasets.load_split(s, columns=needed)
              for s in ("train", "valid", "test")}
    mats = {s: datasets.to_xy(df, FEATURES, config.REG_TARGET) for s, df in frames.items()}
    print(f"train {mats['train'][0].shape}  test {mats['test'][0].shape}")

    ladder = experiment_ladder(mats, args.rows)
    ladder.to_csv(config.TABLE_DIR / "critique_ladder.csv", index=False)

    objective = experiment_objective(mats, args.rows)
    objective.to_csv(config.TABLE_DIR / "critique_objective.csv", index=False)

    encoding = experiment_encoding(mats, frames, args.rows, args.encoder_rows_per_month)
    encoding.to_csv(config.TABLE_DIR / "critique_encoding.csv", index=False)

    # ----------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    for i, family in enumerate(["XGBoost", "Ridge"]):
        sub = ladder[ladder["model"] == family]
        ax.plot(range(len(sub)), sub["test_MAE"], marker="o",
                color=viz.SERIES[i], label=family)
    ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS], rotation=20, ha="right")
    ax.legend(loc="upper right", ncols=2)
    viz.titled(ax, "Who needs the historical encodings?",
               "the fourth step is where they are added")
    ax.set_ylabel("test MAE (minutes)")

    ax = axes[1]
    bars = ax.bar(["pooled", "expanding\nwindow"], encoding["MAE"],
                  color=[viz.SERIES[0], viz.SERIES[2]], width=0.5)
    viz.bar_labels(ax, bars, "{:.3f}", selective=None)
    viz.titled(ax, "Does the in-sample encoding leak?",
               "identical rows and model; only how the encodings were fitted differs")
    ax.set_ylabel("test MAE (minutes)")

    ax = axes[2]
    obj = objective[objective["objective"].str.startswith(("absolute", "squared"))]
    bars = ax.bar(["L1\n(median)", "L2\n(mean)"], obj["bias_min"],
                  color=[viz.SERIES[1], viz.SERIES[2]], width=0.5)
    for b, v in zip(bars, obj["bias_min"]):
        ax.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, -14 if v < 0 else 4), textcoords="offset points",
                    ha="center", fontsize=9, color=viz.INK_SECONDARY)
    ax.axhline(0, color=viz.INK_MUTED, linewidth=1)
    viz.titled(ax, "Where the negative bias comes from",
               "mean residual in minutes; L1 fits the median of a skewed target")
    ax.set_ylabel("mean residual (minutes)")

    fig.tight_layout()
    viz.save(fig, "fig28_critique_experiments")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
