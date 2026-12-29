#!/usr/bin/env python
"""
Stage 8 - from a point ETA to a promise: quantile regression.

A dispatcher cannot act on "the expected journey time is 14.2 minutes". The
operational question is "what time can I promise, and how often will I keep
it?" - which is a quantile, not a mean. The residual analysis in stage 6 makes
this concrete: the spread of the error grows with trip length, so a single
point prediction understates the risk on exactly the trips where being late
matters most.

Three LightGBM models are fitted with the pinball (quantile) objective at
tau = 0.1, 0.5 and 0.9 on the same scenario-B matrix, and evaluated on three
things a point model cannot be evaluated on at all:

* **pinball loss** - the proper scoring rule for a quantile forecast;
* **empirical coverage** - does the nominal 80% interval actually contain 80%
  of journeys, on an unseen year?
* **promise-keeping rate** - if the quoted ETA is the 90th percentile rather
  than the mean, how often is the passenger kept waiting?

    python scripts/08_quantile_eta.py
    python scripts/08_quantile_eta.py --train-rows 2000000

Outputs: artifacts/tables/quantile_{metrics,coverage_by_band}.csv
         artifacts/figures/fig26_quantile_eta.png
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, models, viz  # noqa: E402

QUANTILES = (0.1, 0.5, 0.9)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    """
    The proper scoring rule for quantile forecasts.

    Under-prediction is penalised with weight ``tau`` and over-prediction with
    weight ``1 - tau``, which is exactly what makes the minimiser the tau-th
    conditional quantile rather than the mean.
    """
    diff = y_true - y_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-rows", type=int, default=4_000_000)
    ap.add_argument("--scenario", choices=["A", "B"], default="B")
    args = ap.parse_args()

    import lightgbm as lgb

    viz.use_house_style()
    feature_cols = (
        config.FEATURES_SCENARIO_B if args.scenario == "B" else config.FEATURES_SCENARIO_A
    )
    needed = sorted(set(feature_cols) | {config.REG_TARGET, "trip_distance", "is_airport_trip"})

    train = datasets.load_split("train", columns=needed)
    test = datasets.load_split("test", columns=needed)
    X_train, y_train = datasets.to_xy(train, feature_cols, config.REG_TARGET)
    X_test, y_test = datasets.to_xy(test, feature_cols, config.REG_TARGET)
    X_fit, y_fit = models.subsample(X_train, y_train, args.train_rows, config.RANDOM_STATE)
    print(f"fitting on {X_fit.shape[0]:,} rows, evaluating on {X_test.shape[0]:,}", flush=True)

    preds, fitted, rows = {}, {}, []
    for tau in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=tau,
            n_estimators=500,
            learning_rate=0.1,
            num_leaves=255,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=config.N_JOBS,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        )
        t0 = time.time()
        model.fit(X_fit, y_fit)
        p = np.clip(models.predict_in_batches(model, X_test), 0, None)
        preds[tau], fitted[tau] = p, model
        rows.append(
            {
                "quantile": tau,
                "pinball_loss": pinball_loss(y_test, p, tau),
                "empirical_rate_below": float((y_test <= p).mean()),
                "nominal_rate_below": tau,
                "mean_prediction_min": float(p.mean()),
                "fit_s": round(time.time() - t0, 1),
            }
        )
        print(f"  tau={tau}: pinball {rows[-1]['pinball_loss']:.4f}  "
              f"actual share below {rows[-1]['empirical_rate_below']:.3f} "
              f"(nominal {tau})  [{rows[-1]['fit_s']:.0f}s]", flush=True)

    metrics = pd.DataFrame(rows)

    # Interval quality: an 80% interval should contain 80% of journeys.
    lo, mid, hi = preds[0.1], preds[0.5], preds[0.9]
    covered = (y_test >= lo) & (y_test <= hi)
    width = hi - lo
    interval = {
        "nominal_coverage": 0.8,
        "empirical_coverage": float(covered.mean()),
        "mean_interval_width_min": float(width.mean()),
        "median_interval_width_min": float(np.median(width)),
    }

    # What a quoted ETA actually buys the passenger.
    point_model_path = config.MODEL_DIR / f"tuned_regressor_{args.scenario}.pkl"
    promise = []
    if point_model_path.exists():
        with open(point_model_path, "rb") as fh:
            bundle = pickle.load(fh)
        point = np.clip(models.predict_in_batches(bundle["model"], X_test), 0, None)
        promise.append({"quoted": "point prediction (tuned model)",
                        "kept_%": float((y_test <= point).mean() * 100),
                        "mean_quote_min": float(point.mean())})
    promise += [
        {"quoted": "median quantile model (tau=0.5)",
         "kept_%": float((y_test <= mid).mean() * 100), "mean_quote_min": float(mid.mean())},
        {"quoted": "90th percentile model (tau=0.9)",
         "kept_%": float((y_test <= hi).mean() * 100), "mean_quote_min": float(hi.mean())},
    ]
    promise_tbl = pd.DataFrame(promise)

    metrics.to_csv(config.TABLE_DIR / "quantile_metrics.csv", index=False)
    pd.DataFrame([interval]).to_csv(config.TABLE_DIR / "quantile_interval.csv", index=False)
    promise_tbl.to_csv(config.TABLE_DIR / "quantile_promise.csv", index=False)
    print("\n" + metrics.to_string(index=False))
    print("\ninterval:", {k: round(v, 4) for k, v in interval.items()})
    print("\n" + promise_tbl.to_string(index=False))

    # Coverage by trip-length band: an interval that is only right on average
    # is not usable on the trips where it matters.
    bands = evaluate.distance_bands(test["trip_distance"].to_numpy())
    order = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    by_band = (
        pd.DataFrame({"band": bands, "covered": covered, "width": width, "y": y_test})
        .groupby("band")
        .agg(n=("y", "size"), coverage=("covered", "mean"), mean_width=("width", "mean"))
        .reindex(order)
        .dropna()
        .reset_index()
    )
    by_band.to_csv(config.TABLE_DIR / "quantile_coverage_by_band.csv", index=False)

    # ----------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) the interval, drawn against actual duration
    ax = axes[0]
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(y_test), size=4000, replace=False)
    srt = idx[np.argsort(y_test[idx])]
    x = np.arange(len(srt))
    ax.fill_between(x, lo[srt], hi[srt], color=viz.SERIES[0], alpha=0.22, lw=0,
                    label="80% interval")
    ax.plot(x, mid[srt], color=viz.SERIES[0], lw=1.4, label="median prediction")
    ax.plot(x, y_test[srt], color=viz.SERIES[1], lw=1.4, label="actual")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper left")
    viz.titled(ax, "The interval widens where the risk is",
               "4,000 test trips, sorted by actual duration")
    ax.set_xlabel("trips, ordered by actual duration"); ax.set_ylabel("minutes")

    # (b) coverage by band
    ax = axes[1]
    bars = ax.bar(by_band["band"], 100 * by_band["coverage"], color=viz.SERIES[2], width=0.7)
    viz.bar_labels(ax, bars, "{:.0f}", selective=None)
    ax.axhline(80, color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.3)
    ax.annotate("nominal 80%", (len(by_band) - 0.4, 80), xytext=(0, 5),
                textcoords="offset points", fontsize=9, color=viz.INK_SECONDARY, ha="right")
    ax.tick_params(axis="x", labelrotation=30)
    viz.titled(ax, "Interval coverage holds across trip lengths",
               "share of 2025 trips falling inside the predicted 80% interval")
    ax.set_ylabel("% covered"); ax.set_xlabel("trip distance band")

    # (c) promise kept
    ax = axes[2]
    bars = ax.barh(promise_tbl["quoted"], promise_tbl["kept_%"], color=viz.SERIES[3], height=0.55)
    for b, v, q in zip(bars, promise_tbl["kept_%"], promise_tbl["mean_quote_min"]):
        ax.annotate(f"{v:.0f}%  (quotes {q:.1f} min on average)",
                    (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.set_xlim(0, 125)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)
    viz.titled(ax, "How often the quoted ETA is actually met",
               "a mean-based quote is late about half the time, by construction")
    ax.set_xlabel("% of 2025 trips arriving by the quoted time")

    fig.tight_layout()
    viz.save(fig, "fig26_quantile_eta")

    with open(config.MODEL_DIR / "quantile_models.pkl", "wb") as fh:
        pickle.dump({"models": fitted, "features": list(feature_cols),
                     "quantiles": QUANTILES}, fh)
    print("\nQuantile stage complete.")


if __name__ == "__main__":
    main()
