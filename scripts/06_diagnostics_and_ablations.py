#!/usr/bin/env python
"""
Stage 6 - diagnostics and controlled ablations for the ETA model.

Five questions the headline MAE cannot answer, each isolated by changing one
thing at a time:

1. **Where does the error live?**  Residual structure, and MAE by hour, borough
   and trip-length band.
2. **Does the model decay after deployment?**  Monthly MAE across the 24 unseen
   months of 2024 and 2025.
3. **How much optimism does a random split introduce?**  The same learner and
   the same rows, re-split at random instead of by time.
4. **Which feature groups actually pay?**  Calendar -> + geography -> + history
   -> + route distance, added cumulatively.
5. **Does the pandemic period help or hurt?**  Training on all years, on
   2017-2023 without 2020-2021, and on 2022-2023 only.

    python scripts/06_diagnostics_and_ablations.py --scenario B

Outputs: artifacts/tables/{error_by_*,ablation_*,learning_curve}_*.csv
         artifacts/figures/fig13..fig18_*.png
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, models, viz  # noqa: E402

SCENARIOS = {"A": config.FEATURES_SCENARIO_A, "B": config.FEATURES_SCENARIO_B}

FEATURE_GROUPS = [
    ("calendar", config.TIME_FEATURES),
    ("+ trip metadata", config.TRIP_FEATURES),
    ("+ geography", config.SPATIAL_FEATURES),
    ("+ historical encodings", config.HISTORY_FEATURES),
    ("+ route distance", ["trip_distance", "log_trip_distance"]),
]


def fit_lgbm(X, y, **overrides):
    """One consistently configured LightGBM, used by every ablation."""
    model = models.lightgbm_regressor(**overrides)
    model.fit(X, y)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=["A", "B"], default="B")
    ap.add_argument("--ablation-rows", type=int, default=4_000_000,
                    help="training rows per ablation run (kept equal across runs)")
    args = ap.parse_args()

    viz.use_house_style()
    key = args.scenario
    feature_cols = SCENARIOS[key]
    carry = ["src_year", "src_month", "pickup_hour", "pu_borough_code", "trip_distance",
             "is_airport_trip", "pickup_dayofweek", config.REG_TARGET]
    needed = sorted(set(feature_cols) | set(carry))

    print("loading cached splits ...", flush=True)
    frames = {s: datasets.load_split(s, columns=needed) for s in ("train", "valid", "test")}
    mats = {s: datasets.to_xy(df, feature_cols, config.REG_TARGET) for s, df in frames.items()}
    for s, (X, _) in mats.items():
        print(f"  {s}: {X.shape[0]:,} x {X.shape[1]}")

    # ---------------------------------------------------------------- 0. model
    tuned_path = config.MODEL_DIR / f"tuned_regressor_{key}.pkl"
    model_path = tuned_path if tuned_path.exists() else config.MODEL_DIR / f"best_regressor_{key}.pkl"
    with open(model_path, "rb") as fh:
        bundle = pickle.load(fh)
    model = bundle["model"]
    assert list(bundle["features"]) == list(feature_cols), "feature order mismatch"
    print(f"loaded {model_path.name}")

    preds = {
        s: np.clip(models.predict_in_batches(model, X), 0, None)
        for s, (X, _) in mats.items()
    }

    # ------------------------------------------------- 1. residual diagnostics
    evaluate.plot_prediction_diagnostics(
        mats["test"][1], preds["test"], f"fig13_prediction_diagnostics_{key}",
        model_label=f"tuned LightGBM, scenario {key}",
    )
    evaluate.plot_error_slices(frames["test"], mats["test"][1], preds["test"],
                               f"fig14_error_slices_{key}")
    for by in ("pickup_hour", "pu_borough_code", "is_airport_trip", "pickup_dayofweek"):
        evaluate.slice_metrics(frames["test"], mats["test"][1], preds["test"], by).to_csv(
            config.TABLE_DIR / f"error_by_{by}_{key}.csv", index=False
        )

    # --------------------------------------------- 2. degradation over months
    deg = evaluate.plot_temporal_degradation(
        {"valid": frames["valid"], "test": frames["test"]},
        {"valid": preds["valid"], "test": preds["test"]},
        f"fig15_temporal_degradation_{key}",
    )
    deg.to_csv(config.TABLE_DIR / f"monthly_error_{key}.csv", index=False)

    # ---------------------------------------- 3. random vs out-of-time split
    print("\n--- ablation: split protocol ---", flush=True)
    pooled_tr, pooled_te = datasets.random_split_counterfactual(list(frames.values()))
    Xr_tr, yr_tr = datasets.to_xy(pooled_tr, feature_cols, config.REG_TARGET)
    Xr_te, yr_te = datasets.to_xy(pooled_te, feature_cols, config.REG_TARGET)
    Xr_tr, yr_tr = models.subsample(Xr_tr, yr_tr, args.ablation_rows, config.RANDOM_STATE)
    rnd_model = fit_lgbm(Xr_tr, yr_tr)
    rnd_metrics = models.regression_metrics(
        yr_te, models.predict_in_batches(rnd_model, Xr_te)
    )

    Xt_tr, yt_tr = models.subsample(*mats["train"], args.ablation_rows, config.RANDOM_STATE)
    tmp_model = fit_lgbm(Xt_tr, yt_tr)
    tmp_metrics = models.regression_metrics(
        mats["test"][1], models.predict_in_batches(tmp_model, mats["test"][0])
    )

    split_tbl = pd.DataFrame(
        [
            {"protocol": "random 80/20 split (pooled 2017-2025)", **rnd_metrics},
            {"protocol": "out-of-time (train <=2023, test 2025)", **tmp_metrics},
        ]
    )
    split_tbl.to_csv(config.TABLE_DIR / f"ablation_split_protocol_{key}.csv", index=False)
    print(split_tbl[["protocol", "MAE", "RMSE", "R2"]].to_string(index=False))
    del Xr_tr, Xr_te, pooled_tr, pooled_te, rnd_model, tmp_model

    # ------------------------------------------------ 4. feature-group ladder
    print("\n--- ablation: cumulative feature groups ---", flush=True)
    rows, used = [], []
    for label, group in FEATURE_GROUPS:
        candidates = [c for c in group if c in feature_cols]
        if not candidates:
            continue
        used += candidates
        idx = [feature_cols.index(c) for c in used]
        Xg, yg = models.subsample(mats["train"][0][:, idx], mats["train"][1],
                                  args.ablation_rows, config.RANDOM_STATE)
        t0 = time.time()
        m = fit_lgbm(Xg, yg)
        mets = models.regression_metrics(
            mats["test"][1], models.predict_in_batches(m, mats["test"][0][:, idx])
        )
        rows.append({"feature_set": label, "n_features": len(used), **mets,
                     "fit_s": round(time.time() - t0, 1)})
        print(f"  {label:<24} ({len(used):2d} features)  test MAE {mets['MAE']:.3f}", flush=True)
        del Xg, m
    ladder = pd.DataFrame(rows)
    ladder.to_csv(config.TABLE_DIR / f"ablation_feature_groups_{key}.csv", index=False)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(ladder["feature_set"], ladder["MAE"], color=viz.SERIES[0], width=0.6)
    viz.bar_labels(ax, bars, "{:.2f}", selective=None)
    ax.tick_params(axis="x", labelrotation=18)
    viz.titled(ax, "What each feature group is worth",
               f"test MAE, scenario {key}; groups added cumulatively, "
               f"{args.ablation_rows / 1e6:g}M training rows throughout")
    ax.set_ylabel("test MAE (minutes)")
    fig.tight_layout()
    viz.save(fig, f"fig16_feature_group_ablation_{key}")

    # ------------------------------------------------- 5. training-window study
    print("\n--- ablation: training window ---", flush=True)
    years = frames["train"]["src_year"].to_numpy()
    windows = {
        "2017-2023 (all)": np.ones_like(years, dtype=bool),
        "2017-2023 excl. 2020-21": ~np.isin(years, config.COVID_YEARS),
        "2022-2023 only": np.isin(years, [2022, 2023]),
        "2023 only": years == 2023,
    }
    rows = []
    for label, mask in windows.items():
        Xw, yw = mats["train"][0][mask], mats["train"][1][mask]
        Xw, yw = models.subsample(Xw, yw, args.ablation_rows, config.RANDOM_STATE)
        m = fit_lgbm(Xw, yw)
        mets = models.regression_metrics(
            mats["test"][1], models.predict_in_batches(m, mats["test"][0])
        )
        rows.append({"training_window": label, "rows_used": int(Xw.shape[0]), **mets})
        print(f"  {label:<26} rows={Xw.shape[0]:>9,}  test MAE {mets['MAE']:.3f}", flush=True)
        del Xw, m
    window_tbl = pd.DataFrame(rows)
    window_tbl.to_csv(config.TABLE_DIR / f"ablation_training_window_{key}.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars = ax.bar(window_tbl["training_window"], window_tbl["MAE"],
                  color=viz.SERIES[1], width=0.6)
    viz.bar_labels(ax, bars, "{:.2f}", selective=None)
    ax.tick_params(axis="x", labelrotation=15)
    viz.titled(ax, "Which years are worth training on",
               "equal training-set size in every bar, so only the period differs")
    ax.set_ylabel("test MAE (minutes)")
    fig.tight_layout()
    viz.save(fig, f"fig17_training_window_{key}")

    # ----------------------------------------------------- 6. learning curve
    print("\n--- learning curve ---", flush=True)
    sizes = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, mats["train"][0].shape[0]]
    rows = []
    for n in sizes:
        Xs, ys = models.subsample(*mats["train"], n, config.RANDOM_STATE)
        m = fit_lgbm(Xs, ys)
        rec = {"n_rows": int(Xs.shape[0])}
        for split in ("train", "valid", "test"):
            X, y = mats[split]
            rec[f"{split}_MAE"] = models.regression_metrics(
                y, models.predict_in_batches(m, X)
            )["MAE"]
        rows.append(rec)
        print(f"  n={Xs.shape[0]:>9,}  test MAE {rec['test_MAE']:.3f}", flush=True)
        del Xs, m
    curve = pd.DataFrame(rows)
    curve.to_csv(config.TABLE_DIR / f"learning_curve_{key}.csv", index=False)
    evaluate.plot_learning_curve(curve, f"fig18_learning_curve_{key}")

    # ------------------------------------------- 7. importance and explanations
    imp = evaluate.plot_feature_importance(model, feature_cols, f"fig19_feature_importance_{key}")
    imp.to_csv(config.TABLE_DIR / f"feature_importance_{key}.csv", index=False)

    shap_X, _ = models.subsample(*mats["test"], 40_000, config.RANDOM_STATE)
    try:
        evaluate.plot_shap_summary(model, shap_X, feature_cols, f"fig20_shap_summary_{key}")
    except Exception as exc:  # SHAP is optional; never fail the whole stage for it
        print(f"  SHAP skipped: {exc}")

    print("\nDiagnostics complete.")


if __name__ == "__main__":
    main()
