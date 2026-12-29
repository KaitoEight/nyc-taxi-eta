#!/usr/bin/env python
"""
Stage 4 - train and compare the ETA regression models.

Two feature scenarios are run end to end so the report can separate "what the
algorithm contributes" from "what knowing the route contributes":

    A  dispatch time      - no odometer distance; historical pair statistics only
    B  planned route known - the recorded trip distance is supplied as a proxy
                             for a routing engine's expected distance

Each scenario fits the same ten candidates - three non-ML baselines, a linear
model, a single tree, a random forest and four gradient-boosting variants - on
an identical matrix, and scores them on train, validation (2024) and test (2025).

    python scripts/04_train_regression.py
    python scripts/04_train_regression.py --scenario B --fast

Outputs: artifacts/tables/regression_results_{A,B}.csv
         artifacts/models/{scenario}_{model}.pkl  (best model per scenario)
         artifacts/figures/fig11_model_comparison_{A,B}.png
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

SCENARIOS = {
    "A": ("dispatch time (no odometer distance)", config.FEATURES_SCENARIO_A),
    "B": ("planned route known (distance supplied)", config.FEATURES_SCENARIO_B),
}


def load_matrices(feature_cols, target: str, fast: bool):
    """Load the cached splits and convert them to dense float32 matrices."""
    needed = sorted(set(feature_cols) | {target, "src_year", "src_month", "trip_distance",
                                         "pickup_hour", "pu_borough_code"})
    out, frames = {}, {}
    for split in ("train", "valid", "test"):
        df = datasets.load_split(split, columns=needed)
        if fast:
            df = df.sample(n=min(df.height, 1_000_000), seed=config.RANDOM_STATE)
        frames[split] = df
        X, y = datasets.to_xy(df, feature_cols, target)
        out[split] = (X, y)
        print(f"  {split}: {X.shape[0]:,} rows x {X.shape[1]} features", flush=True)
    return out, frames


def impute(splits, feature_cols):
    """
    Median imputation fitted on the training split only.

    The boosted learners handle missing values natively, but the linear model
    and the forest do not, so a single shared imputation keeps the comparison
    fair. In practice only a handful of columns are affected.
    """
    X_train = splits["train"][0]
    medians = np.nanmedian(X_train, axis=0)
    affected = [
        (feature_cols[j], int(np.isnan(X_train[:, j]).sum()))
        for j in range(X_train.shape[1])
        if np.isnan(X_train[:, j]).any()
    ]
    if affected:
        print("  imputed (train medians):", ", ".join(f"{c} ({n:,})" for c, n in affected))
    else:
        print("  no missing values in the feature matrix")
    for split, (X, y) in splits.items():
        idx = np.where(np.isnan(X))
        if idx[0].size:
            X[idx] = np.take(medians, idx[1])
        splits[split] = (X, y)
    return splits, affected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=["A", "B", "both"], default="both")
    ap.add_argument("--fast", action="store_true", help="1M rows per split, for a smoke test")
    ap.add_argument("--skip-slow", action="store_true", help="drop the forest and single tree")
    args = ap.parse_args()

    viz.use_house_style()
    scenarios = ["A", "B"] if args.scenario == "both" else [args.scenario]

    for key in scenarios:
        label, feature_cols = SCENARIOS[key]
        print(f"\n{'=' * 78}\nScenario {key}: {label}\n{'=' * 78}", flush=True)
        t0 = time.time()

        splits, frames = load_matrices(feature_cols, config.REG_TARGET, args.fast)
        splits, imputed = impute(splits, feature_cols)

        results, fitted = [], {}
        for spec in models.regression_zoo(include_slow=not args.skip_slow):
            res = models.fit_and_score(spec, splits, feature_cols, task="regression")
            results.append(res.row())
            fitted[spec.name] = res

        # The table is *displayed* in test order because that is the ranking a
        # reader wants to see; the model that gets saved is chosen on
        # validation, below. Ordering a table and selecting a model are
        # different acts, and only the second one can leak the test set.
        table = pd.DataFrame(results).sort_values("test_MAE").reset_index(drop=True)
        table.insert(0, "scenario", key)
        path = config.TABLE_DIR / f"regression_results_{key}.csv"
        table.to_csv(path, index=False)
        print(f"\nResults -> {path}")
        print(
            table[["model", "train_MAE", "valid_MAE", "test_MAE", "test_RMSE",
                   "test_R2", "test_within_5min_%"]].to_string(index=False)
        )

        evaluate.plot_model_comparison(table, f"fig11_model_comparison_{key}")

        # Persist the best learner for reuse by the tuning and diagnostics
        # stages. Selection is on the VALIDATION year: picking the model with
        # the lowest test error would make the reported test figure a
        # best-of-ten maximum rather than an out-of-sample estimate.
        selected = table.sort_values("valid_MAE").iloc[0]
        best_name = selected["model"]
        best = fitted[best_name]
        with open(config.MODEL_DIR / f"best_regressor_{key}.pkl", "wb") as fh:
            pickle.dump(
                {"model": best.model, "features": list(feature_cols),
                 "spec_name": best_name, "imputed_columns": imputed},
                fh,
            )
        print(f"Selected on validation: {best_name} "
              f"(valid MAE {selected['valid_MAE']:.3f}, test MAE {selected['test_MAE']:.3f} min)")
        if best_name != table.iloc[0]["model"]:
            print(f"  note: the lowest TEST error belongs to "
                  f"{table.iloc[0]['model']} ({table.iloc[0]['test_MAE']:.3f}); "
                  "it was not selected, by design.")
        print(f"[{time.time() - t0:.0f}s]")

        del splits, frames
    print("\nAll scenarios complete.")


if __name__ == "__main__":
    main()
