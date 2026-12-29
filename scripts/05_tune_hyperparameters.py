#!/usr/bin/env python
"""
Stage 5 - hyper-parameter search for the best regression model.

Tuning uses Optuna's Tree-structured Parzen Estimator rather than a grid: on a
21M-row problem a grid of the same size would spend most of its budget on
combinations the sampler can already rule out. Every trial is scored on the
2024 validation year; the 2025 test year is never touched here, so the figure
quoted in the conclusion stays an honest out-of-sample estimate.

The searched learner defaults to GPU XGBoost. That is a compute decision, not a
modelling one: the two gradient-boosting libraries score within 0.02 minutes of
each other untuned, but a GPU trial finishes about five times faster, which is
what makes a 30-trial search affordable. Pass ``--learner lgbm`` to search
LightGBM on CPU instead.

    python scripts/05_tune_lightgbm.py --scenario B --trials 30
    python scripts/05_tune_lightgbm.py --scenario B --learner lgbm --trials 15

Outputs: artifacts/tables/tuning_trials_{scenario}.csv
         artifacts/tables/tuning_best_{scenario}.json
         artifacts/models/tuned_regressor_{scenario}.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, models, viz  # noqa: E402

SCENARIOS = {"A": config.FEATURES_SCENARIO_A, "B": config.FEATURES_SCENARIO_B}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=["A", "B"], default="B")
    ap.add_argument("--learner", choices=["xgb", "lgbm"], default="xgb")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tune-rows", type=int, default=6_000_000,
                    help="training rows used per trial (the final refit uses all)")
    ap.add_argument("--timeout", type=int, default=5400)
    args = ap.parse_args()

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    viz.use_house_style()

    feature_cols = SCENARIOS[args.scenario]
    needed = sorted(set(feature_cols) | {config.REG_TARGET})
    train = datasets.load_split("train", columns=needed)
    valid = datasets.load_split("valid", columns=needed)

    X_valid, y_valid = datasets.to_xy(valid, feature_cols, config.REG_TARGET)
    X_train_full, y_train_full = datasets.to_xy(train, feature_cols, config.REG_TARGET)
    X_tune, y_tune = models.subsample(X_train_full, y_train_full, args.tune_rows, config.RANDOM_STATE)
    print(f"tuning on {X_tune.shape[0]:,} rows, validating on {X_valid.shape[0]:,}", flush=True)

    def suggest(trial: "optuna.Trial") -> dict:
        """Search space, expressed in each library's own parameter names."""
        if args.learner == "xgb":
            return dict(
                n_estimators=trial.suggest_int("n_estimators", 400, 2000, step=200),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                max_depth=trial.suggest_int("max_depth", 6, 14),
                min_child_weight=trial.suggest_float("min_child_weight", 1.0, 300.0, log=True),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                max_bin=trial.suggest_categorical("max_bin", [128, 256, 512]),
            )
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 400, 1600, step=200),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 63, 511, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 50, 1000, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            max_bin=trial.suggest_categorical("max_bin", [127, 255, 511]),
        )

    def build(params: dict):
        if args.learner == "xgb":
            return models.xgboost_regressor(**params)
        return models.lightgbm_regressor(**params)

    def objective(trial: "optuna.Trial") -> float:
        model = build(suggest(trial))
        model.fit(X_tune, y_tune)
        mae = float(np.abs(model.predict(X_valid) - y_valid).mean())
        trial.set_user_attr("valid_MAE", mae)
        return mae

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler,
                                study_name=f"eta_lgbm_{args.scenario}")
    t0 = time.time()
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout,
                   show_progress_bar=False,
                   callbacks=[lambda st, tr: print(
                       f"  trial {tr.number:3d}  valid MAE {tr.value:.4f}  "
                       f"best {st.best_value:.4f}", flush=True)])

    trials = study.trials_dataframe()
    trials.to_csv(config.TABLE_DIR / f"tuning_trials_{args.scenario}.csv", index=False)

    print(f"\nbest validation MAE {study.best_value:.4f} after {len(study.trials)} trials "
          f"({time.time() - t0:.0f}s)")
    print(json.dumps(study.best_params, indent=2))

    # Refit the winning configuration on the complete training split.
    best = build(study.best_params)
    t0 = time.time()
    best.fit(X_train_full, y_train_full)
    print(f"refit on {X_train_full.shape[0]:,} rows in {time.time() - t0:.0f}s")

    test = datasets.load_split("test", columns=needed)
    X_test, y_test = datasets.to_xy(test, feature_cols, config.REG_TARGET)
    summary = {
        "scenario": args.scenario,
        "learner": args.learner,
        "best_params": study.best_params,
        "n_trials": len(study.trials),
        "tuning_rows": int(X_tune.shape[0]),
        "metrics": {
            "train": models.regression_metrics(
                y_train_full, models.predict_in_batches(best, X_train_full)
            ),
            "valid": models.regression_metrics(
                y_valid, models.predict_in_batches(best, X_valid)
            ),
            "test": models.regression_metrics(
                y_test, models.predict_in_batches(best, X_test)
            ),
        },
    }
    with open(config.TABLE_DIR / f"tuning_best_{args.scenario}.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(config.MODEL_DIR / f"tuned_regressor_{args.scenario}.pkl", "wb") as fh:
        pickle.dump({"model": best, "features": list(feature_cols),
                     "learner": args.learner, "params": study.best_params}, fh)

    for split, mets in summary["metrics"].items():
        print(f"  {split:<6} MAE {mets['MAE']:.3f}  RMSE {mets['RMSE']:.3f}  "
              f"R2 {mets['R2']:.4f}  within 5 min {mets['within_5min_%']:.1f}%")

    # Optimisation history: did the search converge, or is budget still paying off?
    import matplotlib.pyplot as plt

    vals = [t.value for t in study.trials if t.value is not None]
    running = np.minimum.accumulate(vals)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(range(1, len(vals) + 1), vals, linestyle="none", marker="o",
            color=viz.SERIES[0], alpha=0.65, label="trial")
    ax.plot(range(1, len(vals) + 1), running, color=viz.SERIES[1], label="best so far")
    ax.legend(loc="upper right", ncols=2)
    viz.titled(ax, f"Hyper-parameter search - scenario {args.scenario} ({args.learner})",
               "validation MAE per TPE trial; the 2025 test year is untouched here")
    ax.set_xlabel("trial"); ax.set_ylabel("validation MAE (minutes)")
    fig.tight_layout()
    viz.save(fig, f"fig12_tuning_history_{args.scenario}")


if __name__ == "__main__":
    main()
