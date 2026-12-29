#!/usr/bin/env python
"""
Stage 7 - the secondary task: will this passenger tip generously?

Problem definition
------------------
A trip is labelled *generous* when the tip is at least 25% of the metered fare.
The population is restricted to card payments, because the TLC feed does not
record cash tips at all - treating a cash trip as a zero tip would not be a
class imbalance, it would be a labelling error. That restriction is applied in
``features.add_classification_target`` and is carried into every number below.

Leakage control
---------------
Unlike the ETA task, quantities measured at the end of the ride are legitimate
inputs here: the tip is decided after the meter stops. ``total_amount`` is still
excluded, because it is the sum that *contains* the tip.

Imbalance study
---------------
Four treatments are compared on identical data: none, class weighting, random
undersampling, and SMOTE. SMOTE is fitted strictly inside the training split -
resampling before the split is the single most common way published tipping
models overstate their scores.

The study is run twice, on two labels drawn from the same population, because
running it once would have been misleading. ``generous_tip`` turns out to be
almost perfectly balanced (~50/50), so resampling it has nothing to correct and
every treatment scores the same. ``no_tip`` - the passenger paid by card and
left nothing - is genuinely rare at roughly 7%, and is where the techniques can
be judged. Reporting both is the difference between "SMOTE did nothing" and
"SMOTE does nothing when the classes are balanced, and here is what it does
when they are not".

    python scripts/07_train_classification.py
    python scripts/07_train_classification.py --fast

Outputs: artifacts/tables/classification_{results,imbalance,threshold}.csv
         artifacts/figures/fig21..fig24_*.png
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

from src import config, datasets, evaluate, features, models, viz  # noqa: E402

# Features the ETA scenario-B matrix provides, plus the post-trip money columns
# that are legitimate for this task.
CLF_FEATURES = [c for c in config.CLF_FEATURES]


def build_frames(fast: bool) -> dict[str, pl.DataFrame]:
    """Load the cached splits, restrict to card payments and add the label."""
    frames = {}
    for split in ("train", "valid", "test"):
        df = datasets.load_split(split)
        df = features.add_classification_target(df.lazy()).collect()
        if fast:
            df = df.sample(n=min(df.height, 500_000), seed=config.RANDOM_STATE)
        frames[split] = df
        print(
            f"  {split}: {df.height:,} card trips | "
            f"generous {float(df[config.CLF_TARGET].mean()):.2%} | "
            f"no tip {float(df[config.CLF_TARGET_RARE].mean()):.2%}",
            flush=True,
        )
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument(
        "--imbalance-rows", type=int, default=1_000_000,
        help=(
            "training rows for the imbalance comparison. SMOTE interpolates "
            "between nearest neighbours of the minority class, and in 45 "
            "dimensions that neighbour search is effectively quadratic - at a "
            "million rows it dominates the entire pipeline. All four "
            "treatments use this same subsample, so the comparison between "
            "them stays controlled even though it is smaller than the "
            "headline model comparison above."
        ),
    )
    args = ap.parse_args()

    viz.use_house_style()
    print("--- building the card-payment classification tables ---", flush=True)
    frames = build_frames(args.fast)
    feature_cols = [c for c in CLF_FEATURES if c in frames["train"].columns]
    missing = sorted(set(CLF_FEATURES) - set(feature_cols))
    if missing:
        print(f"  note: {missing} not present in the cache and skipped")

    splits = {}
    for split, df in frames.items():
        X, y = datasets.to_xy(df, feature_cols, config.CLF_TARGET)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        splits[split] = (X, y.astype(int))

    # Class balance, split by split and label by label. The drift across splits
    # matters as much as the ratio within one: the generous-tip rate climbs from
    # 49% to 58% between the training years and the test year, so the label
    # itself is non-stationary, not just the features.
    balance = pd.DataFrame(
        [
            {
                "target": target,
                "split": name,
                "rows": frames[name].height,
                "positives": int(frames[name][target].sum()),
                "positive_rate": float(frames[name][target].mean()),
                "imbalance_ratio": float(
                    (1 - frames[name][target].mean())
                    / max(float(frames[name][target].mean()), 1e-9)
                ),
            }
            for target in (config.CLF_TARGET, config.CLF_TARGET_RARE)
            for name in ("train", "valid", "test")
        ]
    )
    balance.to_csv(config.TABLE_DIR / "classification_class_balance.csv", index=False)
    print(balance.to_string(index=False))
    print()

    # ------------------------------------------------------- model comparison
    print("\n--- model comparison ---", flush=True)
    results, fitted = [], {}
    for spec in models.classification_zoo():
        res = models.fit_and_score(spec, splits, feature_cols, task="classification")
        results.append(res.row())
        fitted[spec.name] = res
    table = pd.DataFrame(results).sort_values("test_f1", ascending=False).reset_index(drop=True)
    table.to_csv(config.TABLE_DIR / "classification_results.csv", index=False)
    print(table[["model", "train_f1", "valid_f1", "test_f1", "test_roc_auc",
                 "test_pr_auc", "test_balanced_accuracy"]].to_string(index=False))

    evaluate.plot_model_comparison(table, "fig21_classification_comparison", metric="f1")

    # Selection is on the VALIDATION year, as in the regression stage. This is
    # not a formality here: logistic regression posts the best *test* F1 while
    # ranking worst on every threshold-free metric, because at a 0.5 cut-off it
    # simply predicts the positive class far more often. Selecting on test
    # would have shipped it.
    best_name = table.sort_values("valid_f1", ascending=False).iloc[0]["model"]
    best = fitted[best_name].model
    print(f"\nSelected on validation: {best_name}")
    if best_name != table.iloc[0]["model"]:
        print(f"  note: the highest TEST F1 belongs to {table.iloc[0]['model']} "
              f"({table.iloc[0]['test_f1']:.4f}); it was not selected, by design.")
    proba_test = models.predict_proba_in_batches(best, splits["test"][0])
    proba_valid = models.predict_proba_in_batches(best, splits["valid"][0])

    # ------------------------------------------------------ imbalance study
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.neighbors import NearestNeighbors

    def imbalance_study(target: str) -> pd.DataFrame:
        """Four treatments, identical data, one label. Returns one row each."""
        y_full = frames["train"][target].to_numpy().astype(int)
        y_test_t = frames["test"][target].to_numpy().astype(int)
        X_tr, y_tr = models.subsample(
            splits["train"][0], y_full, args.imbalance_rows, config.RANDOM_STATE
        )
        pos_rate = float(y_tr.mean())
        print(f"\n--- imbalance treatments for '{target}' "
              f"(positive rate {pos_rate:.2%}, ratio {1 / max(pos_rate, 1e-9):.1f}:1) ---",
              flush=True)

        treatments = {
            "none": (X_tr, y_tr, {}),
            "class weighting": (
                X_tr, y_tr,
                {"scale_pos_weight": float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))},
            ),
        }
        t0 = time.time()
        Xu, yu = RandomUnderSampler(random_state=config.RANDOM_STATE).fit_resample(X_tr, y_tr)
        print(f"  undersampled to {Xu.shape[0]:,} rows ({time.time() - t0:.0f}s)", flush=True)
        treatments["random undersampling"] = (Xu, yu, {})

        # imbalanced-learn dropped SMOTE's own ``n_jobs``; the neighbour search
        # dominates the cost, so it is handed in as a parallel estimator.
        t0 = time.time()
        Xs, ys = SMOTE(
            random_state=config.RANDOM_STATE,
            k_neighbors=NearestNeighbors(n_neighbors=6, n_jobs=config.N_JOBS),
        ).fit_resample(X_tr, y_tr)
        print(f"  SMOTE expanded to {Xs.shape[0]:,} rows ({time.time() - t0:.0f}s)", flush=True)
        treatments["SMOTE"] = (Xs, ys, {})

        rows = []
        for label, (Xt, yt, extra) in treatments.items():
            model = models.xgboost_classifier(**extra)
            t0 = time.time()
            model.fit(Xt, yt)
            p = models.predict_proba_in_batches(model, splits["test"][0])
            mets = models.classification_metrics(y_test_t, (p >= 0.5).astype(int), p)
            rows.append({
                "target": target, "treatment": label, "train_rows": int(Xt.shape[0]),
                "train_positive_rate": float(yt.mean()),
                "test_positive_rate": float(y_test_t.mean()),
                "fit_s": round(time.time() - t0, 1), **mets,
            })
            print(f"  {label:<22} F1 {mets['f1']:.4f}  PR-AUC {mets['pr_auc']:.4f}  "
                  f"recall {mets['recall']:.4f}", flush=True)
        return pd.DataFrame(rows)

    imb = pd.concat(
        [imbalance_study(config.CLF_TARGET), imbalance_study(config.CLF_TARGET_RARE)],
        ignore_index=True,
    )
    imb.to_csv(config.TABLE_DIR / "classification_imbalance.csv", index=False)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    titles = {
        config.CLF_TARGET: ("Balanced label: generous tip", "nothing to correct"),
        config.CLF_TARGET_RARE: ("Imbalanced label: no tip at all", "roughly 13:1"),
    }
    for ax, target in zip(axes, (config.CLF_TARGET, config.CLF_TARGET_RARE)):
        sub = imb[imb["target"] == target].reset_index(drop=True)
        x = np.arange(len(sub))
        for i, metric in enumerate(["precision", "recall", "f1", "pr_auc"]):
            bars = ax.bar(x + i * 0.2, sub[metric], width=0.18,
                          color=viz.SERIES[i], label=metric)
            viz.bar_labels(ax, bars, "{:.2f}", selective=None)
        ax.set_xticks(x + 0.3, sub["treatment"], rotation=18)
        head, sub_t = titles[target]
        viz.titled(ax, head,
                   f"{sub_t}; identical {args.imbalance_rows:,}-row sample in every bar")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("score")
    axes[1].legend(loc="upper right", ncols=2)
    fig.tight_layout()
    viz.save(fig, "fig22_imbalance_treatments")

    # ------------------------------------------------ diagnostics + threshold
    sweep = evaluate.threshold_sweep(splits["valid"][1], proba_valid)
    sweep.to_csv(config.TABLE_DIR / "classification_threshold_sweep.csv", index=False)
    best_t = evaluate.plot_threshold_sweep(sweep, "fig23_threshold_sweep")
    print(f"\nF1-optimal threshold chosen on validation: {best_t:.3f}")

    evaluate.plot_classification_diagnostics(
        splits["test"][1], proba_test, "fig24_classification_diagnostics",
        model_label=best_name, threshold=best_t,
    )

    tuned = models.classification_metrics(
        splits["test"][1], (proba_test >= best_t).astype(int), proba_test
    )
    default = models.classification_metrics(
        splits["test"][1], (proba_test >= 0.5).astype(int), proba_test
    )
    pd.DataFrame(
        [{"threshold": 0.5, "chosen_on": "default", **default},
         {"threshold": best_t, "chosen_on": "validation F1", **tuned}]
    ).to_csv(config.TABLE_DIR / "classification_threshold_choice.csv", index=False)
    print(f"  default 0.5   -> F1 {default['f1']:.4f}")
    print(f"  tuned {best_t:.3f} -> F1 {tuned['f1']:.4f}")

    imp = evaluate.plot_feature_importance(best, feature_cols, "fig25_classification_importance")
    imp.to_csv(config.TABLE_DIR / "classification_importance.csv", index=False)

    with open(config.MODEL_DIR / "best_classifier.pkl", "wb") as fh:
        pickle.dump({"model": best, "features": feature_cols, "threshold": best_t,
                     "spec_name": best_name}, fh)
    print("\nClassification stage complete.")


if __name__ == "__main__":
    main()
