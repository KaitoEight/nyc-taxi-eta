#!/usr/bin/env python
"""
Stage 11 - four follow-ups demanded by an external review.

**A. Audit the `no_tip` model's 99.2% precision.** Predicting that a human will
leave nothing, at 99.2% precision, is not a believable behavioural result. Either
a feature leaks the answer or the model has isolated a deterministic cluster of
records. This prints the gain-ranked features and then profiles the trips the
model is confident about, so the cause is named rather than guessed at.

**B. Slice the 2025 error by congestion-charge zone.** Manhattan's CBD tolling
began in January 2025 and is the leading candidate for the residual negative
bias. The `cbd_congestion_fee` column itself is post-trip and is not in the
modelling table, so the slice uses the geometric CBD flags instead, which are
known at pickup and mean the same thing.

**C. Test whether L2 only beat L1 by luck.** The claim is that squared error won
on MAE purely because 2025 drifted upwards, so its natural positive bias on a
right-skewed target happened to cancel the drift. If that is right, L2's
advantage must be smaller on 2024 - a year closer to the training distribution -
than on 2025. Both are scored.

**D. Normalised conformal intervals.** The constant correction from stage 9
raises overall coverage but leaves long trips under-covered (74.5% at 20+ miles),
because uncertainty grows with trip length. Scaling the conformity score by each
trip's own predicted interval width makes the correction proportional instead of
additive.

    python scripts/11_review_followups.py

Outputs: artifacts/tables/audit_{no_tip_importance,no_tip_profile,cbd_slice,
         objective_by_year,normalised_conformal}.csv
         artifacts/figures/fig29_review_followups.png
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, features, models, viz  # noqa: E402


# --------------------------------------------------------------------------- #
def audit_no_tip(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== A. why is `no_tip` precision 0.992? ===", flush=True)
    frames = {}
    for split in ("train", "test"):
        df = datasets.load_split(split)
        frames[split] = features.add_classification_target(df.lazy()).collect()

    feature_cols = [c for c in config.CLF_FEATURES if c in frames["train"].columns]
    X_tr, y_tr = datasets.to_xy(frames["train"], feature_cols, config.CLF_TARGET_RARE)
    X_te, y_te = datasets.to_xy(frames["test"], feature_cols, config.CLF_TARGET_RARE)
    X_tr = np.nan_to_num(X_tr); X_te = np.nan_to_num(X_te)
    X_tr, y_tr = models.subsample(X_tr, y_tr.astype(int), args.rows, config.RANDOM_STATE)

    model = models.xgboost_classifier()
    model.fit(X_tr, y_tr)
    proba = models.predict_proba_in_batches(model, X_te)
    pred = (proba >= 0.5).astype(int)
    y_te = y_te.astype(int)
    mets = models.classification_metrics(y_te, pred, proba)
    print(f"  reproduced: precision {mets['precision']:.4f}  recall {mets['recall']:.4f}  "
          f"PR-AUC {mets['pr_auc']:.4f}")

    gain, kind = evaluate.gain_importances(model, feature_cols)
    importance = (
        pd.DataFrame({"feature": feature_cols, kind: gain})
        .sort_values(kind, ascending=False).reset_index(drop=True)
    )
    importance["share_%"] = 100 * importance[kind] / importance[kind].sum()
    print("\n  top 10 features by gain:")
    print(importance.head(10).to_string(index=False))

    # Who are the trips the model is confident about?
    flagged = pred == 1
    test = frames["test"]
    profile_cols = ["ratecode_std", "ratecode_jfk", "ratecode_negotiated",
                    "ratecode_missing", "vendor_id", "is_airport_trip",
                    "fare_amount", "trip_distance", "trip_duration_min",
                    "passenger_count", "store_and_fwd"]
    rows = []
    for col in profile_cols:
        if col not in test.columns:
            continue
        v = test[col].to_numpy().astype(float)
        rows.append({
            "feature": col,
            "mean_flagged": float(np.nanmean(v[flagged])),
            "mean_rest": float(np.nanmean(v[~flagged])),
            "mean_true_no_tip": float(np.nanmean(v[y_te == 1])),
        })
    profile = pd.DataFrame(rows)
    profile["ratio_flagged_to_rest"] = profile["mean_flagged"] / profile["mean_rest"].replace(0, np.nan)
    print(f"\n  the model flags {flagged.sum():,} of {len(y_te):,} test trips "
          f"({100 * flagged.mean():.2f}%); {y_te.sum():,} are truly no-tip")
    print(profile.round(4).to_string(index=False))
    return importance, profile


# --------------------------------------------------------------------------- #
def slice_by_cbd(args) -> pd.DataFrame:
    print("\n=== B. 2025 error inside vs outside the Manhattan CBD ===", flush=True)
    with open(config.MODEL_DIR / "tuned_regressor_B.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    feature_cols = bundle["features"]
    needed = sorted(set(feature_cols) | {config.REG_TARGET, "pu_in_congestion_zone",
                                         "do_in_congestion_zone", "is_airport_trip"})
    test = datasets.load_split("test", columns=needed)
    X, y = datasets.to_xy(test, feature_cols, config.REG_TARGET)
    pred = np.clip(models.predict_in_batches(bundle["model"], X), 0, None)

    pu = test["pu_in_congestion_zone"].to_numpy().astype(bool)
    do = test["do_in_congestion_zone"].to_numpy().astype(bool)
    groups = {
        "both ends in the CBD": pu & do,
        "one end in the CBD": pu ^ do,
        "neither end in the CBD": ~pu & ~do,
        "airport trips": test["is_airport_trip"].to_numpy().astype(bool),
    }
    rows = []
    for label, mask in groups.items():
        if mask.sum() < 1000:
            continue
        m = models.regression_metrics(y[mask], pred[mask])
        rows.append({"slice": label, "n": int(mask.sum()),
                     "share_%": 100 * float(mask.mean()), **m})
        print(f"  {label:<24} n={mask.sum():>9,}  MAE {m['MAE']:.3f}  "
              f"bias {m['bias_min']:+.3f}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def objective_by_year(args) -> pd.DataFrame:
    print("\n=== C. is L2's win over L1 just luck from the upward drift? ===", flush=True)
    feature_cols = config.FEATURES_SCENARIO_B
    needed = sorted(set(feature_cols) | {config.REG_TARGET})
    splits = {s: datasets.load_split(s, columns=needed) for s in ("train", "valid", "test")}
    mats = {s: datasets.to_xy(df, feature_cols, config.REG_TARGET) for s, df in splits.items()}
    Xs, ys = models.subsample(*mats["train"], args.rows, config.RANDOM_STATE)

    rows = []
    for label, obj in [("L1 absolute error", "reg:absoluteerror"),
                       ("L2 squared error", "reg:squarederror")]:
        m = models.xgboost_regressor(objective=obj, n_estimators=500)
        m.fit(Xs, ys)
        for split in ("valid", "test"):
            X, y = mats[split]
            mets = models.regression_metrics(y, models.predict_in_batches(m, X))
            rows.append({"objective": label, "split": split,
                         "year": 2024 if split == "valid" else 2025, **mets})
            print(f"  {label:<20} {split:<6} MAE {mets['MAE']:.4f}  "
                  f"bias {mets['bias_min']:+.4f}", flush=True)
        del m
    df = pd.DataFrame(rows)
    piv = df.pivot(index="split", columns="objective", values="MAE")
    piv["L2_advantage_min"] = piv["L1 absolute error"] - piv["L2 squared error"]
    print("\n  L2's MAE advantage, by year:")
    print(piv.round(4).to_string())
    return df


# --------------------------------------------------------------------------- #
def normalised_conformal(args) -> pd.DataFrame:
    print("\n=== D. constant vs width-scaled conformal correction ===", flush=True)
    with open(config.MODEL_DIR / "quantile_models.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    feature_cols = bundle["features"]
    lo_m, hi_m = bundle["models"][0.1], bundle["models"][0.9]

    needed = sorted(set(feature_cols) | {config.REG_TARGET, "trip_distance"})
    valid = datasets.load_split("valid", columns=needed)
    test = datasets.load_split("test", columns=needed)
    Xc, yc = datasets.to_xy(valid, feature_cols, config.REG_TARGET)
    Xt, yt = datasets.to_xy(test, feature_cols, config.REG_TARGET)

    lo_c = np.clip(models.predict_in_batches(lo_m, Xc), 0, None)
    hi_c = np.clip(models.predict_in_batches(hi_m, Xc), 0, None)
    lo_t = np.clip(models.predict_in_batches(lo_m, Xt), 0, None)
    hi_t = np.clip(models.predict_in_batches(hi_m, Xt), 0, None)

    alpha = 0.20
    n = yc.size
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)

    # constant correction (stage 9)
    q_const = float(np.quantile(np.maximum(lo_c - yc, yc - hi_c), level, method="higher"))
    # width-scaled correction: the score is measured in units of the trip's own
    # predicted interval width, so the correction grows with the uncertainty.
    w_c = np.maximum(hi_c - lo_c, 1e-6)
    q_norm = float(np.quantile(np.maximum(lo_c - yc, yc - hi_c) / w_c, level, method="higher"))
    w_t = np.maximum(hi_t - lo_t, 1e-6)

    variants = {
        "raw quantile models": (lo_t, hi_t),
        f"constant correction (q={q_const:.3f} min)": (np.clip(lo_t - q_const, 0, None),
                                                       hi_t + q_const),
        f"width-scaled correction (q={q_norm:.4f} x width)":
            (np.clip(lo_t - q_norm * w_t, 0, None), hi_t + q_norm * w_t),
    }

    bands = evaluate.distance_bands(test["trip_distance"].to_numpy())
    order = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    rows = []
    for label, (lo, hi) in variants.items():
        covered = (yt >= lo) & (yt <= hi)
        rec = {"variant": label, "overall_coverage": float(covered.mean()),
               "mean_width_min": float((hi - lo).mean())}
        per_band = pd.DataFrame({"band": bands, "c": covered}).groupby("band")["c"].mean()
        for b in order:
            rec[b] = float(per_band.get(b, np.nan))
        rec["worst_band_coverage"] = float(np.nanmin([rec[b] for b in order]))
        rows.append(rec)
        print(f"  {label:<44} coverage {rec['overall_coverage']:.4f}  "
              f"worst band {rec['worst_band_coverage']:.4f}  "
              f"width {rec['mean_width_min']:.2f}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=2_000_000)
    args = ap.parse_args()
    viz.use_house_style()

    importance, profile = audit_no_tip(args)
    importance.to_csv(config.TABLE_DIR / "audit_no_tip_importance.csv", index=False)
    profile.to_csv(config.TABLE_DIR / "audit_no_tip_profile.csv", index=False)

    cbd = slice_by_cbd(args)
    cbd.to_csv(config.TABLE_DIR / "audit_cbd_slice.csv", index=False)

    obj = objective_by_year(args)
    obj.to_csv(config.TABLE_DIR / "audit_objective_by_year.csv", index=False)

    conf = normalised_conformal(args)
    conf.to_csv(config.TABLE_DIR / "audit_normalised_conformal.csv", index=False)

    # ----------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    top = importance.head(10).iloc[::-1]
    bars = ax.barh(top["feature"], top["share_%"], color=viz.SERIES[0], height=0.65)
    for b, v in zip(bars, top["share_%"]):
        ax.annotate(f"{v:.1f}%", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)
    viz.titled(ax, "What drives the `no tip` model", "share of total split gain")
    ax.set_xlabel("% of gain")

    ax = axes[1]
    bars = ax.barh(cbd["slice"], cbd["bias_min"], color=viz.SERIES[1], height=0.6)
    for b, v in zip(bars, cbd["bias_min"]):
        ax.annotate(f"{v:+.2f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(-28 if v < 0 else 4, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=viz.INK_SECONDARY)
    ax.axvline(0, color=viz.INK_MUTED, linewidth=1)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)
    viz.titled(ax, "Where the 2025 shortfall lives",
               "mean residual in minutes, by congestion-zone slice")
    ax.set_xlabel("mean residual (minutes)")

    ax = axes[2]
    order = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    for i, (_, row) in enumerate(conf.iterrows()):
        ax.plot(order, [100 * row[b] for b in order], marker="o",
                color=viz.SERIES[i], label=row["variant"].split(" (")[0])
    ax.axhline(80, color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.3)
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(loc="lower left", fontsize=8)
    viz.titled(ax, "Coverage by trip length",
               "a width-scaled correction grows with the uncertainty it is correcting")
    ax.set_ylabel("% covered")

    fig.tight_layout()
    viz.save(fig, "fig29_review_followups")
    print("\nStage 11 complete.")


if __name__ == "__main__":
    main()
