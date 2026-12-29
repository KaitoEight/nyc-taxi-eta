#!/usr/bin/env python
"""
Stage 13 - does the new information actually help? Decided on 2024.

Six changes are tested, each one on its own and then stacked, against the
current best (XGBoost, 47 features, MAE 3.078 on 2025):

1. **route geometry** - detour ratio, distance residual, river crossing,
   per-airport direction flags, airport interactions;
2. **weather** - hourly precipitation, snow, temperature, wind;
3. **live traffic state** - causal rolling speed/pace/volume at zone, borough,
   city and airport-corridor level, plus congestion ratios;
4. **pace target** - predict minutes-per-mile weighted by distance, then
   multiply back, so the model no longer has to approximate a multiplication
   with staircase splits;
5. **time-decay weights** - exponentially down-weight older years, so the model
   fits recent, slower traffic rather than averaging nine years of it;
6. **Pseudo-Huber loss** - quadratic near zero (removing most of the median
   bias) and linear in the tail (keeping robustness to 3-hour jams).

**Every decision is made on the 2024 validation year.** The 2025 test year is
scored exactly once, at the end, for the configuration that won on 2024.

    python scripts/13_train_improved.py
    python scripts/13_train_improved.py --rows 4000000      # faster sweep

Outputs: artifacts/tables/improved_{sweep,final,slices}.csv
         artifacts/figures/fig30_improvement_path.png
         artifacts/models/final_regressor.pkl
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
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, models, traffic, viz  # noqa: E402

BASE = list(config.FEATURES_SCENARIO_B)


def load_aug(split: str, columns=None) -> pl.DataFrame:
    path = config.CACHE_DIR / f"{split}_aug.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/12 first")
    return pl.read_parquet(path, columns=list(columns) if columns else None)


def matrices(frames, feature_cols, target="trip_duration_min"):
    out = {}
    for split, df in frames.items():
        X = df.select(feature_cols).to_numpy().astype(np.float32)
        y = df[target].to_numpy().astype(np.float64)
        out[split] = (X, y)
    return out


def train_variant(frames, feature_cols, *, rows, target_mode="duration",
                  objective="reg:absoluteerror", decay=0.0, huber_slope=None,
                  seed=config.RANDOM_STATE):
    """
    Fit one configuration and return its predictions on validation and test.

    ``target_mode="pace"`` fits minutes-per-mile with distance as the sample
    weight, which makes the weighted objective on pace equivalent to the
    unweighted objective on duration - the model optimises the quantity we
    actually score, but in a space where the distance relationship is additive
    rather than multiplicative.
    """
    mats = matrices(frames, feature_cols)
    X_tr, y_tr = mats["train"]
    dist_tr = frames["train"]["trip_distance"].to_numpy().astype(np.float64)
    year_tr = frames["train"]["src_year"].to_numpy().astype(np.float64)

    idx = np.arange(X_tr.shape[0])
    if rows and rows < idx.size:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=rows, replace=False))
    X_fit = X_tr[idx]
    dist_fit = np.maximum(dist_tr[idx], 0.1)
    weight = np.ones(idx.size)

    if target_mode == "pace":
        y_fit = y_tr[idx] / dist_fit
        weight *= dist_fit
    else:
        y_fit = y_tr[idx]
    if decay > 0:
        weight *= np.exp(-decay * (2024.0 - year_tr[idx]))

    params = dict(objective=objective, n_estimators=600)
    if huber_slope is not None:
        params["huber_slope"] = huber_slope
    model = models.xgboost_regressor(**params)
    model.fit(X_fit, y_fit, sample_weight=weight)

    preds = {}
    for split in ("valid", "test"):
        X, _ = mats[split]
        p = models.predict_in_batches(model, X)
        if target_mode == "pace":
            p = p * np.maximum(frames[split]["trip_distance"].to_numpy(), 0.1)
        preds[split] = np.clip(p, 0, None)
    return model, preds, mats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=8_000_000)
    ap.add_argument("--final-rows", type=int, default=None,
                    help="rows for the final refit (default: all)")
    args = ap.parse_args()
    viz.use_house_style()
    t0 = time.time()

    all_new = traffic.ROUTE_FEATURES + traffic.WEATHER_FEATURES + traffic.TRAFFIC_FEATURES
    needed = sorted(set(BASE + all_new + ["trip_duration_min", "trip_distance",
                                          "src_year", "is_airport_trip",
                                          "pu_in_congestion_zone", "do_in_congestion_zone"]))
    frames = {s: load_aug(s, needed) for s in ("train", "valid", "test")}
    print(f"train {frames['train'].height:,} | valid {frames['valid'].height:,} "
          f"| test {frames['test'].height:,}")

    # The new columns contain genuine nulls where a window had no traffic at
    # all. XGBoost handles them natively, so they are left as NaN rather than
    # imputed with a number that would mean "the road was empty".
    FEATURE_SETS = {
        "base (47)": BASE,
        "+ route geometry": BASE + traffic.ROUTE_FEATURES,
        "+ weather": BASE + traffic.ROUTE_FEATURES + traffic.WEATHER_FEATURES,
        "+ live traffic": BASE + all_new,
    }

    sweep = []
    print("\n--- A. feature families, scored on 2024 ---", flush=True)
    for label, cols in FEATURE_SETS.items():
        cols = [c for c in cols if c in frames["train"].columns]
        t = time.time()
        _, preds, mats = train_variant(frames, cols, rows=args.rows)
        v = models.regression_metrics(mats["valid"][1], preds["valid"])
        sweep.append({"variant": label, "n_features": len(cols), "stage": "features",
                      **{f"valid_{k}": x for k, x in v.items()},
                      "fit_s": round(time.time() - t, 1)})
        print(f"  {label:<20} ({len(cols):3d} feat)  valid MAE {v['MAE']:.4f}  "
              f"bias {v['bias_min']:+.3f}  [{time.time() - t:.0f}s]", flush=True)

    best_cols = [c for c in FEATURE_SETS["+ live traffic"] if c in frames["train"].columns]

    print("\n--- B. target, loss and weighting, scored on 2024 ---", flush=True)
    RECIPES = {
        "L1 on duration (reference)": dict(),
        "L1 on pace, distance-weighted": dict(target_mode="pace"),
        "L2 on duration": dict(objective="reg:squarederror"),
        "Pseudo-Huber on duration": dict(objective="reg:pseudohubererror", huber_slope=2.0),
        "Pseudo-Huber on pace": dict(target_mode="pace",
                                     objective="reg:pseudohubererror", huber_slope=1.5),
        "L2 on pace + time decay 0.15": dict(target_mode="pace",
                                             objective="reg:squarederror", decay=0.15),
        "L2 on pace + time decay 0.30": dict(target_mode="pace",
                                             objective="reg:squarederror", decay=0.30),
    }
    for label, kw in RECIPES.items():
        t = time.time()
        _, preds, mats = train_variant(frames, best_cols, rows=args.rows, **kw)
        v = models.regression_metrics(mats["valid"][1], preds["valid"])
        sweep.append({"variant": label, "n_features": len(best_cols), "stage": "recipe",
                      **{f"valid_{k}": x for k, x in v.items()},
                      "fit_s": round(time.time() - t, 1)})
        print(f"  {label:<30} valid MAE {v['MAE']:.4f}  bias {v['bias_min']:+.3f}  "
              f"[{time.time() - t:.0f}s]", flush=True)

    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(config.TABLE_DIR / "improved_sweep.csv", index=False)

    # ------------------------------------------------------------------ final
    recipes = sweep_df[sweep_df["stage"] == "recipe"].sort_values("valid_MAE")
    winner = recipes.iloc[0]["variant"]
    print(f"\n--- C. winner on 2024: {winner} ---", flush=True)
    print("    refitting on the full training split, then scoring 2025 once", flush=True)

    model, preds, mats = train_variant(frames, best_cols, rows=args.final_rows,
                                       **RECIPES[winner])
    final_rows = []
    for split in ("valid", "test"):
        m = models.regression_metrics(mats[split][1], preds[split])
        final_rows.append({"split": split, "year": 2024 if split == "valid" else 2025,
                           "recipe": winner, "n_features": len(best_cols), **m})
        print(f"  {split:<6} MAE {m['MAE']:.4f}  RMSE {m['RMSE']:.3f}  R2 {m['R2']:.4f}  "
              f"within5 {m['within_5min_%']:.1f}%  bias {m['bias_min']:+.3f}", flush=True)
    final = pd.DataFrame(final_rows)
    final.to_csv(config.TABLE_DIR / "improved_final.csv", index=False)

    # Did the gain come at the expense of the worst slice?
    test = frames["test"]
    pu = test["pu_in_congestion_zone"].to_numpy().astype(bool)
    do = test["do_in_congestion_zone"].to_numpy().astype(bool)
    slices = {
        "airport trips": test["is_airport_trip"].to_numpy().astype(bool),
        "both ends in CBD": pu & do,
        "one end in CBD": pu ^ do,
        "neither end in CBD": ~pu & ~do,
    }
    rows = []
    for label, mask in slices.items():
        m = models.regression_metrics(mats["test"][1][mask], preds["test"][mask])
        rows.append({"slice": label, "n": int(mask.sum()), **m})
        print(f"  {label:<20} n={mask.sum():>9,}  MAE {m['MAE']:.3f}  "
              f"bias {m['bias_min']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "improved_slices.csv", index=False)

    with open(config.MODEL_DIR / "final_regressor.pkl", "wb") as fh:
        pickle.dump({"model": model, "features": best_cols, "recipe": winner,
                     "params": RECIPES[winner]}, fh)

    imp = evaluate.plot_feature_importance(model, best_cols, "fig31_final_importance",
                                           top_n=25)
    imp.to_csv(config.TABLE_DIR / "improved_importance.csv", index=False)

    # ----------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    feat = sweep_df[sweep_df["stage"] == "features"]
    bars = axes[0].bar(feat["variant"], feat["valid_MAE"], color=viz.SERIES[0], width=0.6)
    viz.bar_labels(axes[0], bars, "{:.3f}", selective=None)
    axes[0].tick_params(axis="x", labelrotation=18)
    viz.titled(axes[0], "What each new feature family buys",
               f"validation year 2024, {args.rows / 1e6:g}M training rows throughout")
    axes[0].set_ylabel("validation MAE (minutes)")

    rec = recipes.iloc[::-1]
    bars = axes[1].barh(rec["variant"], rec["valid_MAE"], color=viz.SERIES[2], height=0.6)
    for b, v in zip(bars, rec["valid_MAE"]):
        axes[1].annotate(f"{v:.3f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                         xytext=(3, 0), textcoords="offset points", va="center",
                         fontsize=8.5, color=viz.INK_SECONDARY)
    axes[1].grid(axis="x"); axes[1].grid(axis="y", visible=False)
    axes[1].tick_params(axis="y", labelsize=8.5)
    viz.titled(axes[1], "Target, loss and weighting",
               "all on the full feature set; chosen on 2024, never on 2025")
    axes[1].set_xlabel("validation MAE (minutes)")

    fig.tight_layout()
    viz.save(fig, "fig30_improvement_path")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
