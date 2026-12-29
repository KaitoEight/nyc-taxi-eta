#!/usr/bin/env python
"""
Stage 9 - conformalised quantile regression.

Stage 8 fitted quantile models at tau = 0.1 / 0.5 / 0.9. Their nominal 80%
interval covered 77.8% of the 2025 trips: close, but the shortfall is real and a
dispatcher quoting an "80% of the time" promise would miss it.

Conformalised Quantile Regression (Romano, Patterson and Candes, 2019) fixes
that without retraining. On a calibration set the model has not been fitted on,
compute the conformity score

    E_i = max(q_lo(x_i) - y_i,  y_i - q_hi(x_i))

- how far outside its own interval each trip fell, negative when inside. Take
the (1-alpha) empirical quantile of those scores, Q, and widen every interval to
[q_lo - Q, q_hi + Q]. Under exchangeability this guarantees coverage of at least
1-alpha on new data.

**That assumption does not hold here, and saying so is the point.** The
calibration set is 2024 and the test set is 2025: different years, measurably
different traffic. The guarantee is therefore void. What this script does is
measure how close the method still gets when its own assumption is violated,
which is a far more useful result than quoting a theorem that does not apply.

    python scripts/09_conformal_quantile.py

Outputs: artifacts/tables/conformal_{coverage,by_band,by_month}.csv
         artifacts/figures/fig27_conformal_quantile.png
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, evaluate, models, viz  # noqa: E402

ALPHA = 0.20          # target miscoverage -> nominal 80% interval
TAU_LO, TAU_HI = 0.1, 0.9


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    The finite-sample conformal correction.

    The index is ceil((n + 1) * (1 - alpha)) / n rather than the plain
    (1 - alpha) quantile: the extra +1 accounts for the test point itself,
    which is what makes the coverage guarantee exact rather than asymptotic.
    """
    n = scores.size
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()

    viz.use_house_style()

    with open(config.MODEL_DIR / "quantile_models.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    feature_cols = bundle["features"]
    lo_model, hi_model = bundle["models"][TAU_LO], bundle["models"][TAU_HI]

    needed = sorted(set(feature_cols) | {config.REG_TARGET, "trip_distance",
                                         "src_year", "src_month"})
    valid = datasets.load_split("valid", columns=needed)   # 2024: calibration
    test = datasets.load_split("test", columns=needed)     # 2025: evaluation

    X_cal, y_cal = datasets.to_xy(valid, feature_cols, config.REG_TARGET)
    X_test, y_test = datasets.to_xy(test, feature_cols, config.REG_TARGET)

    # ---- raw (unconformalised) intervals ---------------------------------
    lo_cal = np.clip(models.predict_in_batches(lo_model, X_cal), 0, None)
    hi_cal = np.clip(models.predict_in_batches(hi_model, X_cal), 0, None)
    lo_test = np.clip(models.predict_in_batches(lo_model, X_test), 0, None)
    hi_test = np.clip(models.predict_in_batches(hi_model, X_test), 0, None)

    # ---- calibrate on 2024, apply to 2025 --------------------------------
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    q_hat = conformal_quantile(scores, args.alpha)
    lo_conf = np.clip(lo_test - q_hat, 0, None)
    hi_conf = hi_test + q_hat

    def summarise(lo, hi, label):
        covered = (y_test >= lo) & (y_test <= hi)
        width = hi - lo
        return {
            "interval": label,
            "nominal_coverage": 1 - args.alpha,
            "empirical_coverage": float(covered.mean()),
            "mean_width_min": float(width.mean()),
            "median_width_min": float(np.median(width)),
            "below_interval_%": float((y_test < lo).mean() * 100),
            "above_interval_%": float((y_test > hi).mean() * 100),
        }

    rows = [summarise(lo_test, hi_test, "raw quantile models"),
            summarise(lo_conf, hi_conf, "conformalised on 2024")]
    # A sanity reference: calibrating on the test year itself is cheating, but
    # it shows how much of the residual gap is the year change rather than the
    # method. It is reported as a diagnostic, never as a result.
    q_oracle = conformal_quantile(np.maximum(lo_test - y_test, y_test - hi_test), args.alpha)
    rows.append(summarise(np.clip(lo_test - q_oracle, 0, None), hi_test + q_oracle,
                          "oracle: calibrated on 2025 (cheating, for reference)"))

    coverage = pd.DataFrame(rows)
    coverage.to_csv(config.TABLE_DIR / "conformal_coverage.csv", index=False)
    print(f"conformal correction q_hat = {q_hat:.3f} minutes "
          f"(calibrated on {y_cal.size:,} trips from 2024)\n")
    print(coverage.round(4).to_string(index=False))

    # ---- does coverage hold across trip lengths and months? --------------
    bands = evaluate.distance_bands(test["trip_distance"].to_numpy())
    order = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    by_band = (
        pd.DataFrame({
            "band": bands,
            "raw": (y_test >= lo_test) & (y_test <= hi_test),
            "conformal": (y_test >= lo_conf) & (y_test <= hi_conf),
            "width_conformal": hi_conf - lo_conf,
        })
        .groupby("band")
        .agg(n=("raw", "size"), raw_coverage=("raw", "mean"),
             conformal_coverage=("conformal", "mean"),
             mean_width=("width_conformal", "mean"))
        .reindex(order).dropna().reset_index()
    )
    by_band.to_csv(config.TABLE_DIR / "conformal_by_band.csv", index=False)
    print("\n" + by_band.round(4).to_string(index=False))

    month = test["src_month"].to_numpy()
    by_month = (
        pd.DataFrame({
            "month": month,
            "raw": (y_test >= lo_test) & (y_test <= hi_test),
            "conformal": (y_test >= lo_conf) & (y_test <= hi_conf),
        })
        .groupby("month")
        .agg(raw_coverage=("raw", "mean"), conformal_coverage=("conformal", "mean"))
        .reset_index()
    )
    by_month.to_csv(config.TABLE_DIR / "conformal_by_month.csv", index=False)

    # ----------------------------------------------------------------- plot
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax = axes[0]
    labels = ["raw\nquantile models", "conformalised\non 2024"]
    values = [100 * coverage.loc[0, "empirical_coverage"],
              100 * coverage.loc[1, "empirical_coverage"]]
    bars = ax.bar(labels, values, color=[viz.SERIES[0], viz.SERIES[2]], width=0.55)
    viz.bar_labels(ax, bars, "{:.1f}%", selective=None)
    ax.axhline(100 * (1 - args.alpha), color=viz.INK_MUTED,
               linestyle=(0, (4, 3)), linewidth=1.3)
    ax.annotate(f"target {100 * (1 - args.alpha):.0f}%", (1.45, 100 * (1 - args.alpha)),
                xytext=(0, 5), textcoords="offset points", ha="right",
                fontsize=9, color=viz.INK_SECONDARY)
    ax.set_ylim(0, 100)
    viz.titled(ax, "Coverage on the unseen 2025 year",
               f"calibration widened every interval by {q_hat:.2f} minutes")
    ax.set_ylabel("% of trips inside the interval")

    ax = axes[1]
    x = np.arange(len(by_band))
    ax.bar(x - 0.2, 100 * by_band["raw_coverage"], 0.38,
           color=viz.SERIES[0], label="raw")
    ax.bar(x + 0.2, 100 * by_band["conformal_coverage"], 0.38,
           color=viz.SERIES[2], label="conformalised")
    ax.axhline(100 * (1 - args.alpha), color=viz.INK_MUTED,
               linestyle=(0, (4, 3)), linewidth=1.3)
    ax.set_xticks(x, by_band["band"], rotation=30)
    ax.legend(loc="lower left", ncols=2)
    viz.titled(ax, "Coverage by trip length",
               "the correction is a constant, so short trips gain most")
    ax.set_ylabel("% covered")

    ax = axes[2]
    ax.plot(by_month["month"], 100 * by_month["raw_coverage"],
            color=viz.SERIES[0], marker="o", label="raw")
    ax.plot(by_month["month"], 100 * by_month["conformal_coverage"],
            color=viz.SERIES[2], marker="o", label="conformalised")
    ax.axhline(100 * (1 - args.alpha), color=viz.INK_MUTED,
               linestyle=(0, (4, 3)), linewidth=1.3)
    ax.set_xticks(range(1, 13))
    ax.legend(loc="lower left", ncols=2)
    viz.titled(ax, "Coverage month by month through 2025",
               "a flat line would mean the calibration is still valid late in the year")
    ax.set_xlabel("month of 2025"); ax.set_ylabel("% covered")

    fig.tight_layout()
    viz.save(fig, "fig27_conformal_quantile")
    print("\nConformal stage complete.")


if __name__ == "__main__":
    main()
