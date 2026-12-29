"""
Evaluation, diagnostics and error analysis.

A single headline metric hides more than it reveals on this dataset: an ETA
model can post a respectable MAE while being systematically late for airport
runs, or while quietly degrading month by month as the city changes. Everything
here exists to break the aggregate number apart - by time, by geography, by trip
length, and by the kind of mistake being made.
"""
from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from . import config, models, viz


# --------------------------------------------------------------------------- #
# 1. Sliced metrics
# --------------------------------------------------------------------------- #
def slice_metrics(
    frame: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    by: str,
    *,
    min_count: int = 500,
) -> pd.DataFrame:
    """Regression metrics computed separately inside each level of ``by``."""
    df = pd.DataFrame({by: frame[by].to_numpy(), "y": y_true, "p": np.clip(y_pred, 0, None)})
    rows = []
    for level, g in df.groupby(by, observed=True):
        if len(g) < min_count:
            continue
        mets = models.regression_metrics(g["y"].to_numpy(), g["p"].to_numpy())
        rows.append({by: level, "n": len(g), **mets})
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


def distance_bands(distance: np.ndarray) -> np.ndarray:
    """Operationally meaningful trip-length buckets."""
    edges = [0, 1, 2, 3, 5, 10, 20, np.inf]
    labels = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    return pd.cut(distance, bins=edges, labels=labels, right=False).astype(str)


# --------------------------------------------------------------------------- #
# 2. Regression figures
# --------------------------------------------------------------------------- #
#: Metrics where a smaller number is a better model. Everything else (R2, F1,
#: AUC, accuracy, the "within" rates) is a score, where larger is better.
LOWER_IS_BETTER = {"MAE", "RMSE", "MedAE", "MAPE_%", "p90_abs_err", "fit_s"}


def plot_model_comparison(results: pd.DataFrame, name: str, *, metric: str = "MAE") -> None:
    """
    One grouped bar per model showing the metric on each split.

    Reading the three bars together is the point: a model whose validation bar
    is far below its test bar has not generalised across the year boundary.
    """
    splits = [s for s in ("train", "valid", "test") if f"{s}_{metric}" in results.columns]
    lower_better = metric in LOWER_IS_BETTER
    order = results.sort_values(f"{splits[-1]}_{metric}", ascending=lower_better)
    y = np.arange(len(order))
    height = 0.8 / len(splits)

    fig, ax = plt.subplots(figsize=(11, 0.62 * len(order) + 2.2))
    for i, split in enumerate(splits):
        vals = order[f"{split}_{metric}"].to_numpy()
        bars = ax.barh(y + i * height, vals, height=height * 0.88,
                       color=viz.SERIES[i], label=split)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=8, color=viz.INK_SECONDARY)
    ax.set_yticks(y + height * (len(splits) - 1) / 2, order["model"])
    ax.invert_yaxis()
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncols=len(splits))
    viz.titled(
        ax, f"Model comparison - {metric}",
        f"{'lower' if lower_better else 'higher'} is better; "
        "ordered by out-of-time test performance",
    )
    ax.set_xlabel(f"{metric} (minutes)" if metric in {"MAE", "RMSE", "MedAE"} else metric)
    fig.tight_layout()
    viz.save(fig, name)


def plot_prediction_diagnostics(
    y_true: np.ndarray, y_pred: np.ndarray, name: str, model_label: str
) -> None:
    """Predicted-vs-actual density, residual distribution and residual drift."""
    y_pred = np.clip(y_pred, 0, None)
    resid = y_pred - y_true

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    lim = 90
    hb = ax.hexbin(y_true, y_pred, gridsize=70, extent=(0, lim, 0, lim),
                   bins="log", cmap=viz.SEQ_BLUE, mincnt=1, linewidths=0)
    ax.plot([0, lim], [0, lim], color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    cb = fig.colorbar(hb, ax=ax, pad=0.012, fraction=0.045)
    cb.outline.set_visible(False)
    cb.set_label("log10 trips", color=viz.INK_SECONDARY, fontsize=9)
    ax.grid(False)
    viz.titled(ax, "Predicted vs actual duration", f"{model_label}, test year")
    ax.set_xlabel("actual (minutes)"); ax.set_ylabel("predicted (minutes)")

    ax = axes[1]
    ax.hist(np.clip(resid, -30, 30), bins=120, color=viz.SERIES[0], alpha=0.9)
    ax.axvline(0, color=viz.INK_MUTED, linewidth=1.2)
    ax.axvline(resid.mean(), color=viz.SERIES[1], linestyle=(0, (4, 3)), linewidth=1.4)
    ax.annotate(f"mean bias {resid.mean():+.2f} min", (resid.mean(), ax.get_ylim()[1] * 0.9),
                xytext=(8, 0), textcoords="offset points", fontsize=9, color=viz.INK_SECONDARY)
    viz.thousands(ax)
    viz.titled(ax, "Residual distribution", "predicted minus actual, clipped to +/-30 min")
    ax.set_xlabel("residual (minutes)"); ax.set_ylabel("trips")

    ax = axes[2]
    bins = np.array([0, 5, 10, 15, 20, 30, 45, 60, 90, 180])
    idx = np.digitize(y_true, bins) - 1
    centres, means, p10, p90 = [], [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() < 200:
            continue
        centres.append((bins[b] + bins[b + 1]) / 2)
        means.append(resid[m].mean())
        p10.append(np.percentile(resid[m], 10))
        p90.append(np.percentile(resid[m], 90))
    ax.fill_between(centres, p10, p90, color=viz.SERIES[0], alpha=0.16, lw=0,
                    label="10th-90th percentile")
    ax.plot(centres, means, color=viz.SERIES[0], marker="o", label="mean residual")
    ax.axhline(0, color=viz.INK_MUTED, linewidth=1.2)
    ax.legend(loc="lower left")
    viz.titled(ax, "Residual by actual trip length",
               "the model shortens long trips and lengthens short ones")
    ax.set_xlabel("actual duration (minutes)"); ax.set_ylabel("residual (minutes)")

    fig.tight_layout()
    viz.save(fig, name)


def plot_error_slices(
    frame: pl.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, name: str
) -> None:
    """Where the error concentrates: hour, borough, trip length, airport."""
    df = frame.to_pandas()
    df["abs_err"] = np.abs(np.clip(y_pred, 0, None) - y_true)
    df["band"] = distance_bands(df["trip_distance"].to_numpy())
    inv = {v: k for k, v in config.BOROUGH_CODES.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    g = df.groupby("pickup_hour")["abs_err"].mean()
    bars = ax.bar(g.index, g.values, color=viz.SERIES[0], width=0.78)
    viz.bar_labels(ax, bars, "{:.1f}", selective=2)
    viz.titled(ax, "Mean absolute error by hour", "errors peak in the afternoon rush")
    ax.set_xlabel("hour of pickup"); ax.set_ylabel("MAE (minutes)")
    ax.set_xticks(range(0, 24, 3))

    ax = axes[1]
    g = df.groupby("pu_borough_code")["abs_err"].agg(["mean", "size"])
    g = g[g["size"] > 500].sort_values("mean")
    labels = [inv.get(int(c), str(c)) for c in g.index]
    bars = ax.barh(labels, g["mean"], color=viz.SERIES[1], height=0.6)
    for b, v in zip(bars, g["mean"]):
        ax.annotate(f"{v:.1f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    viz.titled(ax, "Error by pickup borough", "minutes of mean absolute error")
    ax.set_xlabel("MAE (minutes)")

    ax = axes[2]
    order = ["<1 mi", "1-2", "2-3", "3-5", "5-10", "10-20", "20+ mi"]
    g = df.groupby("band")["abs_err"].mean().reindex(order).dropna()
    bars = ax.bar(g.index, g.values, color=viz.SERIES[2], width=0.72)
    viz.bar_labels(ax, bars, "{:.1f}")
    viz.titled(ax, "Error by trip length", "absolute error grows with distance")
    ax.set_xlabel("trip distance band"); ax.set_ylabel("MAE (minutes)")
    ax.tick_params(axis="x", labelrotation=30)

    fig.tight_layout()
    viz.save(fig, name)


def plot_temporal_degradation(
    frames: dict[str, pl.DataFrame], preds: dict[str, np.ndarray], name: str
) -> None:
    """Monthly MAE across validation and test - does the model decay with time?"""
    rows = []
    for split, frame in frames.items():
        y = frame[config.REG_TARGET].to_numpy()
        p = np.clip(preds[split], 0, None)
        months = frame.select(
            (pl.col("src_year").cast(pl.Utf8) + "-" + pl.col("src_month").cast(pl.Utf8).str.zfill(2))
        ).to_series().to_numpy()
        for month in np.unique(months):
            m = months == month
            rows.append({"split": split, "month": month, "MAE": float(np.abs(p[m] - y[m]).mean())})
    df = pd.DataFrame(rows).sort_values("month")
    df["date"] = pd.to_datetime(df["month"] + "-01")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (split, g) in enumerate(df.groupby("split")):
        ax.plot(g["date"], g["MAE"], color=viz.SERIES[i], marker="o", label=split)
    ax.legend(loc="upper left", ncols=2)
    viz.titled(ax, "Monthly error after deployment",
               "model fitted on 2017-2023 only; each point is one unseen month")
    ax.set_xlabel("month"); ax.set_ylabel("MAE (minutes)")
    fig.tight_layout()
    viz.save(fig, name)
    return df


def gain_importances(model, feature_names: Sequence[str]) -> tuple[np.ndarray, str]:
    """
    Total split gain per feature, extracted in whichever way the library offers.

    The three boosting libraries disagree on both the API and the default
    importance type, and the defaults are not comparable: LightGBM's
    ``feature_importances_`` counts splits, XGBoost's depends on a constructor
    argument, and scikit-learn reports impurity reduction. Asking each one for
    gain explicitly is what makes the resulting chart mean the same thing
    regardless of which model won.
    """
    # Unwrap the containers the model zoo may have placed around the estimator:
    # a scaling Pipeline, or the log-target wrapper used by the ETA models.
    while True:
        inner = getattr(model, "estimator_", None)          # LogTargetRegressor
        if inner is None and hasattr(model, "named_steps"):  # sklearn Pipeline
            inner = model.named_steps.get("model")
        if inner is None:
            break
        model = inner

    booster = getattr(model, "booster_", None)          # LightGBM
    if booster is not None:
        return np.asarray(booster.feature_importance(importance_type="gain"), float), "gain"

    if hasattr(model, "get_booster"):                    # XGBoost
        scores = model.get_booster().get_score(importance_type="gain")
        out = np.zeros(len(feature_names), dtype=float)
        for key, value in scores.items():
            # XGBoost labels features "f0", "f1", ... when fitted from a bare
            # array, and by name when fitted from a DataFrame.
            idx = int(key[1:]) if key.startswith("f") and key[1:].isdigit() \
                else list(feature_names).index(key)
            out[idx] = value
        return out, "gain"

    values = getattr(model, "feature_importances_", None)  # scikit-learn trees
    if values is not None:
        return np.asarray(values, dtype=float), "impurity reduction"

    coef = getattr(model, "coef_", None)                  # linear models
    if coef is not None:
        # The linear models in this project are always fitted behind a
        # StandardScaler, so the coefficients are already on a common scale and
        # their magnitudes are directly comparable.
        return np.abs(np.asarray(coef, dtype=float)).ravel(), "standardised |coefficient|"

    raise TypeError(f"{type(model).__name__} exposes no feature importances")


def plot_feature_importance(
    model, feature_names: Sequence[str], name: str, *, top_n: int = 20
) -> pd.DataFrame:
    """Rank features by total split gain (or impurity reduction, if that is all
    the fitted model can report)."""
    gain, kind = gain_importances(model, feature_names)
    imp = (
        pd.DataFrame({"feature": list(feature_names), "gain": np.asarray(gain, dtype=float)})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    top = imp.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 0.33 * len(top) + 1.8))
    share = 100 * top["gain"] / imp["gain"].sum()
    bars = ax.barh(top["feature"], share, color=viz.SERIES[0], height=0.66)
    for b, v in zip(bars, share):
        ax.annotate(f"{v:.1f}%", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    viz.titled(ax, f"Feature importance - top {top_n}", f"share of total {kind}")
    ax.set_xlabel(f"% of total {kind}")
    fig.tight_layout()
    viz.save(fig, name)
    return imp


def plot_shap_summary(
    model, X: np.ndarray, feature_names: Sequence[str], name: str, *, max_display: int = 18
) -> None:
    """
    SHAP beeswarm on a held-out subsample.

    Gain-based importance says *how often* a feature was useful; SHAP says in
    which direction it pushes an individual prediction, which is what a report
    needs in order to claim the model learnt something sensible.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    fig = plt.figure(figsize=(9, 0.42 * max_display + 2))
    shap.summary_plot(
        values, X, feature_names=list(feature_names),
        max_display=max_display, show=False, plot_size=None, color_bar=True,
    )
    plt.title("SHAP value distribution", loc="left", color=viz.INK, fontsize=12, fontweight="semibold")
    plt.xlabel("impact on predicted duration (minutes)", fontsize=10, color=viz.INK_SECONDARY)
    plt.tight_layout()
    viz.save(fig, name)


def plot_learning_curve(curve: pd.DataFrame, name: str) -> None:
    """MAE against training-set size - is more data still worth collecting?"""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, split in enumerate(["train", "valid", "test"]):
        col = f"{split}_MAE"
        if col in curve.columns:
            ax.plot(curve["n_rows"], curve[col], color=viz.SERIES[i], marker="o", label=split)
    ax.set_xscale("log")
    ax.legend(loc="upper right", ncols=3)
    viz.titled(ax, "Learning curve",
               "LightGBM, identical hyper-parameters, increasing training sample")
    ax.set_xlabel("training rows (log scale)"); ax.set_ylabel("MAE (minutes)")
    fig.tight_layout()
    viz.save(fig, name)


# --------------------------------------------------------------------------- #
# 3. Classification figures
# --------------------------------------------------------------------------- #
def plot_classification_diagnostics(
    y_true: np.ndarray, y_proba: np.ndarray, name: str, model_label: str, threshold: float = 0.5
) -> None:
    """Confusion matrix, ROC, precision-recall and probability calibration."""
    y_pred = (y_proba >= threshold).astype(int)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))

    ax = axes[0]
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    disp = ConfusionMatrixDisplay(cm, display_labels=["standard tip", "generous tip"])
    disp.plot(ax=ax, cmap=viz.SEQ_BLUE, colorbar=False, values_format=".3f")
    for txt in disp.text_.ravel():
        txt.set_fontsize(11)
    ax.grid(False)
    viz.titled(ax, "Confusion matrix", f"{model_label}; row-normalised, threshold {threshold:.2f}")
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")

    ax = axes[1]
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    from sklearn.metrics import auc

    ax.plot(fpr, tpr, color=viz.SERIES[0], label=f"model (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
            label="random")
    ax.legend(loc="lower right")
    viz.titled(ax, "ROC curve")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")

    ax = axes[2]
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    base = y_true.mean()
    ax.plot(rec, prec, color=viz.SERIES[1], label="model")
    ax.axhline(base, color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
               label=f"base rate ({base:.2f})")
    ax.legend(loc="lower left")
    viz.titled(ax, "Precision-recall curve", "the honest view under class imbalance")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")

    ax = axes[3]
    frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=20, strategy="quantile")
    ax.plot(mean_pred, frac_pos, color=viz.SERIES[2], marker="o", label="model")
    ax.plot([0, 1], [0, 1], color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
            label="perfect calibration")
    ax.legend(loc="upper left")
    viz.titled(ax, "Calibration", "are the predicted probabilities believable?")
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed frequency")

    fig.tight_layout()
    viz.save(fig, name)


def threshold_sweep(y_true: np.ndarray, y_proba: np.ndarray) -> pd.DataFrame:
    """Precision, recall and F1 across the whole decision threshold range."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        pred = (y_proba >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
                "predicted_positive_rate": float(pred.mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_sweep(sweep: pd.DataFrame, name: str) -> float:
    """Plot the sweep and return the F1-optimal threshold."""
    best = sweep.loc[sweep["f1"].idxmax()]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, col in enumerate(["precision", "recall", "f1"]):
        ax.plot(sweep["threshold"], sweep[col], color=viz.SERIES[i], label=col)
        ax.annotate(col, (sweep["threshold"].iloc[-1], sweep[col].iloc[-1]),
                    xytext=(5, 0), textcoords="offset points", fontsize=9,
                    color=viz.INK_SECONDARY)
    ax.axvline(best["threshold"], color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.annotate(f"best F1 {best['f1']:.3f}\nat t = {best['threshold']:.3f}",
                (best["threshold"], 0.1), xytext=(8, 0), textcoords="offset points",
                fontsize=9, color=viz.INK_SECONDARY)
    ax.legend(loc="lower left", ncols=3)
    viz.titled(ax, "Decision threshold sweep",
               "0.5 is an arbitrary default; the operating point should be chosen, not inherited")
    ax.set_xlabel("decision threshold"); ax.set_ylabel("score")
    fig.tight_layout()
    viz.save(fig, name)
    return float(best["threshold"])
