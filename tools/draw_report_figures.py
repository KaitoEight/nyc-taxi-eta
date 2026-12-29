#!/usr/bin/env python
"""
Draw the report's charts at the size at which they are printed.

The notebook's charts are made for a screen, so their text is too small on an
A4 page. This script redraws them with the same data. Model scores are read
from the executed notebook. Two charts need predictions for single trips, so
the final XGBoost model and the three quantile models are fitted again with the
notebook's own code, and the script stops if their scores differ from the ones
the notebook printed.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python tools/draw_report_figures.py
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "CMP6202_NYC_Taxi.ipynb"
OUT = ROOT / "artifacts" / "report_figs"

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
INK, MUTED = "#191919", "#555555"
W = 6.2                                 # printed width in inches

READABLE = {
    "pair_hist_duration_med": "Median duration of the zone pair",
    "trip_distance": "Trip distance",
    "expected_duration_hist": "Expected duration (distance / speed)",
    "log_trip_distance": "Trip distance (log)",
    "air_speed_15": "Airport-corridor speed, last 15 min",
    "air_pace_15": "Airport-corridor pace, last 15 min",
    "city_speed_15": "City speed, last 15 min",
    "zone_speed_30": "Zone speed, last 30 min",
    "pair_distance_residual": "Distance minus the pair's usual distance",
    "air_speed_30": "Airport-corridor speed, last 30 min",
}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.7, "axes.axisbelow": True,
        "savefig.dpi": 220,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  " + name, flush=True)


# ------------------------------------------------------------ notebook access
CELLS = json.loads(NOTEBOOK.read_text())["cells"]


def cell(phrase):
    hits = [c for c in CELLS if c["cell_type"] == "code" and phrase in "".join(c["source"])]
    if len(hits) != 1:
        raise SystemExit(f"expected one cell containing {phrase!r}, found {len(hits)}")
    return hits[0]


def table(phrase):
    for o in cell(phrase)["outputs"]:
        html = o.get("data", {}).get("text/html")
        if html:
            return pd.read_html(io.StringIO("".join(html)), index_col=0)[0]
    raise SystemExit(f"no table under {phrase!r}")


def run(ns, *phrases):
    for ph in phrases:
        exec("".join(cell(ph)["source"]), ns)


def main():
    style()
    import os
    os.chdir(NOTEBOOK.parent)           # the notebook uses paths relative to itself
    ns = {"display": lambda *a: None}
    run(ns, "import xgboost as xgb", "def pick_device", "DATA_PATH =")
    df = ns["df"]
    plt.rcdefaults()                    # the notebook sets a seaborn style of its own
    style()

    # ------------------------------------------------------------ EDA charts
    audit = pd.read_csv(ROOT / "data" / "cleaning_audit_524M.csv").sort_values("pct_rejected")
    names = {"speed_plausible": "Average speed", "valid_zones": "Taxi zones",
             "distance_in_range": "Distance", "duration_in_range": "Duration",
             "passengers_in_range": "Passenger count", "fare_in_range": "Metered fare",
             "non_negative_charges": "Tip and tolls"}
    fig, ax = plt.subplots(figsize=(W, 2.5))
    bars = ax.barh([names[r] for r in audit["rule"]], audit["pct_rejected"], color=BLUE, height=0.62)
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8.5)
    ax.set_xlabel("raw rows that break the rule (%)")
    ax.set_xlim(0, 1.95)
    save(fig, "cleaning_audit.png")

    y = df["trip_duration_min"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.55))
    ax[0].hist(y, bins=np.arange(0, 91, 2), color=BLUE, edgecolor="white", linewidth=0.5,
               weights=np.full(len(y), 100 / len(y)))
    ax[0].axvline(y.median(), color=INK, linestyle="--", linewidth=1.2)
    ax[0].text(y.median() + 1.5, ax[0].get_ylim()[1] * 0.96, f"median {y.median():.1f} min",
               va="top", fontsize=8.5)
    ax[0].set(title="Trip duration", xlabel="minutes", ylabel="trips (%)")
    speed = df.groupby("pickup_hour")["avg_speed_mph"].mean()
    ax[1].bar(speed.index, speed, color=BLUE, width=0.75)
    ax[1].set(title="Mean speed by hour of pickup", xlabel="hour of day", ylabel="mph",
              xticks=range(0, 24, 4))
    save(fig, "duration_and_hour.png")

    m = df.groupby(["pickup_year", "pickup_month"]).agg(
        d=("trip_duration_min", "mean"), s=("avg_speed_mph", "mean")).reset_index()
    t = pd.to_datetime(dict(year=m.pickup_year, month=m.pickup_month, day=1))
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
    for a, col, title, unit in ((ax[0], "d", "Mean duration", "minutes"),
                                (ax[1], "s", "Mean speed", "mph")):
        a.plot(t, m[col], color=BLUE, linewidth=1.8)
        a.set(title=title, ylabel=unit)
        a.grid(axis="y")
        a.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    save(fig, "monthly_trend.png")

    boroughs = {0: "Manhattan", 1: "Brooklyn", 2: "Queens", 3: "Bronx", 4: "Staten Island"}
    b = df["pu_borough_code"].map(boroughs)
    pace = y / df["trip_distance"]
    order = pace.groupby(b).median().sort_values().index
    fig, ax = plt.subplots(figsize=(W, 2.5))
    bp = ax.boxplot([pace[b == k].values for k in order], tick_labels=list(order), vert=False,
                    patch_artist=True, showfliers=False, widths=0.55,
                    medianprops=dict(color=INK, linewidth=1.6),
                    whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
    for p in bp["boxes"]:
        p.set(facecolor="#a9cbf5", edgecolor=BLUE)
    ax.set_xlabel("pace (minutes per mile)")
    save(fig, "pace_by_borough.png")

    s = df.sample(n=200_000, random_state=42)
    fig, ax = plt.subplots(figsize=(W * 0.86, 3.1))
    hb = ax.hexbin(s["trip_distance"], s["trip_duration_min"], gridsize=60,
                   extent=(0, 25, 0, 90), bins="log", cmap="Blues", mincnt=1)
    for mph, at in ((5, (7.1, 87)), (15, (22.0, 87)), (40, (24.6, 34))):
        ax.plot([0, 25], [0, 25 / mph * 60], color=ORANGE, linewidth=1.3)
        ax.text(*at, f"{mph} mph", ha="right", va="top" if mph < 40 else "center", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set(xlim=(0, 25), ylim=(0, 90), xlabel="trip distance (miles)", ylabel="duration (minutes)")
    fig.colorbar(hb, ax=ax, label="trips (log scale)")
    save(fig, "duration_vs_distance.png")

    # -------------------------------------------------- scores, as printed
    short = {"Ridge Regression": "Ridge", "KNN (200k sample)": "KNN"}
    start = table("results_df = pd.DataFrame(results)").set_index("Model").rename(index=short)
    tuned = table("tuned_df = pd.DataFrame(tuned_results)").set_index("Model").rename(index=short)
    fig, ax = plt.subplots(figsize=(W, 2.75))
    x = np.arange(len(start))
    for i, (col, label, c) in enumerate((("Train MAE", "train 2022–23 (seen)", BLUE),
                                         ("Valid MAE", "validation 2024", ORANGE),
                                         ("Test MAE", "test 2025", AQUA))):
        bars = ax.bar(x + (i - 1) * 0.28, start[col], 0.25, label=label, color=c)
        ax.bar_label(bars, fmt="%.2f", padding=1.5, fontsize=7)
    ax.set_xticks(x, start.index)
    ax.set(ylabel="MAE (minutes)", ylim=(0, 5.7))
    ax.legend(loc="upper left", ncol=3, columnspacing=1.2, handlelength=1.2)
    save(fig, "seen_vs_unseen.png")

    best = pd.DataFrame({"start": start["Test MAE"], "tuned": tuned["Test MAE"]})
    best = best.loc[best.min(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    pos = np.arange(len(best))
    for col, dy, c, label in (("start", 0.2, GREY, "starting settings"),
                              ("tuned", -0.2, BLUE, "tuned settings")):
        bars = ax.barh(pos + dy, best[col].fillna(0), 0.36, color=c, label=label)
        ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.2f}" for v in best[col]],
                     padding=-26, fontsize=8.5, color="white" if c == BLUE else INK)
    ax.set_yticks(pos, best.index)
    ax.set(xlabel="test MAE (minutes)", xlim=(0, 5))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    save(fig, "model_comparison.png")

    ab = table("def quick_xgb").set_index("feature set")
    base = ab.loc["base only", "Valid MAE"]
    d = pd.Series({"Route shape": ab.loc["+ route shape", "Valid MAE"] - base,
                   "Route shape + weather": ab.loc["+ weather", "Valid MAE"] - base,
                   "Route shape + live traffic": ab.loc["+ live traffic", "Valid MAE"] - base,
                   "All groups": ab.loc["everything", "Valid MAE"] - base})[::-1]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    bars = ax.barh(d.index, d, color=[BLUE if "live" in k else GREY for k in d.index], height=0.6)
    ax.bar_label(bars, labels=[f"{v:+.3f}".replace("-", "−") for v in d], padding=3, fontsize=8.5)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set(xlabel="change in validation MAE (minutes)", xlim=(-0.122, 0.02))
    save(fig, "feature_ablation.png")

    imp = None
    for o in cell("importance_type='total_gain'")["outputs"]:
        txt = "".join(o.get("data", {}).get("text/plain", []))
        if "pair_hist_duration_med" in txt:
            imp = pd.Series({a: float(v) for a, v in re.findall(r"^(\w+)\s+([\d.]+)$", txt, re.M)})
    imp = imp.head(10)[::-1]
    live = ("air_", "city_", "zone_", "boro_")
    fig, ax = plt.subplots(figsize=(W, 2.9))
    bars = ax.barh([READABLE[k] for k in imp.index], imp,
                   color=[ORANGE if k.startswith(live) else BLUE for k in imp.index], height=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax.set(xlabel="share of total gain (%)", xlim=(0, 55))
    ax.legend(handles=[matplotlib.patches.Patch(color=BLUE, label="trip and route history"),
                       matplotlib.patches.Patch(color=ORANGE, label="live traffic")],
              loc="lower right")
    save(fig, "feature_importance.png")

    # ------------------------------------ charts that need single predictions
    run(ns, "WEATHER = [", "TARGET = 'trip_duration_min'", "train = df[df['split'] == 'train']",
        "medians = train[ALL_FEATURES].median()")
    ns["FEATURES"] = F = ns["BASE"] + ns["ROUTE"] + ns["TRAFFIC"]
    assert len(F) == 97
    params = dict(subsample=0.7, n_estimators=400, min_child_weight=100, max_depth=12,
                  learning_rate=0.05, colsample_bytree=0.6)
    model = ns["xgb"].XGBRegressor(tree_method="hist", device=ns["DEVICE"], random_state=42,
                                   verbosity=0, **params)
    model.fit(ns["X_train"][F].values, ns["y_train"])
    ns["pred_final"] = pred = np.clip(model.predict(ns["X_test"][F].values), 0, None)
    actual = ns["y_test"].values
    mae = np.abs(pred - actual).mean()
    print(f"  refitted XGBoost: test MAE {mae:.4f} on {ns['DEVICE']}", flush=True)
    assert abs(mae - tuned.loc["XGBoost", "Test MAE"]) < 0.0015, "differs from the notebook"
    run(ns, "quantile_models = {}")
    q = ns["quantile_preds"]
    for tau, want in ((0.1, 9.9), (0.5, 49.1), (0.9, 89.1)):
        got = 100 * np.mean(actual <= q[tau])
        assert abs(got - want) < 0.1, f"quantile {tau}: {got:.2f} against {want}"

    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75))
    ax[0].hexbin(actual, pred, gridsize=50, extent=(0, 60, 0, 60), cmap="Blues", bins="log", mincnt=1)
    ax[0].plot([0, 60], [0, 60], color=ORANGE, linewidth=1.4)
    ax[0].set(title="Predicted against actual", xlabel="actual (minutes)",
              ylabel="predicted (minutes)", xlim=(0, 60), ylim=(0, 60))
    ax[1].hist(pred - actual, bins=np.arange(-20, 20.5, 1), color=BLUE, edgecolor="white",
               linewidth=0.5, weights=np.full(len(pred), 100 / len(pred)))
    ax[1].axvline(0, color=INK, linewidth=1)
    ax[1].set(title="Prediction error", xlabel="predicted minus actual (minutes)", ylabel="trips (%)")
    save(fig, "predicted_vs_actual.png")

    ns["err_band"] = band = pd.cut(ns["test"]["trip_distance"].values, [0, 2, 5, 10, np.inf],
                                   labels=["under 2", "2 to 5", "5 to 10", "over 10"])
    on_time = pd.DataFrame({"trips": 1, "central prediction": 100.0 * (actual <= pred),
                            "90th percentile": 100.0 * (actual <= q[0.9]),
                            "extra minutes": q[0.9] - pred})
    by = on_time.groupby(band, observed=True).agg({"trips": "size", "central prediction": "mean",
                                                   "90th percentile": "mean", "extra minutes": "mean"})
    air = on_time.groupby(ns["test"]["is_airport_trip"].values).mean()
    print(by.round(1), "\n", air.round(1), "\n", on_time.mean().round(1))
    fig, ax = plt.subplots(figsize=(W, 2.6))
    x = np.arange(len(by))
    for col, dx, c in (("central prediction", -0.19, GREY), ("90th percentile", 0.19, BLUE)):
        bars = ax.bar(x + dx, by[col], 0.35, color=c, label=col)
        ax.bar_label(bars, fmt="%.1f%%", padding=-13, fontsize=8.5,
                     color="white" if c == BLUE else INK)
    ax.axhline(90, color=INK, linestyle="--", linewidth=1)
    ax.text(len(by) - 0.5, 90, "90% target", ha="left", va="center", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_xticks(x, by.index)
    ax.set(xlabel="trip distance (miles)", ylabel="trips finished in time (%)", ylim=(0, 118),
           xlim=(-0.6, len(by) + 0.1), yticks=range(0, 101, 25))
    ax.legend(loc="upper left", ncol=2)
    save(fig, "on_time.png")


if __name__ == "__main__":
    main()
