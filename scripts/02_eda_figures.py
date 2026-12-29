#!/usr/bin/env python
"""
Stage 2 - turn the EDA summary tables into the report's figures.

Reads only ``artifacts/tables/*.csv`` (written by ``01_run_eda.py``), so it runs
in seconds and can be re-run freely while tuning the visual design.

    python scripts/02_eda_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, eda, features, viz  # noqa: E402

T = config.TABLE_DIR


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(T / f"{name}.csv")


# --------------------------------------------------------------------------- #
def fig_demand_timeline() -> None:
    """Nine years of demand, speed and trip length on a shared time axis."""
    m = _read("monthly_profile")
    m["date"] = pd.to_datetime(m["period"] + "-01")

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(m["date"], m["rows_clean"], color=viz.SERIES[0])
    axes[0].fill_between(m["date"], m["rows_clean"], color=viz.SERIES[0], alpha=0.12)
    viz.titled(axes[0], "Monthly yellow-taxi trips",
               "after cleaning: 496.7M of the 524.4M raw records")
    viz.thousands(axes[0])
    axes[0].set_ylabel("trips per month")

    axes[1].plot(m["date"], m["mean_speed"], color=viz.SERIES[1])
    viz.titled(axes[1], "Mean journey speed", "miles per hour")
    axes[1].set_ylabel("mph")

    # Duration (minutes) and distance (miles) are different units, so they are
    # indexed to their 2017 average rather than drawn against a second y-axis.
    base = m[m["year"] == 2017][["mean_duration", "mean_distance"]].mean()
    axes[2].plot(m["date"], 100 * m["mean_duration"] / base["mean_duration"],
                 color=viz.SERIES[2], label="duration")
    axes[2].plot(m["date"], 100 * m["mean_distance"] / base["mean_distance"],
                 color=viz.SERIES[3], label="distance")
    axes[2].axhline(100, color=viz.INK_MUTED, linewidth=1.0)
    viz.titled(axes[2], "Mean trip length, indexed to the 2017 average (= 100)",
               "trips are not getting longer - they are getting slower")
    axes[2].legend(loc="upper left", ncols=2)
    axes[2].set_ylabel("index, 2017 = 100")
    axes[2].set_xlabel("month")

    for ax in axes:
        viz.annotate_covid(ax)
    fig.tight_layout()
    viz.save(fig, "fig01_demand_timeline")


def fig_data_quality() -> None:
    """What the cleaning rules remove, and where values are missing."""
    audit = _read("cleaning_audit_overall").sort_values("pct_rejected")
    miss = _read("missingness_overall")
    miss = miss[miss["missing"] > 0].sort_values("pct_missing")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    bars = ax.barh(audit["rule"], audit["pct_rejected"], color=viz.SERIES[0], height=0.62)
    for b, v in zip(bars, audit["pct_rejected"]):
        ax.annotate(f"{v:.2f}%", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    viz.titled(ax, "Rows rejected by each plausibility rule",
               "share of all 524M raw trips; rules overlap")
    ax.set_xlabel("% of raw rows")

    ax = axes[1]
    if len(miss):
        bars = ax.barh(miss["column"], miss["pct_missing"], color=viz.SERIES[1], height=0.62)
        for b, v in zip(bars, miss["pct_missing"]):
            ax.annotate(f"{v:.1f}%", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    viz.titled(ax, "Missing values by column",
               "mostly columns introduced part-way through the feed")
    ax.set_xlabel("% of raw rows")

    fig.tight_layout()
    viz.save(fig, "fig02_data_quality")


def fig_target_distribution() -> None:
    """The regression target, raw and log-transformed, over all 524M trips."""
    h = _read("histogram_trip_duration_min")
    q = _read("population_quantiles").set_index("column").loc["trip_duration_min"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    ax = axes[0]
    ax.fill_between(h["bin_centre"], h["count"], step="mid", color=viz.SERIES[0], alpha=0.85, lw=0)
    ax.set_xlim(0, 75)
    viz.thousands(ax)
    for name, key, colour in [("median", "p50", viz.SERIES[1]), ("95th pct", "p95", viz.SERIES[3])]:
        ax.axvline(q[key], color=colour, linestyle=(0, (4, 3)), linewidth=1.4)
        ax.annotate(f"{name}\n{q[key]:.1f} min", (q[key], ax.get_ylim()[1] * 0.80),
                    xytext=(6, 0), textcoords="offset points",
                    fontsize=9, color=viz.INK_SECONDARY)
    viz.titled(ax, "Trip duration is strongly right-skewed",
               "all 496.7M cleaned trips, 0.5-minute bins")
    ax.set_xlabel("trip duration (minutes)"); ax.set_ylabel("trips")

    ax = axes[1]
    # The histogram was binned on a LINEAR grid, so simply plotting the counts
    # against log-transformed bin centres would stretch the low bins and
    # compress the high ones, distorting the very shape the panel is about.
    # Dividing each count by the width its bin occupies in log space converts
    # it to a density, which is what can legitimately be compared.
    left = np.log1p(h["bin_left"].to_numpy())
    width_log = np.diff(np.append(left, left[-1] + (left[-1] - left[-2])))
    density = h["count"].to_numpy() / np.maximum(width_log, 1e-9)
    ax.fill_between(np.log1p(h["bin_centre"].to_numpy()), density, step="mid",
                    color=viz.SERIES[2], alpha=0.85, lw=0)
    viz.thousands(ax)
    viz.titled(ax, "log(1 + duration) is close to symmetric",
               "density, not raw counts: linear bins are unequal on a log axis")
    ax.set_xlabel("log(1 + minutes)"); ax.set_ylabel("trips per unit log-minute")

    fig.tight_layout()
    viz.save(fig, "fig03_target_distribution")


def fig_feature_distributions() -> None:
    """Distance, speed and fare over the whole population."""
    specs = [
        ("trip_distance", "Trip distance (miles)", 20, viz.SERIES[0]),
        ("avg_speed_mph", "Average speed (mph)", 50, viz.SERIES[1]),
        ("fare_amount", "Metered fare (US$)", 80, viz.SERIES[2]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    qs = _read("population_quantiles").set_index("column")
    for ax, (col, label, xmax, colour) in zip(axes, specs):
        h = _read(f"histogram_{col}")
        ax.fill_between(h["bin_centre"], h["count"], step="mid", color=colour, alpha=0.85, lw=0)
        ax.set_xlim(0, xmax)
        viz.thousands(ax)
        med = qs.loc[col, "p50"]
        ax.axvline(med, color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.annotate(f"median {med:g}", (med, ax.get_ylim()[1] * 0.9), xytext=(6, 0),
                    textcoords="offset points", fontsize=9, color=viz.INK_SECONDARY)
        viz.titled(ax, label)
        ax.set_ylabel("trips")
    fig.suptitle("")
    fig.tight_layout()
    viz.save(fig, "fig04_feature_distributions")


def fig_hour_of_week() -> None:
    """Demand and congestion across the 168 hours of a week."""
    hw = _read("agg_hour_of_week")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    counts = hw.pivot(index="pickup_dayofweek", columns="pickup_hour", values="n").to_numpy()
    # Congestion is shown as pace (minutes needed to cover one mile) rather than
    # speed, so that "darker" means "worse" and the single-hue ramp reads in the
    # same direction as the quantity it encodes.
    pace = 60.0 / hw.pivot(index="pickup_dayofweek", columns="pickup_hour",
                           values="mean_speed").to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.6))
    for ax, data, cmap, title, sub, unit in [
        (axes[0], counts / 1e6, viz.SEQ_BLUE, "Demand by hour of week",
         "millions of trips, 2017-2025", "M trips"),
        (axes[1], pace, viz.SEQ_ORANGE, "Congestion by hour of week",
         "minutes to cover one mile; the dark block is the weekday working day",
         "min / mile"),
    ]:
        im = ax.imshow(data, aspect="auto", cmap=cmap, origin="upper")
        ax.set_yticks(range(7), days)
        ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.03)
        cb.outline.set_visible(False)
        cb.set_label(unit, color=viz.INK_SECONDARY, fontsize=9)
        viz.titled(ax, title, sub)
    axes[1].set_xlabel("hour of day")
    fig.tight_layout()
    viz.save(fig, "fig05_hour_of_week")


def fig_zone_map() -> None:
    """Where trips start, and how fast traffic moves when they do."""
    import geopandas as gpd

    gdf = gpd.read_file(config.ZONE_SHAPEFILE).to_crs(epsg=2263)
    pu = _read("agg_pu_zone")
    gdf = gdf.merge(pu, left_on="LocationID", right_on="PULocationID", how="left")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7))
    for ax, col, cmap, title, sub, fmt in [
        (axes[0], "n", viz.SEQ_BLUE, "Pickups by taxi zone",
         "log scale; Midtown and the two airports dominate", "log10 trips"),
        (axes[1], "mean_speed", viz.SEQ_ORANGE, "Congestion by pickup zone",
         "minutes to cover one mile; Manhattan is twice as slow as the outer boroughs",
         "min / mile"),
    ]:
        # As in the hour-of-week heatmap, congestion is encoded as pace so that
        # the darkest cells are the worst ones.
        values = np.log10(gdf[col].clip(lower=1)) if col == "n" else 60.0 / gdf[col]
        gdf.assign(_v=values).plot(
            column="_v", ax=ax, cmap=cmap, linewidth=0.25, edgecolor="#ffffff",
            legend=True, missing_kwds={"color": "#eceae4"},
            legend_kwds={"shrink": 0.55, "pad": 0.01, "label": fmt},
        )
        ax.set_axis_off()
        viz.titled(ax, title, sub)
    fig.tight_layout()
    viz.save(fig, "fig06_zone_map")


def fig_od_concentration() -> None:
    """How concentrated demand is across origin-destination pairs."""
    od = _read("agg_od_pair").sort_values("n", ascending=False)
    conc = _read("od_concentration").set_index("metric")["value"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    counts = np.sort(od["n"].to_numpy())
    cum = np.cumsum(counts) / counts.sum()
    x = np.arange(1, len(counts) + 1) / len(counts)
    ax.plot(x, cum, color=viz.SERIES[0], label="observed")
    ax.plot([0, 1], [0, 1], color=viz.INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
            label="perfectly even demand")
    ax.fill_between(x, cum, x, color=viz.SERIES[0], alpha=0.10, lw=0)
    ax.legend(loc="upper left")
    viz.titled(ax, "Demand is highly concentrated",
               f"Gini {conc['gini']:.2f}; the busiest 1% of zone pairs carry "
               f"{conc['share_top_1pct_pairs']:.0%} of trips")
    ax.set_xlabel("cumulative share of zone pairs")
    ax.set_ylabel("cumulative share of trips")

    ax = axes[1]
    top = od.head(12).iloc[::-1]
    labels = [f"{a} -> {b}" for a, b in zip(top["pu_zone"], top["do_zone"])]
    bars = ax.barh(labels, top["n"] / 1e6, color=viz.SERIES[1], height=0.62)
    for b, v in zip(bars, top["n"] / 1e6):
        ax.annotate(f"{v:.1f}M", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=viz.INK_SECONDARY)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)
    viz.titled(ax, "Busiest zone pairs", "millions of trips, 2017-2025")
    ax.set_xlabel("trips (millions)")

    fig.tight_layout()
    viz.save(fig, "fig07_od_concentration")


def fig_payment_and_tips() -> None:
    """Payment mix, tipping rates, and the cash-tip blind spot."""
    yp = _read("agg_year_payment")
    ty = _read("agg_tip_by_year")
    th = _read("agg_tip_by_hour")
    hist = _read("histogram_tip_ratio")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    ax = axes[0]
    pivot = yp.pivot_table(index="pickup_year", columns="payment_type", values="n", fill_value=0)
    shares = pivot.div(pivot.sum(axis=1), axis=0)
    keep = [c for c in (1, 2) if c in shares.columns]
    for i, code in enumerate(keep):
        ax.plot(shares.index, 100 * shares[code], color=viz.SERIES[i],
                label=config.PAYMENT_LABELS.get(code, str(code)))
        ax.annotate(f"{100 * shares[code].iloc[-1]:.0f}%",
                    (shares.index[-1], 100 * shares[code].iloc[-1]),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=9, color=viz.INK_SECONDARY)
    ax.legend(loc="center left")
    viz.titled(ax, "Cash is disappearing", "share of trips by payment method")
    ax.set_xlabel("year"); ax.set_ylabel("% of trips")

    ax = axes[1]
    ax.fill_between(hist["bin_centre"], hist["count"], step="mid",
                    color=viz.SERIES[2], alpha=0.85, lw=0)
    ax.axvline(config.TIP_THRESHOLD, color=viz.SERIES[1], linestyle=(0, (4, 3)), linewidth=1.4)
    ax.annotate(f"decision threshold\ntip = {config.TIP_THRESHOLD:.0%} of fare",
                (config.TIP_THRESHOLD, ax.get_ylim()[1] * 0.72), xytext=(8, 0),
                textcoords="offset points", fontsize=9, color=viz.INK_SECONDARY)
    ax.set_xlim(0, 0.6)
    viz.thousands(ax)
    viz.titled(ax, "Tip as a share of fare",
               "all trips: the spike at zero is cash, whose tips the feed never records")
    ax.set_xlabel("tip / fare"); ax.set_ylabel("trips")

    ax = axes[2]
    share = 100 * th["n_generous"] / th["n"]
    bars = ax.bar(th["pickup_hour"], share, color=viz.SERIES[0], width=0.78)
    # Label only the quietest and the most generous hour: adjacent peak bars
    # would otherwise print their labels on top of each other.
    viz.bar_labels(ax, bars, "{:.0f}", selective=1)
    viz.titled(ax, "Generous tipping by hour", "% of card trips tipping >= 25% of the fare")
    ax.set_xlabel("hour of pickup"); ax.set_ylabel("% generous")
    ax.set_xticks(range(0, 24, 3))

    fig.tight_layout()
    viz.save(fig, "fig08_payment_and_tips")


def fig_speed_regimes() -> None:
    """The structural break: the same hour of day, five different years."""
    yh = _read("agg_year_hour")
    years = [2017, 2019, 2021, 2023, 2025]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, yr in enumerate(years):
        sub = yh[yh["pickup_year"] == yr].sort_values("pickup_hour")
        ax.plot(sub["pickup_hour"], sub["mean_speed"], color=viz.SERIES[i], label=str(yr))
        ax.annotate(str(yr), (sub["pickup_hour"].iloc[-1], sub["mean_speed"].iloc[-1]),
                    xytext=(5, 0), textcoords="offset points", fontsize=9,
                    color=viz.INK_SECONDARY)
    ax.legend(loc="upper center", ncols=5)
    viz.titled(ax, "Journey speed by hour of day, five years apart",
               "the 2021 curve sits above every other year: emptier streets, faster trips")
    ax.set_xlabel("hour of pickup"); ax.set_ylabel("mean speed (mph)")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    viz.save(fig, "fig09_speed_regimes")


def fig_airport_share() -> None:
    """Airport trips: a distinct, slowly recovering sub-population."""
    ya = _read("agg_year_month_airport")
    ya["date"] = pd.to_datetime(
        ya["pickup_year"].astype(str) + "-" + ya["pickup_month"].astype(str).str.zfill(2) + "-01"
    )
    pivot = ya.pivot_table(index="date", columns="is_airport_trip", values="n", fill_value=0)
    share = 100 * pivot[1] / pivot.sum(axis=1)
    dur = ya.pivot_table(index="date", columns="is_airport_trip", values="mean_duration")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    axes[0].plot(share.index, share.values, color=viz.SERIES[0])
    viz.titled(axes[0], "Airport trips as a share of demand",
               "JFK, LaGuardia and Newark pickups or dropoffs")
    axes[0].set_ylabel("% of trips")

    axes[1].plot(dur.index, dur[1], color=viz.SERIES[1], label="airport trips")
    axes[1].plot(dur.index, dur[0], color=viz.SERIES[2], label="all other trips")
    axes[1].legend(loc="upper left", ncols=2)
    viz.titled(axes[1], "Mean duration of airport and non-airport trips",
               "airport trips are roughly three times longer and far more variable")
    axes[1].set_ylabel("minutes"); axes[1].set_xlabel("month")
    for ax in axes:
        viz.annotate_covid(ax)
    fig.tight_layout()
    viz.save(fig, "fig10_airport_profile")


def main() -> None:
    viz.use_house_style()
    builders = [
        fig_demand_timeline, fig_data_quality, fig_target_distribution,
        fig_feature_distributions, fig_hour_of_week, fig_zone_map,
        fig_od_concentration, fig_payment_and_tips, fig_speed_regimes,
        fig_airport_share,
    ]
    for fn in builders:
        fn()
        print(f"  {fn.__name__} ok", flush=True)
    print(f"\nFigures written to {config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
