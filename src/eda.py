"""
Full-population exploratory data analysis.

Most student projects sample a few million rows and describe the sample. This
module instead describes all 524 million trips, by restricting itself to
statistics that are *additively combinable* across months:

    counts, sums, and fixed-grid histograms.

Each month is read once, reduced to these combinable summaries, and discarded;
the accumulated summaries are then turned into means, shares and - via
:func:`quantiles_from_histogram` - population quantiles. Peak memory stays near
the size of a single month (~1 GB) while the statistics describe the whole feed.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import polars as pl

from . import config, features, io_utils

# Fixed histogram grids: (column, bin width, lower bound, upper bound).
HISTOGRAM_SPECS: dict[str, tuple[float, float, float]] = {
    "trip_duration_min": (0.5, 0.0, 180.0),
    "trip_distance": (0.1, 0.0, 60.0),
    "avg_speed_mph": (0.5, 0.0, 70.0),
    "fare_amount": (0.5, 0.0, 300.0),
    "tip_ratio": (0.01, 0.0, 1.5),
}

# Columns kept in memory while a month is being summarised.
_RAW_COLS = list(io_utils.CANONICAL_SCHEMA)


@dataclass
class EdaAccumulator:
    """Running, additively-combinable summaries over all months."""

    monthly: list[dict] = field(default_factory=list)
    nulls: list[dict] = field(default_factory=list)
    cleaning: list[dict] = field(default_factory=list)
    histograms: dict[str, defaultdict] = field(
        default_factory=lambda: {c: defaultdict(int) for c in HISTOGRAM_SPECS}
    )
    group_frames: dict[str, list[pl.DataFrame]] = field(default_factory=lambda: defaultdict(list))

    def add_group(self, name: str, df: pl.DataFrame) -> None:
        self.group_frames[name].append(df)

    def reduce_group(self, name: str, keys: Sequence[str]) -> pl.DataFrame:
        """Concatenate monthly partial aggregates and re-sum them."""
        parts = self.group_frames[name]
        if not parts:
            return pl.DataFrame()
        stacked = pl.concat(parts, how="vertical")
        value_cols = [c for c in stacked.columns if c not in keys]
        return stacked.group_by(list(keys)).agg([pl.col(c).sum() for c in value_cols]).sort(list(keys))


# --------------------------------------------------------------------------- #
# Per-month summarisation
# --------------------------------------------------------------------------- #
def _histogram_counts(df: pl.DataFrame, col: str) -> dict[int, int]:
    """Bin one column onto its fixed grid and return {bin_index: count}."""
    width, lo, hi = HISTOGRAM_SPECS[col]
    binned = (
        df.select(
            ((pl.col(col).clip(lo, hi) - lo) / width).floor().cast(pl.Int32).alias("bin")
        )
        .drop_nulls()
        .group_by("bin")
        .len()
    )
    return dict(zip(binned["bin"].to_list(), binned["len"].to_list()))


def summarise_month(
    mf: io_utils.MonthFile, acc: EdaAccumulator, zones: pl.DataFrame
) -> None:
    """
    Read one month, append every summary it contributes, then release it.

    ``zones`` is passed in rather than loaded here: it is constant across all
    108 calls, and reading the shapefile once per month would dominate the
    runtime of the pass.
    """
    raw = io_utils.scan_month(mf, enforce_period=False).collect()
    n_raw = raw.height

    # -- 1. Raw data quality -------------------------------------------------
    in_period = (
        raw["tpep_pickup_datetime"].dt.year() == mf.year
    ) & (raw["tpep_pickup_datetime"].dt.month() == mf.month)
    n_stray = int((~in_period).sum())

    null_row = {"period": mf.period, "year": mf.year, "rows": n_raw}
    null_row.update({c: int(raw[c].null_count()) for c in _RAW_COLS})
    acc.nulls.append(null_row)

    raw = raw.filter(in_period)
    n_exact_dupes = raw.height - raw.n_unique()

    # -- 2. Cleaning audit ---------------------------------------------------
    with_basics = features.add_trip_basics(raw.lazy())
    audit = features.cleaning_audit(with_basics)
    for rec in audit.to_dicts():
        rec.update({"period": mf.period, "year": mf.year})
        acc.cleaning.append(rec)

    # -- 3. Cleaned month ----------------------------------------------------
    clean = (
        features.build_base_frame(raw.lazy(), [mf.year], zones=zones)
        .select(
            "pickup_hour", "pickup_dayofweek", "pickup_year", "pickup_month",
            "PULocationID", "DOLocationID", "pu_borough_code", "do_borough_code",
            "is_airport_trip", "pu_in_congestion_zone",
            "trip_duration_min", "trip_distance", "avg_speed_mph",
            "fare_amount", "tip_amount", "tip_ratio", "payment_type",
            "passenger_count", "RatecodeID",
        )
        .collect()
    )
    n_clean = clean.height

    # -- 4. Scalar monthly profile ------------------------------------------
    stats = clean.select(
        pl.col("trip_duration_min").mean().alias("mean_duration"),
        pl.col("trip_distance").mean().alias("mean_distance"),
        pl.col("avg_speed_mph").mean().alias("mean_speed"),
        pl.col("fare_amount").mean().alias("mean_fare"),
        pl.col("tip_amount").mean().alias("mean_tip"),
        pl.col("passenger_count").mean().alias("mean_passengers"),
        (pl.col("payment_type") == 1).mean().alias("share_card"),
        pl.col("is_airport_trip").mean().alias("share_airport"),
    ).to_dicts()[0]
    acc.monthly.append(
        {
            "period": mf.period, "year": mf.year, "month": mf.month,
            "rows_raw": n_raw, "rows_out_of_period": n_stray,
            "rows_exact_duplicates": n_exact_dupes, "rows_clean": n_clean,
            "pct_removed": 100 * (1 - n_clean / max(n_raw, 1)),
            **{k: (float(v) if v is not None else None) for k, v in stats.items()},
        }
    )

    # -- 5. Full-population histograms --------------------------------------
    for col in HISTOGRAM_SPECS:
        for b, c in _histogram_counts(clean, col).items():
            acc.histograms[col][b] += c

    # -- 6. Combinable group aggregates -------------------------------------
    # Sums are accumulated in float64: a float32 running total over hundreds of
    # millions of rows loses several significant digits.
    sums = [
        pl.len().alias("n"),
        pl.col("trip_duration_min").cast(pl.Float64).sum().alias("sum_duration"),
        pl.col("trip_distance").cast(pl.Float64).sum().alias("sum_distance"),
        pl.col("avg_speed_mph").cast(pl.Float64).sum().alias("sum_speed"),
        pl.col("fare_amount").cast(pl.Float64).sum().alias("sum_fare"),
    ]
    acc.add_group("hour_of_week", clean.group_by("pickup_dayofweek", "pickup_hour").agg(sums))
    acc.add_group("pu_zone", clean.group_by("PULocationID").agg(sums))
    acc.add_group("do_zone", clean.group_by("DOLocationID").agg(sums))
    acc.add_group("year_hour", clean.group_by("pickup_year", "pickup_hour").agg(sums))
    acc.add_group("borough_pair", clean.group_by("pu_borough_code", "do_borough_code").agg(sums))
    acc.add_group("od_pair", clean.group_by("PULocationID", "DOLocationID").agg(sums[:3]))
    acc.add_group(
        "year_payment",
        clean.group_by("pickup_year", "payment_type").agg(
            pl.len().alias("n"), pl.col("tip_amount").cast(pl.Float64).sum().alias("sum_tip")
        ),
    )
    acc.add_group(
        "year_ratecode",
        clean.group_by("pickup_year", "RatecodeID").agg(pl.len().alias("n")),
    )
    acc.add_group(
        "year_month_airport",
        clean.group_by("pickup_year", "pickup_month", "is_airport_trip").agg(sums),
    )
    # Tip behaviour, card payments only (cash tips are not recorded by the feed).
    card = clean.filter(pl.col("payment_type") == 1)
    acc.add_group(
        "tip_by_year",
        card.group_by("pickup_year").agg(
            pl.len().alias("n"),
            pl.col("tip_ratio").cast(pl.Float64).sum().alias("sum_tip_ratio"),
            (pl.col("tip_ratio") >= config.TIP_THRESHOLD).sum().alias("n_generous"),
            (pl.col("tip_ratio") <= 0.001).sum().alias("n_zero_tip"),
        ),
    )
    acc.add_group(
        "tip_by_hour",
        card.group_by("pickup_hour").agg(
            pl.len().alias("n"),
            pl.col("tip_ratio").cast(pl.Float64).sum().alias("sum_tip_ratio"),
            (pl.col("tip_ratio") >= config.TIP_THRESHOLD).sum().alias("n_generous"),
        ),
    )


def run_full_eda(years: Sequence[int] | None = None, verbose: bool = True) -> EdaAccumulator:
    """Summarise every month once and return the accumulated statistics."""
    zones = features.zone_reference()
    acc = EdaAccumulator()
    months = io_utils.discover_months(years=years)
    t0 = time.time()
    for i, mf in enumerate(months, 1):
        t = time.time()
        summarise_month(mf, acc, zones)
        if verbose:
            done = acc.monthly[-1]
            print(
                f"[{i:3d}/{len(months)}] {mf.period} "
                f"raw={done['rows_raw']:>10,} clean={done['rows_clean']:>10,} "
                f"removed={done['pct_removed']:5.2f}%  ({time.time() - t:4.1f}s)",
                flush=True,
            )
    if verbose:
        print(f"EDA pass over {len(months)} months finished in {time.time() - t0:.0f}s")
    return acc


# --------------------------------------------------------------------------- #
# Post-processing helpers
# --------------------------------------------------------------------------- #
def histogram_frame(acc: EdaAccumulator, col: str) -> pl.DataFrame:
    """Turn a {bin: count} dictionary into a tidy frame with bin centres."""
    width, lo, _ = HISTOGRAM_SPECS[col]
    bins = np.array(sorted(acc.histograms[col]))
    counts = np.array([acc.histograms[col][b] for b in bins], dtype=np.int64)
    return pl.DataFrame(
        {
            "bin_index": bins,
            "bin_left": lo + bins * width,
            "bin_centre": lo + (bins + 0.5) * width,
            "count": counts,
        }
    )


def quantiles_from_histogram(hist: pl.DataFrame, qs: Sequence[float]) -> dict[float, float]:
    """
    Population quantiles read off a fixed-grid histogram.

    Accurate to half a bin width (0.25 min for duration, 0.05 mi for distance),
    which is far below the resolution any conclusion in the report depends on.
    """
    counts = hist["count"].to_numpy()
    centres = hist["bin_centre"].to_numpy()
    cum = np.cumsum(counts) / counts.sum()
    return {q: float(centres[int(np.searchsorted(cum, q))]) for q in qs}


def add_means(df: pl.DataFrame) -> pl.DataFrame:
    """Convert accumulated sums into means (and a trip share)."""
    out = df
    for src, dst in [
        ("sum_duration", "mean_duration"),
        ("sum_distance", "mean_distance"),
        ("sum_speed", "mean_speed"),
        ("sum_fare", "mean_fare"),
        ("sum_tip_ratio", "mean_tip_ratio"),
    ]:
        if src in out.columns:
            out = out.with_columns((pl.col(src) / pl.col("n")).alias(dst))
    if "n" in out.columns:
        out = out.with_columns((pl.col("n") / pl.col("n").sum()).alias("share"))
    return out


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of a count vector - used for OD-pair concentration."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = x.size
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)
