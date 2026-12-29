"""
Construction of the modelling tables.

Splitting strategy
------------------
The dataset is a time series of trips, so a random ``train_test_split`` would
let the model learn from Tuesday to predict the preceding Monday, and would hide
the fact that New York's traffic regime changed permanently in 2020. The project
therefore uses an **out-of-time** split that imitates deployment:

    train  : 2017-01 .. 2023-12   (84 months, fit)
    valid  : 2024-01 .. 2024-12   (12 months, model selection + tuning)
    test   : 2025-01 .. 2025-12   (12 months, touched once, at the very end)

A random split over the same rows is also produced, purely so the report can
quantify how much optimism the conventional protocol introduces.

Sampling strategy
-----------------
Months are sampled to an equal quota rather than proportionally. 2017-2019
contribute 300M of the 524M trips; proportional sampling would make the training
set a description of pre-pandemic New York, which is not the regime the model is
deployed in. Equal quotas keep every month equally represented and are applied
identically to all splits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from . import config, features, io_utils

# Columns carried into the cached modelling tables: every engineered feature,
# both targets, and the bookkeeping columns needed for slicing diagnostics.
_KEEP_EXTRA = [
    "tpep_pickup_datetime",
    "pickup_date",
    "src_year",
    "src_month",
    "trip_duration_min",
    "avg_speed_mph",
    "tip_amount",
    "tip_ratio",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "trip_distance",
]


@dataclass(frozen=True)
class SplitSpec:
    """Which calendar years belong to a split and how densely to sample them."""

    name: str
    years: tuple[int, ...]
    rows_per_month: int


DEFAULT_SPLITS = (
    SplitSpec("train", config.TRAIN_YEARS, config.ROWS_PER_MONTH_TRAIN),
    SplitSpec("valid", config.VALID_YEARS, config.ROWS_PER_MONTH_VALID),
    SplitSpec("test", config.TEST_YEARS, config.ROWS_PER_MONTH_TEST),
)


# --------------------------------------------------------------------------- #
# Encoder fitting on the training population
# --------------------------------------------------------------------------- #
def collect_encoder_population(
    years: Sequence[int],
    max_rows_per_month: int | None = 2_000_000,
    *,
    verbose: bool = True,
) -> pl.DataFrame:
    """
    Materialise the reduced training population used to fit the encodings.

    Only the eight columns the encodings need are kept, so even 160M trips fit
    comfortably in RAM (~4 GB) and the group-by medians can be computed exactly
    rather than approximated.
    """
    zones = features.zone_reference()
    cols = [
        "PULocationID", "DOLocationID", "pu_borough_code", "do_borough_code",
        "pickup_hour", "trip_duration_min", "trip_distance", "avg_speed_mph",
    ]
    parts: list[pl.DataFrame] = []
    months = io_utils.discover_months(years=years)
    for i, mf in enumerate(months, 1):
        t = time.time()
        lf = features.build_base_frame(io_utils.scan_month(mf), [mf.year], zones=zones).select(cols)
        df = lf.collect()
        if max_rows_per_month is not None and df.height > max_rows_per_month:
            df = df.sample(n=max_rows_per_month, seed=config.RANDOM_STATE)
        parts.append(df)
        if verbose:
            print(
                f"  [encoder {i:3d}/{len(months)}] {mf.period} rows={df.height:>9,} "
                f"({time.time() - t:4.1f}s)",
                flush=True,
            )
    return pl.concat(parts, how="vertical")


def fit_history_encoder(
    years: Sequence[int] = config.TRAIN_YEARS,
    smoothing: float = 50.0,
    max_rows_per_month: int | None = 2_000_000,
) -> features.HistoryEncoder:
    """Fit zone-pair / zone-hour encodings on the training years only."""
    pop = collect_encoder_population(years, max_rows_per_month)
    print(f"  encoder population: {pop.height:,} trips", flush=True)
    enc = features.HistoryEncoder(smoothing=smoothing).fit(pop.lazy())
    del pop
    return enc


# --------------------------------------------------------------------------- #
# Sampling the modelling tables
# --------------------------------------------------------------------------- #
def build_split(
    spec: SplitSpec,
    encoder: features.HistoryEncoder,
    zones: pl.DataFrame | None = None,
    *,
    verbose: bool = True,
) -> pl.DataFrame:
    """Sample one split month by month and apply the fitted encodings."""
    zones = zones if zones is not None else features.zone_reference()
    feature_cols = sorted(set(config.FEATURES_SCENARIO_B) | set(config.CATEGORICAL_FEATURES))
    parts: list[pl.DataFrame] = []
    months = io_utils.discover_months(years=spec.years)

    for i, mf in enumerate(months, 1):
        t = time.time()
        base = features.build_base_frame(io_utils.scan_month(mf), [mf.year], zones=zones)
        df = base.collect()
        if df.height > spec.rows_per_month:
            # Deterministic per-month seed: reproducible, yet not the same rows
            # chosen in every month.
            seed = config.RANDOM_STATE + mf.year * 100 + mf.month
            df = df.sample(n=spec.rows_per_month, seed=seed)
        df = encoder.transform(df.lazy()).collect()
        keep = [c for c in dict.fromkeys(feature_cols + _KEEP_EXTRA) if c in df.columns]
        parts.append(df.select(keep))
        if verbose:
            print(
                f"  [{spec.name} {i:3d}/{len(months)}] {mf.period} "
                f"sampled={parts[-1].height:>8,} ({time.time() - t:4.1f}s)",
                flush=True,
            )
    out = pl.concat(parts, how="vertical")
    return out.sort("tpep_pickup_datetime")


def build_all_splits(
    encoder: features.HistoryEncoder | None = None,
    splits: Sequence[SplitSpec] = DEFAULT_SPLITS,
    cache_dir: Path | None = None,
) -> dict[str, Path]:
    """Build and cache train/valid/test tables; returns the written paths."""
    cache_dir = Path(cache_dir or config.CACHE_DIR)
    encoder = encoder or fit_history_encoder()
    encoder.save(config.MODEL_DIR / "history_encoder.pkl")
    zones = features.zone_reference()

    paths: dict[str, Path] = {}
    for spec in splits:
        df = build_split(spec, encoder, zones)
        path = cache_dir / f"{spec.name}.parquet"
        df.write_parquet(path, compression="zstd")
        print(f"{spec.name}: {df.height:,} rows x {df.width} cols -> {path}", flush=True)
        paths[spec.name] = path
    return paths


# --------------------------------------------------------------------------- #
# Loading cached tables for modelling
# --------------------------------------------------------------------------- #
def load_split(name: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    path = config.CACHE_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/02_build_datasets.py first")
    return pl.read_parquet(path, columns=list(columns) if columns else None)


def to_xy(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target: str,
    *,
    dtype: type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Polars table -> dense float matrix + target vector, in a fixed column order."""
    X = df.select(list(feature_cols)).to_numpy().astype(dtype, copy=False)
    y = df[target].to_numpy().astype(np.float64, copy=False)
    return X, y


def random_split_counterfactual(
    frames: Sequence[pl.DataFrame],
    test_size: float = 0.2,
    seed: int = config.RANDOM_STATE,
    max_rows: int | None = 8_000_000,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Pool all splits and re-split them at random.

    Used once, in the evaluation chapter, to measure how much a conventional
    random hold-out overstates performance compared with the out-of-time design.
    The pool is capped (``max_rows``) because holding all 27M rows twice over -
    once as a Polars frame and once as a dense matrix - is the peak memory point
    of the whole pipeline, and the comparison it feeds is between two protocols
    rather than between two sample sizes.
    """
    pooled = pl.concat(frames, how="vertical_relaxed")
    if max_rows is not None and pooled.height > max_rows:
        pooled = pooled.sample(n=max_rows, seed=seed)
    idx = np.arange(pooled.height)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    cut = int(pooled.height * (1 - test_size))
    return pooled[idx[:cut]], pooled[idx[cut:]]
