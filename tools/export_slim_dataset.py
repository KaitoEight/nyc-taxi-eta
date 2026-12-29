#!/usr/bin/env python
"""
Export the single, fixed modelling table the slim project uses everywhere.

The earlier version of this project quoted numbers from four different data
scales - 524M for the EDA, 21M for training, 4M for ablations, 300k for the
notebook - and tables drawn from different scales disagreed in the third decimal
place. That is indefensible in a report, so the slim version fixes **one** scale
and every number in the report comes from it.

    train  2022-2023   1,500,000 rows
    valid  2024          500,000 rows
    test   2025          500,000 rows

2020-2021 are excluded from training on purpose: the training-window ablation
showed that dropping the pandemic years costs nothing in accuracy, and it
removes the need to defend a sampling quota against a month that collapsed to
219,406 trips. The pandemic still appears in the report - in the 524M-row EDA,
where it belongs as description rather than as training data.

    python tools/export_slim_dataset.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, traffic  # noqa: E402

TRAIN_YEARS = (2022, 2023)

# dict.fromkeys preserves order while removing duplicates: pickup_year and
# pickup_month are both bookkeeping columns and model features.
KEEP = list(dict.fromkeys(
    ["split", "tpep_pickup_datetime"]
    + list(config.FEATURES_SCENARIO_B)
    + traffic.ROUTE_FEATURES + traffic.WEATHER_FEATURES + traffic.TRAFFIC_FEATURES
    + ["trip_duration_min", "avg_speed_mph"]
))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, nargs=3, default=[1_500_000, 500_000, 500_000],
                    metavar=("TRAIN", "VALID", "TEST"))
    ap.add_argument("--out", type=Path,
                    default=config.DATA_DIR / "nyc_taxi_slim.parquet")
    args = ap.parse_args()

    parts = []
    for name, n in zip(("train", "valid", "test"), args.rows):
        df = pl.read_parquet(config.CACHE_DIR / f"{name}_aug.parquet")
        if name == "train":
            df = df.filter(pl.col("pickup_year").is_in(list(TRAIN_YEARS)))
        if df.height > n:
            df = df.sample(n=n, seed=config.RANDOM_STATE)
        df = df.with_columns(pl.lit(name).alias("split"))
        parts.append(df.select([c for c in KEEP if c in df.columns]))
        years = sorted(parts[-1]["pickup_year"].unique().to_list())
        print(f"  {name}: {parts[-1].height:,} rows, years {years}")

    out = pl.concat(parts, how="vertical").sort("tpep_pickup_datetime")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out, compression="zstd")
    print(f"\n{out.height:,} rows x {out.width} columns")
    print(f"-> {args.out} ({args.out.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
