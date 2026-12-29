#!/usr/bin/env python
"""
Stage 3 - build the cached modelling tables.

1. Fit the historical zone-pair / zone-hour encodings on the TRAINING years
   (2017-2023) only, using up to 2M trips per month of that period.
2. Sample each split to an equal per-month quota, attach every engineered
   feature plus the fitted encodings, and cache it as Parquet.

    python scripts/03_build_datasets.py
    python scripts/03_build_datasets.py --rows-per-month 100000   # quick run

Outputs: artifacts/cache/{train,valid,test}.parquet,
         artifacts/models/history_encoder.pkl
Runtime: ~25 minutes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-per-month", type=int, default=None,
                    help="override the per-month sampling quota for all splits")
    ap.add_argument("--encoder-rows-per-month", type=int, default=2_000_000)
    ap.add_argument("--smoothing", type=float, default=50.0)
    args = ap.parse_args()

    print(config.describe_config(), flush=True)
    t0 = time.time()

    print("\n--- fitting historical encodings on the training years ---", flush=True)
    encoder = datasets.fit_history_encoder(
        years=config.TRAIN_YEARS,
        smoothing=args.smoothing,
        max_rows_per_month=args.encoder_rows_per_month,
    )
    encoder.save(config.MODEL_DIR / "history_encoder.pkl")
    print(f"  zone pairs encoded : {encoder.pair_stats.height:,}")
    print(f"  zone-hour cells    : {encoder.pu_hour_stats.height:,}")
    print(f"  global medians     : {encoder.global_stats}")

    # Persist the encodings as tables so the report can quote them directly.
    encoder.pair_stats.write_parquet(config.TABLE_DIR / "encoder_pair_stats.parquet")
    encoder.pu_hour_stats.write_csv(config.TABLE_DIR / "encoder_zone_hour_speed.csv")

    specs = datasets.DEFAULT_SPLITS
    if args.rows_per_month:
        specs = tuple(
            datasets.SplitSpec(s.name, s.years, args.rows_per_month) for s in specs
        )

    print("\n--- sampling the modelling tables ---", flush=True)
    zones = features.zone_reference()
    summary = []
    for spec in specs:
        df = datasets.build_split(spec, encoder, zones)
        path = config.CACHE_DIR / f"{spec.name}.parquet"
        df.write_parquet(path, compression="zstd")
        summary.append(
            {
                "split": spec.name,
                "years": f"{min(spec.years)}-{max(spec.years)}",
                "rows": df.height,
                "columns": df.width,
                "median_duration_min": float(df[config.REG_TARGET].median()),
                "file_mb": round(path.stat().st_size / 1024**2, 1),
            }
        )
        print(f"{spec.name}: {df.height:,} x {df.width} -> {path}", flush=True)
        del df

    pl.DataFrame(summary).write_csv(config.TABLE_DIR / "split_summary.csv")
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
