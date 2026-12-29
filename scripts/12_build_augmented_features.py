#!/usr/bin/env python
"""
Stage 12 - add live traffic state, weather and route geometry to the splits.

The learning curve flattens at roughly 3M rows, which says the model is short of
*information*, not of examples. Every existing feature is static or long-run
historical; none of them knows whether the city is jammed right now. This stage
adds three new families:

* **Causal rolling traffic state** (39 features) computed over all 496.7M
  cleaned trips - median speed, pace and volume in the 15, 30 and 60 minutes
  strictly before each pickup, at zone, borough, city and airport-corridor
  level, plus congestion ratios against each zone's own typical speed for that
  hour of the week.
* **Hourly weather** (8 features) from the Open-Meteo historical archive.
* **Route geometry** (11 features) derived from columns already present: detour
  ratio, distance residual against the route's historical norm, river-crossing
  flag, and per-airport directional flags.

Causality is the whole design. Traffic aggregates are keyed on the **dropoff**
timestamp and read over windows that stop strictly before the pickup bin, so no
trip can see itself, any trip still running, or anything in the future.

    python scripts/12_build_augmented_features.py

Outputs: artifacts/cache/{train,valid,test}_aug.parquet
         reference/nyc_weather_hourly.parquet
         artifacts/cache/traffic_state_*.parquet
Runtime: ~45 minutes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, traffic  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse-state", action="store_true",
                    help="reuse cached traffic state instead of rescanning the feed")
    args = ap.parse_args()
    t0 = time.time()

    state_dir = config.CACHE_DIR
    state_paths = {k: state_dir / f"traffic_state_{k}.parquet"
                   for k in ("zone", "borough", "city", "airport")}
    typical_path = state_dir / "traffic_typical.parquet"

    if args.reuse_state and all(p.exists() for p in state_paths.values()):
        print("reusing cached traffic state", flush=True)
        state = {k: pl.read_parquet(p) for k, p in state_paths.items()}
        typical = pl.read_parquet(typical_path)
    else:
        print("--- 1. per-bin traffic aggregates over the whole feed ---", flush=True)
        aggregates = traffic.build_bin_aggregates()
        print("\n--- 2. causal rolling windows ---", flush=True)
        state = traffic.build_traffic_state(aggregates)
        del aggregates
        for k, p in state_paths.items():
            state[k].write_parquet(p, compression="zstd")

        print("\n--- 3. typical speed per zone and hour of week (training years) ---",
              flush=True)
        typical = traffic.build_typical_profile()
        typical.write_parquet(typical_path, compression="zstd")
        print(f"    {typical.height:,} zone x hour-of-week cells", flush=True)

    print("\n--- 4. weather ---", flush=True)
    weather = traffic.fetch_weather()
    print(f"    {weather.height:,} hourly observations "
          f"({weather['weather_hour'].min()} .. {weather['weather_hour'].max()})", flush=True)

    print("\n--- 5. augmenting the splits ---", flush=True)
    for split in ("train", "valid", "test"):
        t = time.time()
        df = datasets.load_split(split)
        df = traffic.attach_traffic(df, state, typical)
        df = traffic.attach_weather(df, weather)
        df = traffic.add_route_features(df)
        path = config.CACHE_DIR / f"{split}_aug.parquet"
        df.write_parquet(path, compression="zstd")

        new_cols = traffic.TRAFFIC_FEATURES + traffic.WEATHER_FEATURES + traffic.ROUTE_FEATURES
        missing = {c: df[c].null_count() for c in new_cols
                   if c in df.columns and df[c].null_count() > 0}
        print(f"  {split}: {df.height:,} x {df.width} -> {path.name} "
              f"({time.time() - t:.0f}s)", flush=True)
        if missing:
            worst = sorted(missing.items(), key=lambda kv: -kv[1])[:5]
            print("    nulls (expected in the thinnest windows): "
                  + ", ".join(f"{c} {n:,} ({100 * n / df.height:.2f}%)" for c, n in worst),
                  flush=True)
        del df

    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
