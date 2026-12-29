#!/usr/bin/env python
"""
Stage 1 - full-population exploratory data analysis.

Reads all 108 monthly Parquet files once (524M trips), writes every summary
table the report and notebook need into ``artifacts/tables/``.

    python scripts/01_run_eda.py            # all years
    python scripts/01_run_eda.py --years 2024 2025

Runtime: ~10 minutes on 48 cores; peak RSS ~2 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, eda, features, io_utils  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="*", default=None)
    args = ap.parse_args()

    print(config.describe_config(), flush=True)
    out = config.TABLE_DIR

    # File-level inventory straight from Parquet footers (no data pages read).
    io_utils.row_counts_by_month(years=args.years).write_csv(out / "file_inventory.csv")

    acc = eda.run_full_eda(years=args.years)

    # ---- scalar / per-month tables ----------------------------------------
    pl.DataFrame(acc.monthly).write_csv(out / "monthly_profile.csv")
    pl.DataFrame(acc.nulls).write_csv(out / "missingness_by_month.csv")
    cleaning = pl.DataFrame(acc.cleaning)
    cleaning.write_csv(out / "cleaning_audit_by_month.csv")

    # Cleaning audit aggregated over the whole feed.
    overall = (
        cleaning.group_by("rule")
        .agg(
            pl.col("rows_rejected_by_rule").sum(),
            pl.col("rows_total").sum().alias("rows_total"),
        )
        .with_columns(
            (100 * pl.col("rows_rejected_by_rule") / pl.col("rows_total")).alias("pct_rejected")
        )
        .sort("rows_rejected_by_rule", descending=True)
    )
    overall.write_csv(out / "cleaning_audit_overall.csv")

    # Missingness aggregated over the whole feed.
    null_df = pl.DataFrame(acc.nulls)
    total_rows = int(null_df["rows"].sum())
    miss = pl.DataFrame(
        {
            "column": [c for c in io_utils.CANONICAL_SCHEMA],
            "missing": [int(null_df[c].sum()) for c in io_utils.CANONICAL_SCHEMA],
        }
    ).with_columns(
        pl.lit(total_rows).alias("rows_total"),
        (100 * pl.col("missing") / total_rows).alias("pct_missing"),
    ).sort("missing", descending=True)
    miss.write_csv(out / "missingness_overall.csv")

    # ---- histograms and population quantiles -------------------------------
    quantile_rows = []
    for col in eda.HISTOGRAM_SPECS:
        hist = eda.histogram_frame(acc, col)
        hist.write_csv(out / f"histogram_{col}.csv")
        qs = eda.quantiles_from_histogram(hist, [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
        quantile_rows.append({"column": col, **{f"p{q*100:g}": v for q, v in qs.items()}})
    pl.DataFrame(quantile_rows).write_csv(out / "population_quantiles.csv")

    # ---- grouped aggregates ------------------------------------------------
    groupings = {
        "hour_of_week": ["pickup_dayofweek", "pickup_hour"],
        "pu_zone": ["PULocationID"],
        "do_zone": ["DOLocationID"],
        "year_hour": ["pickup_year", "pickup_hour"],
        "borough_pair": ["pu_borough_code", "do_borough_code"],
        "od_pair": ["PULocationID", "DOLocationID"],
        "year_payment": ["pickup_year", "payment_type"],
        "year_ratecode": ["pickup_year", "RatecodeID"],
        "year_month_airport": ["pickup_year", "pickup_month", "is_airport_trip"],
        "tip_by_year": ["pickup_year"],
        "tip_by_hour": ["pickup_hour"],
    }
    zones = features.zone_reference()
    for name, keys in groupings.items():
        df = eda.add_means(acc.reduce_group(name, keys))
        # Attach human-readable zone / borough names where relevant.
        if name == "pu_zone":
            df = df.join(
                zones.select(pl.col("LocationID").alias("PULocationID"), "Borough", "zone_name"),
                on="PULocationID", how="left",
            )
        elif name == "do_zone":
            df = df.join(
                zones.select(pl.col("LocationID").alias("DOLocationID"), "Borough", "zone_name"),
                on="DOLocationID", how="left",
            )
        elif name == "od_pair":
            df = df.join(
                zones.select(pl.col("LocationID").alias("PULocationID"), pl.col("zone_name").alias("pu_zone")),
                on="PULocationID", how="left",
            ).join(
                zones.select(pl.col("LocationID").alias("DOLocationID"), pl.col("zone_name").alias("do_zone")),
                on="DOLocationID", how="left",
            ).sort("n", descending=True)
        df.write_csv(out / f"agg_{name}.csv")

    # Concentration of demand across origin-destination pairs.
    od = pl.read_csv(out / "agg_od_pair.csv")
    counts = od["n"].to_numpy()
    top = np.sort(counts)[::-1]
    pl.DataFrame(
        {
            "metric": ["n_pairs_observed", "gini", "share_top_100_pairs", "share_top_1pct_pairs"],
            "value": [
                float(len(counts)),
                eda.gini(counts),
                float(top[:100].sum() / counts.sum()),
                float(top[: max(1, len(top) // 100)].sum() / counts.sum()),
            ],
        }
    ).write_csv(out / "od_concentration.csv")

    print(f"\nAll EDA tables written to {out}")


if __name__ == "__main__":
    main()
