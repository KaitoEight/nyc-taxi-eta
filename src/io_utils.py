"""
Out-of-core access to the raw TLC Parquet files.

Why this module exists
----------------------
The 108 monthly files published by the NYC Taxi & Limousine Commission do *not*
share a single schema. Across 2017-2025 there are eight distinct physical
schemas: integer columns alternate between int32/int64, `passenger_count` and
`RatecodeID` switch between int64 and double, `store_and_fwd_flag` is string in
some files and large_string in others, the airport fee column is spelled
`airport_fee` before 2023-02 and `Airport_fee` afterwards, and 2025 adds a new
`cbd_congestion_fee` column for the Manhattan congestion-pricing programme.

A naive `scan_parquet("data/*.parquet")` therefore raises a schema-mismatch
error. Each file is instead scanned individually, projected onto one canonical
schema, and only then concatenated. Everything is returned as a Polars
*LazyFrame*, so 524 million rows are never materialised in RAM: filters,
aggregations and samples are pushed down into the Parquet readers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from . import config

_FILENAME_RE = re.compile(r"yellow_tripdata_(\d{4})-(\d{2})\.parquet$")

# Canonical physical schema that every month is cast to.
CANONICAL_SCHEMA: dict[str, pl.DataType] = {
    "VendorID": pl.Int32,
    "tpep_pickup_datetime": pl.Datetime("us"),
    "tpep_dropoff_datetime": pl.Datetime("us"),
    "passenger_count": pl.Float32,
    "trip_distance": pl.Float32,
    "RatecodeID": pl.Float32,
    "store_and_fwd_flag": pl.Utf8,
    "PULocationID": pl.Int32,
    "DOLocationID": pl.Int32,
    "payment_type": pl.Int32,
    "fare_amount": pl.Float32,
    "extra": pl.Float32,
    "mta_tax": pl.Float32,
    "tip_amount": pl.Float32,
    "tolls_amount": pl.Float32,
    "improvement_surcharge": pl.Float32,
    "total_amount": pl.Float32,
    "congestion_surcharge": pl.Float32,
    "airport_fee": pl.Float32,
    "cbd_congestion_fee": pl.Float32,
}

# Columns whose spelling drifted between vintages -> canonical name.
_ALIASES = {
    "Airport_fee": "airport_fee",
    "AIRPORT_FEE": "airport_fee",
    "Cbd_congestion_fee": "cbd_congestion_fee",
}


@dataclass(frozen=True)
class MonthFile:
    """One monthly Parquet file plus the period it nominally covers."""

    path: Path
    year: int
    month: int

    @property
    def period(self) -> str:
        return f"{self.year}-{self.month:02d}"


def discover_months(
    data_dir: Path | None = None,
    years: Sequence[int] | None = None,
) -> list[MonthFile]:
    """List the monthly files on disk, optionally restricted to given years."""
    data_dir = Path(data_dir or config.DATA_DIR)
    months: list[MonthFile] = []
    for path in sorted(data_dir.glob("yellow_tripdata_*.parquet")):
        m = _FILENAME_RE.search(path.name)
        if not m:
            continue
        year, month = int(m.group(1)), int(m.group(2))
        if years is not None and year not in years:
            continue
        months.append(MonthFile(path=path, year=year, month=month))
    if not months:
        raise FileNotFoundError(f"No TLC Parquet files found under {data_dir}")
    return months


def _available_columns(path: Path) -> set[str]:
    """Column names present in a Parquet file, read from its footer only."""
    return set(pl.scan_parquet(path).collect_schema().names())


def scan_month(mf: MonthFile, *, enforce_period: bool = True) -> pl.LazyFrame:
    """
    Lazily scan one monthly file and project it onto :data:`CANONICAL_SCHEMA`.

    Parameters
    ----------
    mf
        The month to read.
    enforce_period
        TLC files contain a small number of stray records whose pickup
        timestamp falls outside the nominal month (e.g. 2002 or 2098 dates
        caused by faulty meters). When True these rows are dropped, which is
        the published guidance for working with this feed.
    """
    present = _available_columns(mf.path)
    lf = pl.scan_parquet(mf.path)

    # Rename drifted spellings before casting.
    renames = {old: new for old, new in _ALIASES.items() if old in present}
    if renames:
        lf = lf.rename(renames)
        present = {renames.get(c, c) for c in present}

    # Build one expression per canonical column; absent columns become typed
    # nulls so that every month concatenates cleanly.
    projection = [
        (pl.col(name) if name in present else pl.lit(None)).cast(dtype).alias(name)
        for name, dtype in CANONICAL_SCHEMA.items()
    ]
    lf = lf.select(projection).with_columns(
        pl.lit(mf.year, dtype=pl.Int16).alias("src_year"),
        pl.lit(mf.month, dtype=pl.Int8).alias("src_month"),
    )

    if enforce_period:
        lf = lf.filter(
            (pl.col("tpep_pickup_datetime").dt.year() == mf.year)
            & (pl.col("tpep_pickup_datetime").dt.month() == mf.month)
        )
    return lf


def scan_all(
    years: Sequence[int] | None = None,
    months: Iterable[MonthFile] | None = None,
    *,
    enforce_period: bool = True,
) -> pl.LazyFrame:
    """One LazyFrame over every requested month, with a harmonised schema."""
    month_files = list(months) if months is not None else discover_months(years=years)
    frames = [scan_month(mf, enforce_period=enforce_period) for mf in month_files]
    return pl.concat(frames, how="vertical")


def row_counts_by_month(years: Sequence[int] | None = None) -> pl.DataFrame:
    """
    Rows per month taken from Parquet footer metadata (no data pages read).

    Used in the EDA to describe the volume profile of the feed, including the
    March-April 2020 collapse in demand.
    """
    import pyarrow.parquet as pq

    records = []
    for mf in discover_months(years=years):
        meta = pq.ParquetFile(mf.path).metadata
        records.append(
            {
                "period": mf.period,
                "year": mf.year,
                "month": mf.month,
                "rows": meta.num_rows,
                "row_groups": meta.num_row_groups,
                "file_mb": round(mf.path.stat().st_size / 1024**2, 1),
            }
        )
    return pl.DataFrame(records)


# --------------------------------------------------------------------------- #
# Taxi-zone reference data
# --------------------------------------------------------------------------- #
def load_zone_lookup() -> pl.DataFrame:
    """
    TLC taxi-zone dictionary enriched with the project's domain flags.

    Returns one row per LocationID (1-265) with borough, zone name, service
    zone, an integer borough code and the airport flag. The congestion-zone
    flag needs the zone centroid and is therefore added by
    :func:`src.features.zone_reference`, which joins the geometry.
    """
    zones = pl.read_csv(config.ZONE_LOOKUP_CSV)
    return zones.with_columns(
        pl.col("Borough")
        .replace_strict(config.BOROUGH_CODES, default=config.BOROUGH_CODES["Unknown"])
        .cast(pl.Int8)
        .alias("borough_code"),
        pl.col("LocationID").is_in(list(config.AIRPORT_ZONES)).alias("is_airport"),
    )


def load_zone_geometry() -> "pl.DataFrame":
    """
    Zone centroids and areas derived from the official TLC shapefile.

    The shapefile is projected in EPSG:2263 (NY State Plane, feet), which is
    what makes a metric centroid and area meaningful; the centroid is then
    re-projected to WGS84 so that great-circle distances between zone pairs can
    be computed in miles.
    """
    import geopandas as gpd

    gdf = gpd.read_file(config.ZONE_SHAPEFILE)
    gdf = gdf.to_crs(epsg=2263)
    gdf["zone_area_sqmi"] = gdf.geometry.area / 27_878_400.0  # sq ft -> sq mi
    centroids = gdf.geometry.centroid.to_crs(epsg=4326)
    out = pl.DataFrame(
        {
            "LocationID": gdf["LocationID"].astype("int32").to_numpy(),
            "zone_lat": centroids.y.to_numpy(),
            "zone_lon": centroids.x.to_numpy(),
            "zone_area_sqmi": gdf["zone_area_sqmi"].to_numpy(),
        }
    )
    # A handful of LocationIDs appear as multiple shapefile rows; average them.
    return out.group_by("LocationID").agg(pl.all().mean()).sort("LocationID")
