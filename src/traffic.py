"""
Causal rolling traffic state, and hourly weather.

Every feature built so far is static or historical: the calendar, the geometry,
and long-run averages per zone. None of them can tell the model what the city is
doing *right now*. That is the most likely reason the learning curve goes flat -
the model is not short of examples, it is short of state.

This module adds that state, and the word that matters is **causal**. A trip
starting at 18:04 may only be told about trips that had already *finished*
before 18:04. The implementation therefore keys every aggregate on the **dropoff**
timestamp, bins it, and reads the windows strictly preceding the pickup bin. No
in-flight trip and no future trip can reach the feature.

The aggregates are computed over the full cleaned feed - 496.7M trips - rather
than over the 21M-row modelling sample, because a 15-minute window inside one
zone is thin and needs every observation it can get.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import polars as pl

from . import config, features, io_utils

BIN_MINUTES = 15
WINDOWS = (15, 30, 60)          # minutes of history each feature looks back over


# --------------------------------------------------------------------------- #
# 1. Per-bin aggregates, keyed on dropoff time
# --------------------------------------------------------------------------- #
def _month_bins(mf: io_utils.MonthFile, zones: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Reduce one month to per-bin traffic aggregates at four levels."""
    lf = features.build_base_frame(io_utils.scan_month(mf), [mf.year], zones=zones)
    df = lf.select(
        pl.col("tpep_dropoff_datetime").dt.truncate(f"{BIN_MINUTES}m").alias("bin"),
        "PULocationID", "pu_borough_code", "is_airport_trip",
        pl.col("avg_speed_mph").cast(pl.Float64),
        pl.col("trip_duration_min").cast(pl.Float64),
        pl.col("trip_distance").cast(pl.Float64),
    ).collect()

    agg = [
        pl.len().alias("n"),
        pl.col("avg_speed_mph").sum().alias("sum_speed"),
        pl.col("trip_duration_min").sum().alias("sum_duration"),
        pl.col("trip_distance").sum().alias("sum_distance"),
    ]
    return {
        "zone": df.group_by("bin", "PULocationID").agg(agg),
        "borough": df.group_by("bin", "pu_borough_code").agg(agg),
        "city": df.group_by("bin").agg(agg),
        "airport": df.filter(pl.col("is_airport_trip") == 1).group_by("bin").agg(agg),
    }


def build_bin_aggregates(
    years: Sequence[int] | None = None, verbose: bool = True
) -> dict[str, pl.DataFrame]:
    """Scan every month once and accumulate the per-bin traffic aggregates."""
    zones = features.zone_reference()
    months = io_utils.discover_months(years=years)
    parts: dict[str, list[pl.DataFrame]] = {k: [] for k in ("zone", "borough", "city", "airport")}
    t0 = time.time()
    for i, mf in enumerate(months, 1):
        for key, frame in _month_bins(mf, zones).items():
            parts[key].append(frame)
        if verbose and (i % 12 == 0 or i == len(months)):
            print(f"    [{i:3d}/{len(months)}] {mf.period} ({time.time() - t0:.0f}s)", flush=True)

    out = {}
    for key, frames in parts.items():
        keys = {"zone": ["bin", "PULocationID"], "borough": ["bin", "pu_borough_code"],
                "city": ["bin"], "airport": ["bin"]}[key]
        stacked = pl.concat(frames, how="vertical")
        out[key] = (
            stacked.group_by(keys)
            .agg([pl.col(c).sum() for c in ("n", "sum_speed", "sum_duration", "sum_distance")])
            .sort(keys)
        )
        if verbose:
            print(f"    {key:<8} {out[key].height:>12,} bins", flush=True)
    return out


# --------------------------------------------------------------------------- #
# 2. Causal rolling windows
# --------------------------------------------------------------------------- #
def _rolling(df: pl.DataFrame, group: list[str], prefix: str) -> pl.DataFrame:
    """
    Trailing windows that stop strictly before the current bin.

    ``offset="-Xm"`` with ``closed="left"`` gives the half-open interval
    [t - X, t). The current bin is excluded, which is what makes the feature
    usable by a trip whose pickup falls inside that bin.
    """
    exprs = []
    for w in WINDOWS:
        exprs += [
            pl.col("n").sum().alias(f"{prefix}_n_{w}"),
            pl.col("sum_speed").sum().alias(f"{prefix}_ss_{w}"),
            pl.col("sum_duration").sum().alias(f"{prefix}_sd_{w}"),
            pl.col("sum_distance").sum().alias(f"{prefix}_sx_{w}"),
        ]
    frames = []
    for w in WINDOWS:
        sub = df.rolling(index_column="bin", period=f"{w}m", offset=f"-{w}m",
                         closed="left", group_by=group).agg(
            pl.col("n").sum().alias(f"{prefix}_n_{w}"),
            pl.col("sum_speed").sum().alias(f"{prefix}_ss_{w}"),
            pl.col("sum_distance").sum().alias(f"{prefix}_sx_{w}"),
            pl.col("sum_duration").sum().alias(f"{prefix}_sd_{w}"),
        )
        frames.append(sub)
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, on=group + ["bin"], how="left")

    # Turn the sums into interpretable rates. Mean speed is the per-trip mean;
    # "harmonic" pace is total minutes over total miles, which is what a
    # dispatcher actually experiences on a corridor.
    for w in WINDOWS:
        out = out.with_columns(
            pl.when(pl.col(f"{prefix}_n_{w}") > 0)
            .then(pl.col(f"{prefix}_ss_{w}") / pl.col(f"{prefix}_n_{w}"))
            .otherwise(None).cast(pl.Float32).alias(f"{prefix}_speed_{w}"),
            pl.when(pl.col(f"{prefix}_sx_{w}") > 0.1)
            .then(pl.col(f"{prefix}_sd_{w}") / pl.col(f"{prefix}_sx_{w}"))
            .otherwise(None).cast(pl.Float32).alias(f"{prefix}_pace_{w}"),
            pl.col(f"{prefix}_n_{w}").cast(pl.Float32).log1p().alias(f"{prefix}_vol_{w}"),
        ).drop([f"{prefix}_ss_{w}", f"{prefix}_sd_{w}", f"{prefix}_sx_{w}",
                f"{prefix}_n_{w}"])
    return out


def build_traffic_state(aggregates: dict[str, pl.DataFrame], verbose: bool = True) -> dict[str, pl.DataFrame]:
    """Rolling, strictly-prior traffic state at each of the four levels."""
    specs = {
        "zone": (["PULocationID"], "zone"),
        "borough": (["pu_borough_code"], "boro"),
        "city": ([], "city"),
        "airport": ([], "air"),
    }
    out = {}
    for key, (group, prefix) in specs.items():
        t0 = time.time()
        out[key] = _rolling(aggregates[key], group, prefix)
        if verbose:
            print(f"    {key:<8} rolled in {time.time() - t0:.0f}s "
                  f"-> {out[key].width - len(group) - 1} features", flush=True)
    return out


# --------------------------------------------------------------------------- #
# 3. Typical-conditions reference, fitted on training years only
# --------------------------------------------------------------------------- #
def build_typical_profile(years: Sequence[int] = config.TRAIN_YEARS) -> pl.DataFrame:
    """
    Median speed per zone and hour-of-week, from the training period.

    This is the denominator of the congestion ratio: it turns "traffic is moving
    at 7 mph" into "traffic is moving at 65% of its usual speed here, at this
    hour of this weekday", which is the quantity a driver actually reacts to.
    """
    zones = features.zone_reference()
    parts = []
    for mf in io_utils.discover_months(years=years):
        df = (
            features.build_base_frame(io_utils.scan_month(mf), [mf.year], zones=zones)
            .select(
                "PULocationID",
                (pl.col("pickup_dayofweek").cast(pl.Int16) * 24
                 + pl.col("pickup_hour").cast(pl.Int16)).alias("hour_of_week"),
                pl.col("avg_speed_mph").cast(pl.Float64),
            )
            .collect()
            .group_by("PULocationID", "hour_of_week")
            .agg(pl.len().alias("n"), pl.col("avg_speed_mph").sum().alias("ss"))
        )
        parts.append(df)
    return (
        pl.concat(parts, how="vertical")
        .group_by("PULocationID", "hour_of_week")
        .agg(pl.col("n").sum(), pl.col("ss").sum())
        .with_columns((pl.col("ss") / pl.col("n")).cast(pl.Float32).alias("typical_zone_speed"))
        .select("PULocationID", "hour_of_week", "typical_zone_speed")
    )


# --------------------------------------------------------------------------- #
# 4. Attach to a modelling table
# --------------------------------------------------------------------------- #
TRAFFIC_FEATURES = (
    [f"zone_{k}_{w}" for k in ("speed", "pace", "vol") for w in WINDOWS]
    + [f"boro_{k}_{w}" for k in ("speed", "pace", "vol") for w in WINDOWS]
    + [f"city_{k}_{w}" for k in ("speed", "pace", "vol") for w in WINDOWS]
    + [f"air_{k}_{w}" for k in ("speed", "pace", "vol") for w in WINDOWS]
    + ["congestion_ratio_zone_30", "congestion_ratio_city_30", "demand_surge_zone_15"]
)


def attach_traffic(
    df: pl.DataFrame, state: dict[str, pl.DataFrame], typical: pl.DataFrame
) -> pl.DataFrame:
    """Join the rolling state onto a modelling table and derive the ratios."""
    out = df.with_columns(
        pl.col("tpep_pickup_datetime").dt.truncate(f"{BIN_MINUTES}m").alias("bin"),
        (pl.col("pickup_dayofweek").cast(pl.Int16) * 24
         + pl.col("pickup_hour").cast(pl.Int16)).alias("hour_of_week"),
    )
    out = (
        out.join(state["zone"], on=["bin", "PULocationID"], how="left")
        .join(state["borough"], on=["bin", "pu_borough_code"], how="left")
        .join(state["city"], on="bin", how="left")
        .join(state["airport"], on="bin", how="left")
        .join(typical, on=["PULocationID", "hour_of_week"], how="left")
    )
    return out.with_columns(
        # How far below (or above) its own normal is this zone moving?
        (pl.col("zone_speed_30") / pl.col("typical_zone_speed"))
        .cast(pl.Float32).alias("congestion_ratio_zone_30"),
        (pl.col("city_speed_30") / pl.col("city_speed_60"))
        .cast(pl.Float32).alias("congestion_ratio_city_30"),
        # Short-term demand spike at the pickup zone, relative to the city.
        (pl.col("zone_vol_15") - pl.col("city_vol_15"))
        .cast(pl.Float32).alias("demand_surge_zone_15"),
    ).drop(["bin", "hour_of_week", "typical_zone_speed"])


# --------------------------------------------------------------------------- #
# 5. Weather
# --------------------------------------------------------------------------- #
WEATHER_FEATURES = ["precipitation", "snowfall", "snow_depth", "temperature_2m",
                    "wind_speed_10m", "rain_last_3h", "is_wet", "is_snowy"]


def fetch_weather(start: str = "2017-01-01", end: str = "2025-12-31",
                  cache: Path | None = None) -> pl.DataFrame:
    """
    Hourly NYC weather from the Open-Meteo historical archive (Central Park).

    One station for the whole city is a real simplification - a thunderstorm can
    sit over Brooklyn and miss Manhattan - but precipitation at this scale is
    correlated enough across the five boroughs that an hourly city-wide series
    carries most of the usable signal.
    """
    import io
    import urllib.request

    cache = Path(cache or config.REFERENCE_DIR / "nyc_weather_hourly.parquet")
    if cache.exists():
        return pl.read_parquet(cache)

    fields = "precipitation,snowfall,snow_depth,temperature_2m,wind_speed_10m"
    frames = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude=40.78&longitude=-73.97"
            f"&start_date={max(start, f'{year}-01-01')}"
            f"&end_date={min(end, f'{year}-12-31')}"
            f"&hourly={fields}&timezone=America%2FNew_York&format=csv"
        )
        with urllib.request.urlopen(url, timeout=120) as resp:
            raw = resp.read().decode()
        # The CSV carries three metadata lines before the hourly block.
        body = raw[raw.index("time,"):]
        frames.append(pl.read_csv(io.StringIO(body), try_parse_dates=True))
        print(f"    weather {year}: {frames[-1].height:,} hours", flush=True)

    df = pl.concat(frames, how="vertical")
    df.columns = [c.split(" (")[0] for c in df.columns]
    df = (
        df.rename({"time": "weather_hour"})
        .sort("weather_hour")
        .with_columns(
            pl.col("precipitation").rolling_sum(window_size=3, min_samples=1)
            .cast(pl.Float32).alias("rain_last_3h"),
            (pl.col("precipitation") > 0.1).cast(pl.Int8).alias("is_wet"),
            (pl.col("snowfall") > 0.1).cast(pl.Int8).alias("is_snowy"),
        )
        .with_columns([pl.col(c).cast(pl.Float32) for c in
                       ("precipitation", "snowfall", "snow_depth",
                        "temperature_2m", "wind_speed_10m")])
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache)
    return df


def attach_weather(df: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """Join hourly weather onto a modelling table by truncated pickup hour."""
    return (
        df.with_columns(pl.col("tpep_pickup_datetime").dt.truncate("1h").alias("weather_hour"))
        .join(weather, on="weather_hour", how="left")
        .drop("weather_hour")
    )


# --------------------------------------------------------------------------- #
# 6. Route geometry, available without any external data
# --------------------------------------------------------------------------- #
ROUTE_FEATURES = ["detour_ratio", "pair_distance_residual", "river_crossing",
                  "from_jfk", "to_jfk", "from_lga", "to_lga", "from_ewr", "to_ewr",
                  "airport_x_distance", "airport_x_rush"]

#: Borough pairs that cannot be driven without a bridge or tunnel.
_RIVER_PAIRS = {
    (0, 1), (1, 0),   # Manhattan <-> Brooklyn
    (0, 2), (2, 0),   # Manhattan <-> Queens
    (0, 3), (3, 0),   # Manhattan <-> Bronx
    (0, 5), (5, 0),   # Manhattan <-> Newark
    (0, 4), (4, 0),   # Manhattan <-> Staten Island
    (1, 4), (4, 1), (2, 4), (4, 2), (3, 4), (4, 3),
}


def add_route_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Shape-of-the-route features derived from columns already present.

    ``detour_ratio`` separates "18 miles on a motorway" from "18 miles of
    doubling back through traffic": the same odometer distance over a very
    different straight-line gap means a very different speed.
    """
    pair = pl.struct("pu_borough_code", "do_borough_code")
    return df.with_columns(
        (pl.col("trip_distance") / (pl.col("centroid_distance_mi") + 0.1))
        .cast(pl.Float32).alias("detour_ratio"),
        (pl.col("trip_distance") - pl.col("pair_hist_distance_med"))
        .cast(pl.Float32).alias("pair_distance_residual"),
        pair.map_elements(
            lambda s: int((s["pu_borough_code"], s["do_borough_code"]) in _RIVER_PAIRS),
            return_dtype=pl.Int8,
        ).alias("river_crossing"),
        # Direction matters: leaving JFK means a terminal queue, arriving does not.
        (pl.col("PULocationID") == 132).cast(pl.Int8).alias("from_jfk"),
        (pl.col("DOLocationID") == 132).cast(pl.Int8).alias("to_jfk"),
        (pl.col("PULocationID") == 138).cast(pl.Int8).alias("from_lga"),
        (pl.col("DOLocationID") == 138).cast(pl.Int8).alias("to_lga"),
        (pl.col("PULocationID") == 1).cast(pl.Int8).alias("from_ewr"),
        (pl.col("DOLocationID") == 1).cast(pl.Int8).alias("to_ewr"),
        (pl.col("is_airport_trip") * pl.col("trip_distance"))
        .cast(pl.Float32).alias("airport_x_distance"),
        (pl.col("is_airport_trip") * pl.col("is_rush_hour")).cast(pl.Int8).alias("airport_x_rush"),
    )
