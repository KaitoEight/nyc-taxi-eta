"""
Central configuration: every magic number used anywhere in the project lives here.

Keeping thresholds, paths and split boundaries in one module means an experiment
can be reproduced exactly from a single file, and the report can cite concrete
values without hunting through notebook cells.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"                     # 108 monthly TLC Parquet files
REFERENCE_DIR = PROJECT_ROOT / "reference"           # taxi zone lookup + shapefile
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"
TABLE_DIR = ARTIFACT_DIR / "tables"
MODEL_DIR = ARTIFACT_DIR / "models"
CACHE_DIR = ARTIFACT_DIR / "cache"                   # materialised modelling tables

ZONE_LOOKUP_CSV = REFERENCE_DIR / "taxi_zone_lookup.csv"
ZONE_SHAPEFILE = REFERENCE_DIR / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"

for _d in (ARTIFACT_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# 2. Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
N_JOBS = min(32, os.cpu_count() or 8)

# --------------------------------------------------------------------------- #
# 3. Temporal design
# --------------------------------------------------------------------------- #
# The dataset spans 2017-01 .. 2025-12. Rather than a random split (which lets
# the model interpolate between neighbouring trips and silently inflates the
# score), the project uses an *out-of-time* design that mirrors deployment:
#   fit on the past -> tune on the following year -> report on the year after.
TRAIN_YEARS = (2017, 2018, 2019, 2020, 2021, 2022, 2023)
VALID_YEARS = (2024,)
TEST_YEARS = (2025,)

# Pandemic window, used for the regime-shift ablation in section 5 of the report.
COVID_YEARS = (2020, 2021)

# Rows sampled per calendar month. Equal-per-month sampling stops 2017-2019
# (300M rows) from swamping the post-pandemic regime we actually predict on.
ROWS_PER_MONTH_TRAIN = 250_000
ROWS_PER_MONTH_VALID = 250_000
ROWS_PER_MONTH_TEST = 250_000

# --------------------------------------------------------------------------- #
# 4. Cleaning thresholds (justified empirically in scripts/01_profile_raw.py)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CleaningRules:
    """Physically/contractually plausible ranges for a NYC yellow-cab trip."""

    # Target: trip duration in minutes. 1 min removes meter glitches, 180 min is
    # beyond the 99.99th percentile and typically indicates a meter left running.
    min_duration_min: float = 1.0
    max_duration_min: float = 180.0

    # Odometer distance in miles. NYC's furthest legal yellow-cab fare is ~60mi.
    min_distance_mi: float = 0.1
    max_distance_mi: float = 60.0

    # Average speed sanity check (mph): removes GPS/meter disagreement.
    min_speed_mph: float = 1.0
    max_speed_mph: float = 70.0

    # Fare regulated minimum is $2.50 (pre-2022) / $3.00 (post-2022).
    min_fare: float = 2.5
    max_fare: float = 500.0

    min_passengers: int = 1
    max_passengers: int = 6

    # Valid TLC taxi zones are 1..263 (264/265 are "Unknown" placeholders).
    max_location_id: int = 263

    # Tip ratio guard for the classification task (tip/fare).
    max_tip_ratio: float = 3.0


CLEANING = CleaningRules()

# --------------------------------------------------------------------------- #
# 5. Target definitions
# --------------------------------------------------------------------------- #
REG_TARGET = "trip_duration_min"          # regression: ETA in minutes
CLF_TARGET = "generous_tip"               # classification: tip >= 25% of fare
TIP_THRESHOLD = 0.25

# A second label on the same population, used only for the imbalance study.
# "Generous tip" turns out to be almost perfectly balanced, so resampling it
# has nothing to correct; refusing to tip at all is genuinely rare (~7% of card
# trips), which is where the imbalance machinery can actually be judged.
CLF_TARGET_RARE = "no_tip"
NO_TIP_THRESHOLD = 0.001

# --------------------------------------------------------------------------- #
# 6. Leakage policy
# --------------------------------------------------------------------------- #
# Columns recorded only when the meter is switched OFF. None of them can be
# observed at the moment a duration prediction is needed, so all are banned
# from the regression feature matrix.
POST_TRIP_COLUMNS = [
    "tpep_dropoff_datetime",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "airport_fee",
    "cbd_congestion_fee",
    "payment_type",
    "trip_duration_min",
    "avg_speed_mph",
]

# --------------------------------------------------------------------------- #
# 7. Feature families for the two regression scenarios
# --------------------------------------------------------------------------- #
# Scenario A ("dispatch time"): the strictest, most honest setting. The odometer
# distance is NOT yet known, so the model may only use the historical typical
# distance of that origin->destination pair, learnt from training data.
# Scenario B ("planned route known"): a routing engine has supplied an expected
# trip distance; we proxy that with the recorded odometer distance.
TIME_FEATURES = [
    "pickup_hour",
    "pickup_minute_of_day",
    "pickup_dayofweek",
    "pickup_month",
    "pickup_year",
    "pickup_week_of_year",
    "is_weekend",
    "is_holiday",
    "is_rush_hour",
    "is_night",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

SPATIAL_FEATURES = [
    "PULocationID",
    "DOLocationID",
    "pu_borough_code",
    "do_borough_code",
    "same_borough",
    "pu_is_airport",
    "do_is_airport",
    "is_airport_trip",
    "pu_in_congestion_zone",
    "do_in_congestion_zone",
    "crosses_congestion_boundary",
    "centroid_distance_mi",
    "bearing_deg",
    "pu_zone_area_sqmi",
    "do_zone_area_sqmi",
]

TRIP_FEATURES = [
    "passenger_count",
    "ratecode_std",
    "ratecode_jfk",
    "ratecode_negotiated",
    "ratecode_missing",
    "store_and_fwd",
    "vendor_id",
]

# Historical encodings (fitted on the training partition only).
HISTORY_FEATURES = [
    "pair_hist_duration_med",
    "pair_hist_distance_med",
    "pair_hist_speed_med",
    "pair_hist_count_log",
    "pu_hour_hist_speed_med",
    "borough_pair_hist_speed_med",
    "expected_duration_hist",      # pair distance / (pu,hour) speed -> physical prior
]

FEATURES_SCENARIO_A = (
    TIME_FEATURES + SPATIAL_FEATURES + TRIP_FEATURES + HISTORY_FEATURES
)
FEATURES_SCENARIO_B = FEATURES_SCENARIO_A + ["trip_distance", "log_trip_distance"]

# Features usable for tip classification. The tip is decided *after* the ride,
# so fare components are legitimate inputs -- but `total_amount` must be dropped
# because it contains the tip itself (direct target leakage).
# The congestion surcharge and airport fee are deliberately absent: each is a
# fixed amount triggered by a condition the matrix already states exactly
# (`pu_in_congestion_zone`, `is_airport_trip`), so including them would add a
# near-duplicate of an existing column rather than new information.
CLF_FEATURES = (
    FEATURES_SCENARIO_B
    + [
        "fare_amount",
        "extra",
        "tolls_amount",
        "mta_tax",
        "improvement_surcharge",
        "trip_duration_min",
        "avg_speed_mph",
        "fare_per_mile",
        "fare_per_minute",
    ]
)

CATEGORICAL_FEATURES = [
    "PULocationID",
    "DOLocationID",
    "pu_borough_code",
    "do_borough_code",
    "vendor_id",
    "pickup_dayofweek",
    "pickup_hour",
]

# --------------------------------------------------------------------------- #
# 8. Domain constants
# --------------------------------------------------------------------------- #
AIRPORT_ZONES = {132: "JFK", 138: "LaGuardia", 1: "Newark (EWR)"}

BOROUGH_CODES = {
    "Manhattan": 0,
    "Brooklyn": 1,
    "Queens": 2,
    "Bronx": 3,
    "Staten Island": 4,
    "EWR": 5,
    "Unknown": 6,
}

# Manhattan Central Business District: the zone subject to the congestion
# surcharge and, from January 2025, the CBD congestion fee. Rather than hard-code
# a list of zone IDs - which is both unverifiable and easy to get wrong - the
# membership is derived geometrically in `features.zone_reference()`: a Manhattan
# zone whose centroid lies south of 60th Street. The boundary latitude below is
# 60th Street at Central Park South.
CBD_NORTH_BOUNDARY_LAT = 40.7644

RATECODE_LABELS = {
    1: "Standard rate",
    2: "JFK flat fare",
    3: "Newark",
    4: "Nassau/Westchester",
    5: "Negotiated fare",
    6: "Group ride",
    99: "Unknown",
}

PAYMENT_LABELS = {
    0: "Flex fare",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}

# --------------------------------------------------------------------------- #
# 9. Plotting
# --------------------------------------------------------------------------- #
FIG_DPI = 150
PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#e07b39",
    "accent": "#2e8b57",
    "warn": "#c0392b",
    "neutral": "#6c7a89",
}


def describe_config() -> str:
    """Human-readable summary, printed at the top of every script run."""
    return (
        f"CMP6202 NYC Taxi project v1.0\n"
        f"  data dir      : {DATA_DIR}\n"
        f"  train years   : {TRAIN_YEARS}\n"
        f"  valid years   : {VALID_YEARS}\n"
        f"  test years    : {TEST_YEARS}\n"
        f"  rows/month    : train={ROWS_PER_MONTH_TRAIN:,} "
        f"valid={ROWS_PER_MONTH_VALID:,} test={ROWS_PER_MONTH_TEST:,}\n"
        f"  random_state  : {RANDOM_STATE}\n"
        f"  n_jobs        : {N_JOBS}"
    )
