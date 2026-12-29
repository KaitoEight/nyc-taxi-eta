"""
Unit tests for the parts of the pipeline where a silent error would invalidate
the results rather than crash the run.

Run with:   .venv/bin/python -m pytest tests -q

The tests deliberately avoid touching the 7 GB of raw data except for a single
row-group of one month, so the whole suite finishes in a few seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, datasets, eda, features, io_utils, models  # noqa: E402

# The raw monthly files are not in the repository (see README)
needs_raw_data = pytest.mark.skipif(
    not list((Path(__file__).resolve().parents[1] / "data").glob("yellow_tripdata_*.parquet")),
    reason="raw TLC files have not been downloaded",
)


# --------------------------------------------------------------------------- #
# Schema harmonisation
# --------------------------------------------------------------------------- #
@needs_raw_data
def test_every_month_maps_to_the_canonical_schema():
    """The eight physical TLC schemas must all project onto one logical schema."""
    months = io_utils.discover_months()
    assert len(months) >= 100
    # One file from each era where the published schema is known to change.
    probes = [m for m in months if m.period in
              {"2017-01", "2018-06", "2019-01", "2021-06", "2023-06", "2025-06"}]
    assert len(probes) == 6
    expected = list(io_utils.CANONICAL_SCHEMA) + ["src_year", "src_month"]
    for mf in probes:
        schema = io_utils.scan_month(mf).collect_schema()
        assert list(schema.names()) == expected, f"{mf.period} diverges"
        for name, dtype in io_utils.CANONICAL_SCHEMA.items():
            assert schema[name] == dtype, f"{mf.period}.{name} is {schema[name]}"


@needs_raw_data
def test_out_of_period_rows_are_dropped():
    """TLC files contain stray timestamps from other years; they must not survive."""
    mf = [m for m in io_utils.discover_months() if m.period == "2019-01"][0]
    kept = (
        io_utils.scan_month(mf)
        .select(
            pl.col("tpep_pickup_datetime").dt.year().min().alias("min_y"),
            pl.col("tpep_pickup_datetime").dt.year().max().alias("max_y"),
            pl.col("tpep_pickup_datetime").dt.month().min().alias("min_m"),
            pl.col("tpep_pickup_datetime").dt.month().max().alias("max_m"),
        )
        .collect()
    )
    assert kept["min_y"][0] == kept["max_y"][0] == 2019
    assert kept["min_m"][0] == kept["max_m"][0] == 1


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def toy_trips() -> pl.LazyFrame:
    """A hand-built frame containing one row per failure mode."""
    import datetime as dt

    base = dt.datetime(2023, 6, 15, 9, 0)
    rows = {
        "VendorID": [1] * 7,
        "tpep_pickup_datetime": [base] * 7,
        "tpep_dropoff_datetime": [
            base + dt.timedelta(minutes=12),   # 0 valid
            base + dt.timedelta(seconds=20),   # 1 too short
            base + dt.timedelta(hours=5),      # 2 too long
            base + dt.timedelta(minutes=12),   # 3 distance too long
            base + dt.timedelta(minutes=1),    # 4 impossible speed
            base + dt.timedelta(minutes=12),   # 5 negative fare
            base + dt.timedelta(minutes=12),   # 6 invalid zone
        ],
        "passenger_count": [1.0] * 7,
        "trip_distance": [2.5, 0.4, 3.0, 400.0, 40.0, 2.5, 2.5],
        "RatecodeID": [1.0] * 7,
        "store_and_fwd_flag": ["N"] * 7,
        "PULocationID": [142] * 6 + [265],
        "DOLocationID": [100] * 7,
        "payment_type": [1] * 7,
        "fare_amount": [14.0, 4.0, 60.0, 14.0, 14.0, -5.0, 14.0],
        "extra": [0.0] * 7, "mta_tax": [0.5] * 7, "tip_amount": [3.0] * 7,
        "tolls_amount": [0.0] * 7, "improvement_surcharge": [0.3] * 7,
        "total_amount": [17.8] * 7, "congestion_surcharge": [2.5] * 7,
        "airport_fee": [0.0] * 7, "cbd_congestion_fee": [0.0] * 7,
        "src_year": [2023] * 7, "src_month": [6] * 7,
    }
    return pl.DataFrame(rows).lazy()


def test_cleaning_keeps_only_the_valid_row(toy_trips):
    cleaned = features.apply_cleaning(features.add_trip_basics(toy_trips)).collect()
    assert cleaned.height == 1
    assert cleaned["trip_distance"][0] == pytest.approx(2.5)


def test_cleaning_audit_totals_are_consistent(toy_trips):
    audit = features.cleaning_audit(features.add_trip_basics(toy_trips))
    assert audit["rows_total"][0] == 7
    # The cumulative column is monotonically non-increasing by construction.
    remaining = audit["rows_remaining_cumulative"].to_list()
    assert remaining == sorted(remaining, reverse=True)
    assert remaining[-1] == 1


def test_duration_and_speed_are_derived_correctly(toy_trips):
    df = features.add_trip_basics(toy_trips).collect()
    assert df["trip_duration_min"][0] == pytest.approx(12.0)
    assert df["avg_speed_mph"][0] == pytest.approx(2.5 / (12 / 60), rel=1e-4)


# --------------------------------------------------------------------------- #
# Leakage policy
# --------------------------------------------------------------------------- #
def test_no_post_trip_column_reaches_the_regression_features():
    """The central correctness property of the whole project."""
    banned = set(config.POST_TRIP_COLUMNS)
    for scenario in (config.FEATURES_SCENARIO_A, config.FEATURES_SCENARIO_B):
        assert banned.isdisjoint(scenario), banned & set(scenario)


def test_scenario_a_withholds_the_odometer_distance():
    assert "trip_distance" not in config.FEATURES_SCENARIO_A
    assert "log_trip_distance" not in config.FEATURES_SCENARIO_A
    assert "trip_distance" in config.FEATURES_SCENARIO_B
    # Scenario B must be a strict superset: the comparison is otherwise unfair.
    assert set(config.FEATURES_SCENARIO_A) < set(config.FEATURES_SCENARIO_B)


def test_classification_features_exclude_the_total_that_contains_the_tip():
    assert "total_amount" not in config.CLF_FEATURES
    assert "tip_amount" not in config.CLF_FEATURES
    assert "tip_ratio" not in config.CLF_FEATURES


def test_split_years_do_not_overlap():
    years = [config.TRAIN_YEARS, config.VALID_YEARS, config.TEST_YEARS]
    flat = [y for group in years for y in group]
    assert len(flat) == len(set(flat))
    assert max(config.TRAIN_YEARS) < min(config.VALID_YEARS) < min(config.TEST_YEARS)


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def test_cyclical_encodings_wrap_around():
    """23:59 and 00:00 must be neighbours in the encoded space."""
    import datetime as dt

    times = [dt.datetime(2023, 6, 15, 23, 59), dt.datetime(2023, 6, 16, 0, 0),
             dt.datetime(2023, 6, 15, 12, 0)]
    lf = pl.DataFrame({"tpep_pickup_datetime": times}).lazy()
    df = features.add_calendar_features(lf, [2023]).collect()
    late = np.array([df["hour_sin"][0], df["hour_cos"][0]])
    midnight = np.array([df["hour_sin"][1], df["hour_cos"][1]])
    noon = np.array([df["hour_sin"][2], df["hour_cos"][2]])
    assert np.linalg.norm(late - midnight) < np.linalg.norm(late - noon)


def test_holiday_flag_marks_us_independence_day():
    import datetime as dt

    lf = pl.DataFrame(
        {"tpep_pickup_datetime": [dt.datetime(2023, 7, 4, 10), dt.datetime(2023, 7, 6, 10)]}
    ).lazy()
    df = features.add_calendar_features(lf, [2023]).collect()
    assert df["is_holiday"].to_list() == [1, 0]


def test_congestion_zone_is_the_manhattan_cbd():
    """
    The derived CBD must contain the zones the 2025 tolling zone contains and
    none of upper Manhattan. Checking by name is the point: a hard-coded list of
    LocationIDs cannot be reviewed, a list of zone names can.
    """
    zones = features.zone_reference()
    inside = set(zones.filter(pl.col("in_congestion_zone"))["zone_name"].to_list())
    outside = set(zones.filter(~pl.col("in_congestion_zone"))["zone_name"].to_list())

    for name in ["Battery Park", "Financial District North", "SoHo", "Midtown Center",
                 "Times Sq/Theatre District", "East Village", "Union Sq",
                 "West Chelsea/Hudson Yards", "Murray Hill"]:
        assert name in inside, f"{name} should be inside the CBD"
    for name in ["Central Harlem", "Central Park", "Upper East Side North",
                 "Lincoln Square East", "Inwood", "Washington Heights North",
                 "Midtown North", "JFK Airport", "Astoria"]:
        assert name in outside, f"{name} should be outside the CBD"
    assert 35 <= len(inside) <= 45, f"{len(inside)} zones is not a plausible CBD"


def test_airport_zones_are_flagged():
    zones = features.zone_reference()
    flagged = set(zones.filter(pl.col("is_airport"))["zone_name"].to_list())
    assert {"JFK Airport", "LaGuardia Airport", "Newark Airport"} <= flagged


def test_centroid_distance_matches_a_known_pair():
    """JFK (132) to Midtown Center (161) is roughly 13 miles as the crow flies."""
    lf = pl.DataFrame({"PULocationID": [132], "DOLocationID": [161]}).lazy()
    df = features.add_spatial_features(lf).collect()
    assert 11.0 < df["centroid_distance_mi"][0] < 15.0
    assert df["pu_is_airport"][0] == 1
    assert df["do_in_congestion_zone"][0] == 1


# --------------------------------------------------------------------------- #
# Historical encodings
# --------------------------------------------------------------------------- #
def _encoder_fixture_frame(n_common: int = 400, n_rare: int = 2) -> pl.LazyFrame:
    """A common zone pair (slow) and a rare one (absurdly fast)."""
    rows = {
        "PULocationID": [10] * n_common + [20] * n_rare,
        "DOLocationID": [11] * n_common + [21] * n_rare,
        "pu_borough_code": [1] * (n_common + n_rare),
        "do_borough_code": [1] * (n_common + n_rare),
        "pickup_hour": [8] * (n_common + n_rare),
        "trip_duration_min": [20.0] * n_common + [1.0] * n_rare,
        "trip_distance": [4.0] * n_common + [4.0] * n_rare,
        "avg_speed_mph": [12.0] * n_common + [240.0] * n_rare,
    }
    return pl.DataFrame(rows).lazy()


def test_shrinkage_pulls_rare_groups_towards_the_parent():
    enc = features.HistoryEncoder(smoothing=50.0).fit(_encoder_fixture_frame())
    stats = enc.pair_stats.sort("PULocationID")
    common = stats.filter(pl.col("PULocationID") == 10)["pair_hist_duration_med"][0]
    rare = stats.filter(pl.col("PULocationID") == 20)["pair_hist_duration_med"][0]
    # The 400-trip pair keeps its own median; the 2-trip pair is dragged upwards.
    assert common == pytest.approx(20.0, abs=0.5)
    assert rare > 5.0, "a 2-observation group was trusted far too much"


def test_unseen_pairs_fall_back_to_global_medians_without_nulls():
    enc = features.HistoryEncoder(smoothing=50.0).fit(_encoder_fixture_frame())
    unseen = pl.DataFrame(
        {"PULocationID": [999], "DOLocationID": [888],
         "pu_borough_code": [1], "do_borough_code": [1], "pickup_hour": [8]}
    ).lazy()
    out = enc.transform(unseen).collect()
    for col in config.HISTORY_FEATURES:
        assert out[col].null_count() == 0, col
    assert out["pair_hist_duration_med"][0] == pytest.approx(enc.global_stats["g_duration"])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_regression_metrics_on_a_known_example():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    p = np.array([12.0, 18.0, 33.0, 36.0])
    m = models.regression_metrics(y, p)
    assert m["MAE"] == pytest.approx(2.75)
    assert m["RMSE"] == pytest.approx(np.sqrt((4 + 4 + 9 + 16) / 4))
    assert m["within_5min_%"] == pytest.approx(100.0)
    assert m["bias_min"] == pytest.approx(-0.25)


def test_predictions_are_never_negative_in_the_metrics():
    """A learner may extrapolate below zero; the metric must clip, not reward it."""
    y = np.array([5.0, 5.0])
    m = models.regression_metrics(y, np.array([-10.0, 5.0]))
    assert m["MAE"] == pytest.approx(2.5)


def test_classification_metrics_handle_a_degenerate_prediction():
    y = np.array([0, 0, 0, 1])
    m = models.classification_metrics(y, np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.9]))
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["recall"] == 0.0          # never predicts the positive class
    assert m["roc_auc"] == pytest.approx(1.0)  # yet ranks it perfectly


def test_column_passthrough_baseline_reads_the_right_column():
    names = ["a", "pair_hist_duration_med", "c"]
    X = np.array([[1.0, 7.0, 3.0], [4.0, 9.0, 6.0]])
    est = models.ColumnPassthroughRegressor("pair_hist_duration_med", names).fit(X)
    assert est.predict(X).tolist() == [7.0, 9.0]


def test_batched_prediction_matches_a_single_call():
    """Blocked prediction must be an implementation detail, not a behaviour change."""
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(3)
    X = rng.normal(size=(5000, 3))
    y = X @ np.array([1.0, -2.0, 0.5])
    model = LinearRegression().fit(X, y)
    whole = models.predict_in_batches(model, X, batch_size=10_000)
    blocked = models.predict_in_batches(model, X, batch_size=137)
    assert blocked.shape == (5000,)
    assert np.allclose(whole, blocked)
    assert np.allclose(blocked, model.predict(X))


def test_batched_probabilities_match_a_single_call():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 3))
    y = (X[:, 0] + rng.normal(scale=0.3, size=2000) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    blocked = models.predict_proba_in_batches(model, X, batch_size=111)
    assert np.allclose(blocked, model.predict_proba(X)[:, 1])


def test_log_target_wrapper_round_trips():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = np.exp(0.5 * X[:, 0] + 2.0)
    model = models.LogTargetRegressor(LinearRegression()).fit(X, y)
    assert np.corrcoef(model.predict(X), y)[0, 1] > 0.99


# --------------------------------------------------------------------------- #
# EDA helpers
# --------------------------------------------------------------------------- #
def test_quantiles_from_histogram_match_the_underlying_sample():
    rng = np.random.default_rng(1)
    sample = rng.gamma(shape=2.0, scale=6.0, size=200_000)
    width, lo, hi = eda.HISTOGRAM_SPECS["trip_duration_min"]
    bins = np.floor((np.clip(sample, lo, hi) - lo) / width).astype(int)
    idx, counts = np.unique(bins, return_counts=True)
    hist = pl.DataFrame({"bin_centre": lo + (idx + 0.5) * width, "count": counts})
    got = eda.quantiles_from_histogram(hist, [0.25, 0.5, 0.9])
    for q, value in got.items():
        assert value == pytest.approx(np.quantile(sample, q), abs=width)


def test_gini_endpoints():
    assert eda.gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)
    concentrated = np.array([0.0] * 999 + [1000.0])
    assert eda.gini(concentrated) > 0.99


# --------------------------------------------------------------------------- #
# Dataset construction
# --------------------------------------------------------------------------- #
def test_subsample_is_deterministic_and_bounded():
    X = np.arange(1000).reshape(500, 2).astype(float)
    y = np.arange(500).astype(float)
    a = models.subsample(X, y, 100, 42)
    b = models.subsample(X, y, 100, 42)
    assert a[0].shape == (100, 2)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    # Asking for more rows than exist returns the input untouched.
    assert models.subsample(X, y, 10_000, 42)[0].shape == (500, 2)


@pytest.mark.skipif(
    not (config.CACHE_DIR / "test.parquet").exists(),
    reason="modelling cache not built yet",
)
def test_cached_splits_respect_their_year_boundaries():
    for name, years in [("train", config.TRAIN_YEARS), ("valid", config.VALID_YEARS),
                        ("test", config.TEST_YEARS)]:
        got = set(datasets.load_split(name, columns=["src_year"])["src_year"].unique().to_list())
        assert got == set(years), f"{name} contains {got}"


@pytest.mark.skipif(
    not (config.CACHE_DIR / "test.parquet").exists(),
    reason="modelling cache not built yet",
)
def test_cached_feature_matrix_has_no_missing_values():
    df = datasets.load_split("test")
    present = [c for c in config.FEATURES_SCENARIO_B if c in df.columns]
    assert len(present) == len(config.FEATURES_SCENARIO_B)
    nulls = {c: df[c].null_count() for c in present if df[c].null_count() > 0}
    assert not nulls, nulls
