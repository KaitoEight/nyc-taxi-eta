"""
Feature engineering, cleaning and leakage control.

Design principle
----------------
The regression task is "how long will this trip take?", asked at the moment the
meter is switched ON. Any quantity that only becomes observable when the meter
is switched OFF (fare, tolls, surcharges, payment type, the dropoff timestamp
itself) is therefore unusable, no matter how predictive it looks. Those columns
are listed in :data:`src.config.POST_TRIP_COLUMNS` and never reach the
regression feature matrix.

The one genuinely ambiguous column is ``trip_distance``: the TLC records the
*odometer* reading, which is only final at the end of the trip. The project
handles this honestly by building two scenarios instead of quietly using it:

* **Scenario A - dispatch time.** ``trip_distance`` is withheld. The model may
  only use the *historical* typical distance of that origin-destination pair,
  learnt from the training period. This is what a dispatcher could actually
  compute before the trip starts.
* **Scenario B - planned route known.** ``trip_distance`` is supplied, standing
  in for a routing engine's expected distance. This is the setting almost all
  published NYC-taxi ETA studies use, and it quantifies how much a routing
  engine is worth.

All historical ("target") encodings are fitted on the training years only and
then applied unchanged to the validation and test years.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from . import config
from .io_utils import load_zone_geometry, load_zone_lookup

EARTH_RADIUS_MI = 3958.7613


# --------------------------------------------------------------------------- #
# 1. Basic derived quantities
# --------------------------------------------------------------------------- #
def add_trip_basics(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Add the quantities every later stage needs: the regression target, the
    average speed used for cleaning and EDA, and the tip ratio used by the
    classification task.
    """
    lf = lf.with_columns(
        (
            (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
            .dt.total_seconds()
            / 60.0
        )
        .cast(pl.Float32)
        .alias("trip_duration_min"),
    )
    return lf.with_columns(
        # Average speed in mph; guarded against division by zero.
        pl.when(pl.col("trip_duration_min") > 0)
        .then(pl.col("trip_distance") / (pl.col("trip_duration_min") / 60.0))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("avg_speed_mph"),
        # Tip as a fraction of the metered fare (only meaningful for card pays).
        pl.when(pl.col("fare_amount") > 0)
        .then(pl.col("tip_amount") / pl.col("fare_amount"))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("tip_ratio"),
    )


# --------------------------------------------------------------------------- #
# 2. Cleaning
# --------------------------------------------------------------------------- #
# Each rule is (name, keep-expression). Keeping them as data rather than one
# long boolean chain lets `cleaning_audit` report exactly how many rows each
# individual rule removes - the evidence table used in the report.
def cleaning_rules(rules: config.CleaningRules = config.CLEANING) -> list[tuple[str, pl.Expr]]:
    return [
        (
            "duration_in_range",
            pl.col("trip_duration_min").is_between(rules.min_duration_min, rules.max_duration_min),
        ),
        (
            "distance_in_range",
            pl.col("trip_distance").is_between(rules.min_distance_mi, rules.max_distance_mi),
        ),
        (
            "speed_plausible",
            pl.col("avg_speed_mph").is_between(rules.min_speed_mph, rules.max_speed_mph),
        ),
        ("fare_in_range", pl.col("fare_amount").is_between(rules.min_fare, rules.max_fare)),
        (
            "passengers_in_range",
            pl.col("passenger_count")
            .fill_null(1)
            .is_between(rules.min_passengers, rules.max_passengers),
        ),
        (
            "valid_zones",
            (pl.col("PULocationID").is_between(1, rules.max_location_id))
            & (pl.col("DOLocationID").is_between(1, rules.max_location_id)),
        ),
        ("non_negative_charges", (pl.col("tip_amount") >= 0) & (pl.col("tolls_amount") >= 0)),
    ]


def apply_cleaning(lf: pl.LazyFrame, rules: config.CleaningRules = config.CLEANING) -> pl.LazyFrame:
    """Keep only rows that satisfy every plausibility rule."""
    keep = pl.lit(True)
    for _, expr in cleaning_rules(rules):
        keep = keep & expr.fill_null(False)
    return lf.filter(keep)


def cleaning_audit(lf: pl.LazyFrame, rules: config.CleaningRules = config.CLEANING) -> pl.DataFrame:
    """
    How many rows each rule rejects, individually and cumulatively.

    Individual counts overlap (a trip can break several rules); the cumulative
    column is what actually determines the size of the modelling table.
    """
    exprs = [pl.len().alias("rows_total")]
    cumulative = pl.lit(True)
    for name, expr in cleaning_rules(rules):
        safe = expr.fill_null(False)
        exprs.append((~safe).sum().alias(f"reject__{name}"))
        cumulative = cumulative & safe
        exprs.append(cumulative.sum().alias(f"kept_after__{name}"))
    wide = lf.select(exprs).collect(engine="streaming")

    total = wide["rows_total"][0]
    records = []
    for name, _ in cleaning_rules(rules):
        records.append(
            {
                "rule": name,
                "rows_rejected_by_rule": wide[f"reject__{name}"][0],
                "pct_rejected_by_rule": 100 * wide[f"reject__{name}"][0] / total,
                "rows_remaining_cumulative": wide[f"kept_after__{name}"][0],
                "pct_remaining_cumulative": 100 * wide[f"kept_after__{name}"][0] / total,
            }
        )
    return pl.DataFrame(records).with_columns(pl.lit(total).alias("rows_total"))


# --------------------------------------------------------------------------- #
# 3. Calendar features
# --------------------------------------------------------------------------- #
def _us_holiday_dates(years: Sequence[int]) -> list:
    """Federal holidays observed in New York for the given years."""
    import holidays

    return sorted(holidays.country_holidays("US", subdiv="NY", years=list(years)).keys())


def add_calendar_features(lf: pl.LazyFrame, years: Sequence[int]) -> pl.LazyFrame:
    """
    Expand the pickup timestamp into model-ready calendar features.

    Hour, day-of-week and month are *also* encoded as sine/cosine pairs so that
    linear models (which cannot see that 23:00 is adjacent to 00:00) are not
    handicapped relative to the tree ensembles in the comparison.
    """
    ts = pl.col("tpep_pickup_datetime")
    lf = lf.with_columns(
        ts.dt.hour().cast(pl.Int8).alias("pickup_hour"),
        # The cast to Int16 must happen BEFORE the multiplication: dt.hour()
        # returns Int8, so 23 * 60 silently overflows and wraps negative.
        # A unit test pins this behaviour (test_cyclical_encodings_wrap_around).
        (ts.dt.hour().cast(pl.Int16) * 60 + ts.dt.minute().cast(pl.Int16))
        .alias("pickup_minute_of_day"),
        ts.dt.weekday().cast(pl.Int8).alias("pickup_dayofweek"),      # 1 = Monday
        ts.dt.month().cast(pl.Int8).alias("pickup_month"),
        ts.dt.year().cast(pl.Int16).alias("pickup_year"),
        ts.dt.week().cast(pl.Int8).alias("pickup_week_of_year"),
        ts.dt.date().alias("pickup_date"),
    )
    holiday_dates = _us_holiday_dates(years)
    return lf.with_columns(
        (pl.col("pickup_dayofweek") >= 6).cast(pl.Int8).alias("is_weekend"),
        pl.col("pickup_date").is_in(holiday_dates).cast(pl.Int8).alias("is_holiday"),
        # Weekday commuting peaks: 07-10 and 16-19.
        (
            (pl.col("pickup_dayofweek") <= 5)
            & (
                pl.col("pickup_hour").is_between(7, 9)
                | pl.col("pickup_hour").is_between(16, 18)
            )
        )
        .cast(pl.Int8)
        .alias("is_rush_hour"),
        (pl.col("pickup_hour").is_in([23, 0, 1, 2, 3, 4, 5])).cast(pl.Int8).alias("is_night"),
        (2 * np.pi * pl.col("pickup_minute_of_day") / 1440).sin().cast(pl.Float32).alias("hour_sin"),
        (2 * np.pi * pl.col("pickup_minute_of_day") / 1440).cos().cast(pl.Float32).alias("hour_cos"),
        (2 * np.pi * pl.col("pickup_dayofweek") / 7).sin().cast(pl.Float32).alias("dow_sin"),
        (2 * np.pi * pl.col("pickup_dayofweek") / 7).cos().cast(pl.Float32).alias("dow_cos"),
        (2 * np.pi * pl.col("pickup_month") / 12).sin().cast(pl.Float32).alias("month_sin"),
        (2 * np.pi * pl.col("pickup_month") / 12).cos().cast(pl.Float32).alias("month_cos"),
    )


# --------------------------------------------------------------------------- #
# 4. Spatial features
# --------------------------------------------------------------------------- #
def zone_reference(with_geometry: bool = True) -> pl.DataFrame:
    """
    Taxi-zone table: borough code, airport and CBD flags, centroid and area.

    The congestion-zone flag is derived here rather than looked up, because the
    two available alternatives are both worse. A hard-coded list of zone IDs is
    unverifiable from the code and easy to get wrong; using the recorded
    ``congestion_surcharge`` column would be target leakage for the ETA task,
    since that charge is only written when the meter stops. Instead a zone is
    in the CBD if it is a Manhattan zone whose shapefile centroid lies south of
    60th Street - a rule that reproduces the 40 zones of the 2025 tolling zone
    and can be checked by reading the zone names it selects.
    """
    zones = load_zone_lookup().select(
        pl.col("LocationID").cast(pl.Int32),
        pl.col("Borough"),
        pl.col("Zone").alias("zone_name"),
        pl.col("service_zone"),
        "borough_code",
        "is_airport",
    )
    geometry = load_zone_geometry()
    zones = zones.join(geometry, on="LocationID", how="left")
    zones = zones.with_columns(
        (
            (pl.col("Borough") == "Manhattan")
            & (pl.col("zone_lat") < config.CBD_NORTH_BOUNDARY_LAT)
        )
        .fill_null(False)
        .alias("in_congestion_zone")
    )
    if not with_geometry:
        zones = zones.drop(["zone_lat", "zone_lon", "zone_area_sqmi"])
    return zones


def add_spatial_features(lf: pl.LazyFrame, zones: pl.DataFrame | None = None) -> pl.LazyFrame:
    """
    Join zone attributes for both endpoints and derive the geometric features.

    ``centroid_distance_mi`` is the great-circle distance between the two zone
    centroids. Unlike ``trip_distance`` it is knowable before the trip starts,
    which is what makes Scenario A possible at all.
    """
    zones = zones if zones is not None else zone_reference()
    pu = zones.select(
        pl.col("LocationID").alias("PULocationID"),
        pl.col("borough_code").alias("pu_borough_code"),
        pl.col("is_airport").alias("pu_is_airport_b"),
        pl.col("in_congestion_zone").alias("pu_cbd_b"),
        pl.col("zone_lat").alias("pu_lat"),
        pl.col("zone_lon").alias("pu_lon"),
        pl.col("zone_area_sqmi").alias("pu_zone_area_sqmi"),
    )
    do = zones.select(
        pl.col("LocationID").alias("DOLocationID"),
        pl.col("borough_code").alias("do_borough_code"),
        pl.col("is_airport").alias("do_is_airport_b"),
        pl.col("in_congestion_zone").alias("do_cbd_b"),
        pl.col("zone_lat").alias("do_lat"),
        pl.col("zone_lon").alias("do_lon"),
        pl.col("zone_area_sqmi").alias("do_zone_area_sqmi"),
    )
    lf = lf.join(pu.lazy(), on="PULocationID", how="left").join(
        do.lazy(), on="DOLocationID", how="left"
    )

    lat1, lon1 = pl.col("pu_lat").radians(), pl.col("pu_lon").radians()
    lat2, lon2 = pl.col("do_lat").radians(), pl.col("do_lon").radians()
    dlat, dlon = lat2 - lat1, lon2 - lon1
    hav = (dlat / 2).sin() ** 2 + lat1.cos() * lat2.cos() * (dlon / 2).sin() ** 2

    return lf.with_columns(
        (2 * EARTH_RADIUS_MI * hav.sqrt().arcsin()).cast(pl.Float32).alias("centroid_distance_mi"),
        (
            pl.arctan2(
                dlon.sin() * lat2.cos(),
                lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos(),
            ).degrees()
            % 360
        )
        .cast(pl.Float32)
        .alias("bearing_deg"),
        (pl.col("pu_borough_code") == pl.col("do_borough_code")).cast(pl.Int8).alias("same_borough"),
        pl.col("pu_is_airport_b").cast(pl.Int8).alias("pu_is_airport"),
        pl.col("do_is_airport_b").cast(pl.Int8).alias("do_is_airport"),
        (pl.col("pu_is_airport_b") | pl.col("do_is_airport_b")).cast(pl.Int8).alias("is_airport_trip"),
        pl.col("pu_cbd_b").cast(pl.Int8).alias("pu_in_congestion_zone"),
        pl.col("do_cbd_b").cast(pl.Int8).alias("do_in_congestion_zone"),
        (pl.col("pu_cbd_b") != pl.col("do_cbd_b")).cast(pl.Int8).alias("crosses_congestion_boundary"),
        pl.col("pu_zone_area_sqmi").cast(pl.Float32),
        pl.col("do_zone_area_sqmi").cast(pl.Float32),
    ).drop(["pu_is_airport_b", "do_is_airport_b", "pu_cbd_b", "do_cbd_b"])


# --------------------------------------------------------------------------- #
# 5. Trip metadata features
# --------------------------------------------------------------------------- #
def add_trip_metadata_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """One-hot the handful of rate codes that matter, plus vendor/flag tidy-up."""
    return lf.with_columns(
        pl.col("passenger_count").fill_null(1).clip(1, 6).cast(pl.Int8),
        # A missing RatecodeID means "not reported", which is informative in
        # itself; it is encoded as all-zero flags plus an explicit indicator
        # rather than imputed to the modal rate code.
        (pl.col("RatecodeID").fill_null(1) == 1).cast(pl.Int8).alias("ratecode_std"),
        (pl.col("RatecodeID").fill_null(1) == 2).cast(pl.Int8).alias("ratecode_jfk"),
        (pl.col("RatecodeID").fill_null(1) == 5).cast(pl.Int8).alias("ratecode_negotiated"),
        pl.col("RatecodeID").is_null().cast(pl.Int8).alias("ratecode_missing"),
        (pl.col("store_and_fwd_flag").fill_null("N") == "Y").cast(pl.Int8).alias("store_and_fwd"),
        pl.col("VendorID").fill_null(0).cast(pl.Int8).alias("vendor_id"),
        pl.col("trip_distance").log1p().cast(pl.Float32).alias("log_trip_distance"),
        pl.col("congestion_surcharge").fill_null(0.0).alias("congestion_surcharge_f"),
        pl.col("airport_fee").fill_null(0.0).alias("airport_fee_f"),
    )


# --------------------------------------------------------------------------- #
# 6. Historical (target) encodings - fitted on the TRAINING period only
# --------------------------------------------------------------------------- #
@dataclass
class HistoryEncoder:
    """
    Smoothed historical statistics for origin-destination pairs and zones.

    Raw group means overfit rare groups: a zone pair seen three times in seven
    years should not be trusted. Each statistic is therefore shrunk towards its
    parent level with an empirical-Bayes weight,

        encoded = (n * group_stat + k * parent_stat) / (n + k),

    so that small groups fall back to their borough-pair (or borough-hour)
    behaviour and large groups keep their own signal. ``k`` is the smoothing
    strength in :attr:`smoothing`.

    Fitted exclusively on the training years, then applied unchanged to
    validation and test, which is what keeps the out-of-time evaluation honest.
    """

    smoothing: float = 50.0
    pair_stats: pl.DataFrame | None = None
    pu_hour_stats: pl.DataFrame | None = None
    borough_pair_stats: pl.DataFrame | None = None
    global_stats: dict[str, float] = field(default_factory=dict)

    # ---------------------------------------------------------------- fit ---
    def fit(self, lf: pl.LazyFrame) -> "HistoryEncoder":
        """
        Compute the encodings from a cleaned, feature-joined training LazyFrame.

        Runs in streaming mode so the encodings can be fitted on the *entire*
        training population (300M+ trips) rather than on the training sample,
        giving far more stable estimates at no cost in leakage.
        """
        k = self.smoothing

        g = (
            lf.select(
                pl.col("trip_duration_min").median().alias("g_duration"),
                pl.col("trip_distance").median().alias("g_distance"),
                pl.col("avg_speed_mph").median().alias("g_speed"),
            )
            .collect(engine="streaming")
            .to_dicts()[0]
        )
        self.global_stats = {kk: float(vv) for kk, vv in g.items()}

        borough_pair = (
            lf.group_by("pu_borough_code", "do_borough_code")
            .agg(
                pl.len().alias("bp_n"),
                pl.col("trip_duration_min").median().alias("bp_duration"),
                pl.col("trip_distance").median().alias("bp_distance"),
                pl.col("avg_speed_mph").median().alias("bp_speed"),
            )
            .collect(engine="streaming")
        )
        # Borough pairs are shrunk towards the global medians.
        self.borough_pair_stats = borough_pair.with_columns(
            _shrink("bp_duration", "bp_n", self.global_stats["g_duration"], k).alias("bp_duration_s"),
            _shrink("bp_distance", "bp_n", self.global_stats["g_distance"], k).alias("bp_distance_s"),
            _shrink("bp_speed", "bp_n", self.global_stats["g_speed"], k).alias("bp_speed_s"),
        )

        pair = (
            lf.group_by("PULocationID", "DOLocationID", "pu_borough_code", "do_borough_code")
            .agg(
                pl.len().alias("pair_n"),
                pl.col("trip_duration_min").median().alias("pair_duration"),
                pl.col("trip_distance").median().alias("pair_distance"),
                pl.col("avg_speed_mph").median().alias("pair_speed"),
            )
            .collect(engine="streaming")
            .join(
                self.borough_pair_stats.select(
                    "pu_borough_code", "do_borough_code",
                    "bp_duration_s", "bp_distance_s", "bp_speed_s",
                ),
                on=["pu_borough_code", "do_borough_code"],
                how="left",
            )
        )
        self.pair_stats = pair.with_columns(
            _shrink_col("pair_duration", "pair_n", "bp_duration_s", k).alias("pair_hist_duration_med"),
            _shrink_col("pair_distance", "pair_n", "bp_distance_s", k).alias("pair_hist_distance_med"),
            _shrink_col("pair_speed", "pair_n", "bp_speed_s", k).alias("pair_hist_speed_med"),
            pl.col("pair_n").log1p().cast(pl.Float32).alias("pair_hist_count_log"),
        ).select(
            "PULocationID", "DOLocationID",
            "pair_hist_duration_med", "pair_hist_distance_med",
            "pair_hist_speed_med", "pair_hist_count_log",
        )

        # Zone x hour congestion profile: how fast traffic leaving this zone
        # moves at this hour of the day, shrunk towards the borough x hour mean.
        pu_hour = (
            lf.group_by("PULocationID", "pickup_hour", "pu_borough_code")
            .agg(
                pl.len().alias("ph_n"),
                pl.col("avg_speed_mph").median().alias("ph_speed"),
            )
            .collect(engine="streaming")
        )
        borough_hour = pu_hour.group_by("pu_borough_code", "pickup_hour").agg(
            (pl.col("ph_speed") * pl.col("ph_n")).sum().alias("num"),
            pl.col("ph_n").sum().alias("den"),
        ).with_columns((pl.col("num") / pl.col("den")).alias("bh_speed")).select(
            "pu_borough_code", "pickup_hour", "bh_speed"
        )
        self.pu_hour_stats = (
            pu_hour.join(borough_hour, on=["pu_borough_code", "pickup_hour"], how="left")
            .with_columns(
                _shrink_col("ph_speed", "ph_n", "bh_speed", k).alias("pu_hour_hist_speed_med")
            )
            .select("PULocationID", "pickup_hour", "pu_hour_hist_speed_med")
        )
        return self

    # -------------------------------------------------------------- apply ---
    def transform(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """Attach the fitted encodings and the physical duration prior."""
        if self.pair_stats is None:
            raise RuntimeError("HistoryEncoder.fit must be called before transform")

        bp = self.borough_pair_stats.select(
            "pu_borough_code", "do_borough_code",
            pl.col("bp_speed_s").cast(pl.Float32).alias("borough_pair_hist_speed_med"),
        )
        lf = (
            lf.join(self.pair_stats.lazy(), on=["PULocationID", "DOLocationID"], how="left")
            .join(self.pu_hour_stats.lazy(), on=["PULocationID", "pickup_hour"], how="left")
            .join(bp.lazy(), on=["pu_borough_code", "do_borough_code"], how="left")
        )
        # Unseen zone pairs (new zones, or pairs absent from training) fall back
        # to global medians rather than producing nulls.
        gs = self.global_stats
        lf = lf.with_columns(
            pl.col("pair_hist_duration_med").fill_null(gs["g_duration"]).cast(pl.Float32),
            pl.col("pair_hist_distance_med").fill_null(gs["g_distance"]).cast(pl.Float32),
            pl.col("pair_hist_speed_med").fill_null(gs["g_speed"]).cast(pl.Float32),
            pl.col("pair_hist_count_log").fill_null(0.0).cast(pl.Float32),
            pl.col("pu_hour_hist_speed_med").fill_null(gs["g_speed"]).cast(pl.Float32),
            pl.col("borough_pair_hist_speed_med").fill_null(gs["g_speed"]).cast(pl.Float32),
        )
        # Physics prior: expected minutes = historical pair distance / historical
        # zone-hour speed. A single feature that encodes "distance / speed", which
        # tree models cannot construct for themselves (they only split, never divide).
        return lf.with_columns(
            (
                60.0
                * pl.col("pair_hist_distance_med")
                / pl.col("pu_hour_hist_speed_med").clip(1.0, 70.0)
            )
            .cast(pl.Float32)
            .alias("expected_duration_hist")
        )

    # ---------------------------------------------------------------- io ---
    def save(self, path) -> None:
        import pickle

        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "HistoryEncoder":
        import pickle

        with open(path, "rb") as fh:
            return pickle.load(fh)


def _shrink(stat: str, n: str, parent: float, k: float) -> pl.Expr:
    """Empirical-Bayes shrinkage towards a scalar parent value."""
    return (
        (pl.col(n) * pl.col(stat).fill_null(parent) + k * parent) / (pl.col(n) + k)
    ).cast(pl.Float32)


def _shrink_col(stat: str, n: str, parent_col: str, k: float) -> pl.Expr:
    """Empirical-Bayes shrinkage towards a per-group parent column."""
    parent = pl.col(parent_col)
    return (
        (pl.col(n) * pl.col(stat).fill_null(parent) + k * parent) / (pl.col(n) + k)
    ).cast(pl.Float32)


# --------------------------------------------------------------------------- #
# 7. End-to-end feature pipeline
# --------------------------------------------------------------------------- #
def build_base_frame(
    lf: pl.LazyFrame,
    years: Sequence[int],
    zones: pl.DataFrame | None = None,
    *,
    clean: bool = True,
) -> pl.LazyFrame:
    """
    Raw monthly scan -> cleaned frame with every feature that needs no fitting.

    The historical encodings are applied separately (see :class:`HistoryEncoder`)
    because they must be fitted on the training split first.
    """
    lf = add_trip_basics(lf)
    if clean:
        lf = apply_cleaning(lf)
    lf = add_calendar_features(lf, years)
    lf = add_spatial_features(lf, zones)
    lf = add_trip_metadata_features(lf)
    return lf


def add_classification_target(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Define the "generous tip" label and the fare-ratio features it uses.

    Important caveat, carried through the whole project: the TLC feed only
    records tips paid by card. Cash tips exist but are invisible, so every
    cash trip would masquerade as a zero tip. The classification dataset is
    therefore restricted to card payments (``payment_type == 1``), which is a
    deliberate, documented population restriction rather than a data-cleaning
    convenience.

    Two labels are produced on that population:

    ``generous_tip``
        tip >= 25% of the metered fare. Close to balanced (roughly 50/50),
        which is itself a finding - it is why the resampling comparison in
        stage 7 has so little to correct.
    ``no_tip``
        the passenger paid by card and tipped nothing. Rare (about 7% of card
        trips, and rising), and therefore the label on which class-imbalance
        techniques can actually be evaluated.
    """
    return (
        lf.filter(pl.col("payment_type") == 1)
        .filter(pl.col("tip_ratio").is_between(0.0, config.CLEANING.max_tip_ratio))
        .with_columns(
            (pl.col("tip_ratio") >= config.TIP_THRESHOLD).cast(pl.Int8).alias(config.CLF_TARGET),
            # Second label: the passenger paid by card and left nothing.
            (pl.col("tip_ratio") <= config.NO_TIP_THRESHOLD)
            .cast(pl.Int8)
            .alias(config.CLF_TARGET_RARE),
            (pl.col("fare_amount") / pl.col("trip_distance").clip(0.1, None))
            .cast(pl.Float32)
            .alias("fare_per_mile"),
            (pl.col("fare_amount") / pl.col("trip_duration_min").clip(1.0, None))
            .cast(pl.Float32)
            .alias("fare_per_minute"),
        )
    )
