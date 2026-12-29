"""
Model zoo and the training / scoring harness.

Two design choices are worth flagging because they drive the whole comparison:

1. **Non-ML baselines come first.** Before any gradient boosting, the project
   scores a global median, a historical zone-pair median, and a "distance over
   historical speed" physics prior. An ETA model that cannot beat the median
   duration of the same zone pair has learnt nothing useful, and most published
   accuracy figures for this dataset are quoted without such a reference point.

2. **Every learner sees exactly the same matrix.** Scaling is applied inside a
   Pipeline so it is fitted on training folds only; no learner gets a feature
   the others do not have. Differences in the results table are therefore
   attributable to the algorithm, not to the preprocessing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config


# --------------------------------------------------------------------------- #
# 1. Reference baselines (not learned from the feature matrix)
# --------------------------------------------------------------------------- #
class ColumnPassthroughRegressor(BaseEstimator, RegressorMixin):
    """
    Predicts a single pre-computed column verbatim.

    With ``column="pair_hist_duration_med"`` this is the "look up how long this
    zone pair usually takes" heuristic a dispatcher could implement in SQL;
    with ``column="expected_duration_hist"`` it is the physics prior
    (historical distance / historical speed). Both are the bar any learner
    must clear to justify its complexity.
    """

    def __init__(self, column: str, feature_names: Sequence[str] | None = None):
        self.column = column
        self.feature_names = feature_names

    def fit(self, X, y=None):  # noqa: D102 - nothing to learn
        names = list(self.feature_names or [])
        if self.column not in names:
            raise ValueError(f"{self.column!r} is not in the feature matrix")
        self.index_ = names.index(self.column)
        return self

    def predict(self, X):  # noqa: D102
        return np.asarray(X)[:, self.index_]


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """
    Wraps a regressor so it is fitted on ``log1p(y)`` and predicts back in minutes.

    Trip duration is strongly right-skewed; squared-error learners fitted on the
    raw target spend their capacity on the long tail. Fitting in log space
    optimises relative error instead - but it also biases the back-transformed
    mean downwards, so the report compares both settings rather than assuming
    the transform helps.
    """

    def __init__(self, base_estimator):
        self.base_estimator = base_estimator

    def fit(self, X, y, **kwargs):  # noqa: D102
        from sklearn.base import clone

        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(X, np.log1p(y), **kwargs)
        return self

    def predict(self, X):  # noqa: D102
        return np.expm1(self.estimator_.predict(X))


# --------------------------------------------------------------------------- #
# 2. Specifications
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    """Everything needed to build, fit and describe one candidate model."""

    name: str
    factory: Callable[..., Any]
    family: str = "ml"
    # Several learners (SVM-like, forests, exact trees) do not scale to 21M
    # rows in reasonable time; they are fitted on a documented random subsample.
    max_train_rows: int | None = None
    needs_scaling: bool = False
    log_target: bool = False
    notes: str = ""

    def build(self, feature_names: Sequence[str]):
        model = self.factory(feature_names=feature_names) if self._wants_names() else self.factory()
        if self.needs_scaling:
            model = Pipeline([("scaler", StandardScaler()), ("model", model)])
        if self.log_target:
            model = LogTargetRegressor(model)
        return model

    def _wants_names(self) -> bool:
        import inspect

        try:
            return "feature_names" in inspect.signature(self.factory).parameters
        except (TypeError, ValueError):
            return False


def lightgbm_regressor(**overrides):
    """
    LightGBM configured for this problem's shape.

    The L1 objective is the right choice statistically - the duration
    distribution has a long right tail that squared error would chase - but it
    is markedly slower than L2 in LightGBM, because leaf values are quantiles
    rather than means and cannot be read off the gradient sums. 600 trees at a
    learning rate of 0.1 reach the same validation error as 800 at 0.08, at
    three-quarters of the cost; the learning curve in stage 6 shows the error
    is flat well before either budget.
    """
    import lightgbm as lgb

    params = dict(
        objective="l1",            # MAE: robust to the residual long tail
        n_estimators=600,
        learning_rate=0.1,
        num_leaves=255,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        max_bin=255,
        n_jobs=config.N_JOBS,
        random_state=config.RANDOM_STATE,
        verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMRegressor(**params)


def xgboost_regressor(**overrides):
    """XGBoost on the GPU (``hist`` + ``device='cuda'``)."""
    import xgboost as xgb

    params = dict(
        objective="reg:absoluteerror",
        n_estimators=1200,
        learning_rate=0.06,
        max_depth=10,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        random_state=config.RANDOM_STATE,
        verbosity=0,
    )
    params.update(overrides)
    return xgb.XGBRegressor(**params)


def regression_zoo(include_slow: bool = True) -> list[ModelSpec]:
    """The ordered list of regression candidates used in the comparison."""
    specs = [
        ModelSpec(
            name="Baseline: global median",
            factory=lambda: DummyRegressor(strategy="median"),
            family="baseline",
            notes="Predicts the training median duration for every trip.",
        ),
        ModelSpec(
            name="Baseline: zone-pair median",
            factory=lambda feature_names: ColumnPassthroughRegressor(
                "pair_hist_duration_med", feature_names
            ),
            family="baseline",
            notes="Historical median duration of the same origin-destination pair.",
        ),
        ModelSpec(
            name="Baseline: physics prior",
            factory=lambda feature_names: ColumnPassthroughRegressor(
                "expected_duration_hist", feature_names
            ),
            family="baseline",
            notes="Historical pair distance divided by historical zone-hour speed.",
        ),
        ModelSpec(
            name="Ridge regression",
            factory=lambda: Ridge(alpha=1.0, random_state=config.RANDOM_STATE),
            family="linear",
            needs_scaling=True,
            max_train_rows=5_000_000,
            notes="Linear reference; cyclical encodings let it see time-of-day.",
        ),
        ModelSpec(
            name="Decision tree (depth 12)",
            factory=lambda: DecisionTreeRegressor(
                max_depth=12, min_samples_leaf=200, random_state=config.RANDOM_STATE
            ),
            family="tree",
            max_train_rows=3_000_000,
            notes="Single interpretable tree; shows the gain from ensembling.",
        ),
        ModelSpec(
            name="Random forest (120 trees)",
            factory=lambda: RandomForestRegressor(
                n_estimators=120,
                max_depth=18,
                min_samples_leaf=100,
                max_features="sqrt",
                n_jobs=config.N_JOBS,
                random_state=config.RANDOM_STATE,
            ),
            family="bagging",
            max_train_rows=1_500_000,
            notes=(
                "Bagged trees on a 1.5M-row subsample. Unlike boosting, a forest "
                "stores every fully grown tree, so depth and sample count are "
                "bounded by memory rather than by accuracy."
            ),
        ),
        ModelSpec(
            name="HistGradientBoosting (sklearn)",
            factory=lambda: HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=500,
                learning_rate=0.08,
                max_leaf_nodes=127,
                min_samples_leaf=200,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=config.RANDOM_STATE,
            ),
            family="boosting",
            max_train_rows=8_000_000,
            notes="Histogram boosting from the standard library.",
        ),
        ModelSpec(
            name="LightGBM",
            factory=lightgbm_regressor,
            family="boosting",
            max_train_rows=10_000_000,
            notes=(
                "CPU boosting with an MAE objective, on 10M rows. The cap is a "
                "compute decision rather than a modelling one: the learning "
                "curve in stage 6 shows the error is flat from roughly 3M rows."
            ),
        ),
        ModelSpec(
            name="XGBoost (GPU)",
            factory=xgboost_regressor,
            family="boosting",
            notes=(
                "GPU histogram boosting on the complete 21M-row training set - "
                "the only learner here for which that is affordable."
            ),
        ),
        ModelSpec(
            name="LightGBM (log target)",
            factory=lightgbm_regressor,
            family="boosting",
            max_train_rows=10_000_000,
            log_target=True,
            notes="Identical to LightGBM but fitted on log1p(duration).",
        ),
    ]
    if not include_slow:
        specs = [s for s in specs if s.family in {"baseline", "linear", "boosting"}]
    return specs


# --------------------------------------------------------------------------- #
# 3. Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """
    Error measures for an ETA model, including two operational ones.

    ``within_5min`` and ``within_20pct`` answer the question a dispatcher
    actually asks - "how often is the promise kept?" - which neither RMSE nor
    R-squared expresses.

    Two deliberate guards:

    * predictions are clipped at zero, so a learner is neither rewarded nor
      punished for extrapolating to a negative duration;
    * the percentage-based measures divide by ``max(y_true, 1)`` rather than by
      ``y_true``. Cleaning already removes trips under one minute, so the floor
      is effectively never binding - it is there so the metric cannot be made
      to explode by a single pathological row.
    """
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    y_true = np.asarray(y_true, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MedAE": float(np.median(abs_err)),
        "MAPE_%": float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100),
        "R2": float(r2_score(y_true, y_pred)),
        "bias_min": float(np.mean(err)),
        "within_5min_%": float(np.mean(abs_err <= 5.0) * 100),
        "within_20pct_%": float(np.mean(abs_err / np.maximum(y_true, 1.0) <= 0.20) * 100),
        "p90_abs_err": float(np.percentile(abs_err, 90)),
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None
) -> dict[str, float]:
    """Threshold metrics plus the two ranking metrics that survive imbalance."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        out["pr_auc"] = float(average_precision_score(y_true, y_proba))
    return out


# --------------------------------------------------------------------------- #
# 4. Training harness
# --------------------------------------------------------------------------- #
@dataclass
class FitResult:
    """One fitted model plus its scores on every split."""

    spec: ModelSpec
    model: Any
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    n_train_rows: int = 0

    def row(self) -> dict[str, Any]:
        """Flatten into one record for the results table."""
        rec = {
            "model": self.spec.name,
            "family": self.spec.family,
            "train_rows": self.n_train_rows,
            "fit_s": round(self.fit_seconds, 1),
            "predict_s": round(self.predict_seconds, 2),
        }
        for split, mets in self.metrics.items():
            for k, v in mets.items():
                rec[f"{split}_{k}"] = v
        return rec


#: Rows per prediction block. 2M x ~46 float32 is roughly 370 MB, which fits
#: alongside a trained booster on a shared GPU with room to spare.
PREDICT_BATCH_ROWS = 2_000_000


def predict_in_batches(model, X: np.ndarray, batch_size: int = PREDICT_BATCH_ROWS) -> np.ndarray:
    """
    Predict in row blocks instead of in one call.

    A GPU-backed booster copies the entire input matrix to device memory before
    scoring it. Training succeeds because the quantised training matrix is
    compact, but scoring 21M x 46 rows in one call asks for several gigabytes at
    once and fails on a shared GPU - an out-of-memory error that has nothing to
    do with the model and everything to do with how the call was made.
    Predicting in blocks bounds the peak allocation at a fixed size, so the
    same code runs whether the device has 3 GB free or 16.
    """
    n = X.shape[0]
    if n <= batch_size:
        return np.asarray(model.predict(X), dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        out[start:stop] = model.predict(X[start:stop])
    return out


def predict_proba_in_batches(model, X: np.ndarray, batch_size: int = PREDICT_BATCH_ROWS) -> np.ndarray:
    """Positive-class probabilities, in blocks (see :func:`predict_in_batches`)."""
    n = X.shape[0]
    if n <= batch_size:
        return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        out[start:stop] = model.predict_proba(X[start:stop])[:, 1]
    return out


def subsample(X: np.ndarray, y: np.ndarray, n: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic row subsample used by the memory-bound learners."""
    if n is None or X.shape[0] <= n:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=n, replace=False)
    idx.sort()
    return X[idx], y[idx]


def fit_and_score(
    spec: ModelSpec,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
    *,
    task: str = "regression",
    verbose: bool = True,
) -> FitResult:
    """Fit one specification on ``splits['train']`` and score it on all splits."""
    X_train, y_train = splits["train"]
    X_fit, y_fit = subsample(X_train, y_train, spec.max_train_rows, config.RANDOM_STATE)

    model = spec.build(feature_names)
    t0 = time.time()
    model.fit(X_fit, y_fit)
    fit_s = time.time() - t0

    result = FitResult(spec=spec, model=model, fit_seconds=fit_s, n_train_rows=int(X_fit.shape[0]))
    t0 = time.time()
    for split_name, (X, y) in splits.items():
        if task == "regression":
            result.metrics[split_name] = regression_metrics(y, predict_in_batches(model, X))
        else:
            proba = (
                predict_proba_in_batches(model, X)
                if hasattr(model, "predict_proba")
                else None
            )
            result.metrics[split_name] = classification_metrics(
                y, predict_in_batches(model, X).astype(int), proba
            )
    result.predict_seconds = time.time() - t0

    if verbose:
        key = "MAE" if task == "regression" else "f1"
        scores = " | ".join(
            f"{s}: {m[key]:.4f}" for s, m in result.metrics.items()
        )
        print(f"  {spec.name:<34} rows={result.n_train_rows:>9,} fit={fit_s:6.1f}s  {scores}", flush=True)
    return result


# --------------------------------------------------------------------------- #
# 5. Classification zoo
# --------------------------------------------------------------------------- #
def lightgbm_classifier(**overrides):
    import lightgbm as lgb

    params = dict(
        objective="binary",
        n_estimators=800,
        learning_rate=0.06,
        num_leaves=127,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=config.N_JOBS,
        random_state=config.RANDOM_STATE,
        verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def xgboost_classifier(**overrides):
    import xgboost as xgb

    params = dict(
        objective="binary:logistic",
        n_estimators=800,
        learning_rate=0.06,
        max_depth=9,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        verbosity=0,
    )
    params.update(overrides)
    return xgb.XGBClassifier(**params)


def classification_zoo() -> list[ModelSpec]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    return [
        ModelSpec(
            name="Logistic regression",
            factory=lambda: LogisticRegression(
                max_iter=1000, n_jobs=config.N_JOBS, random_state=config.RANDOM_STATE
            ),
            family="linear",
            needs_scaling=True,
            max_train_rows=3_000_000,
            notes="Interpretable linear reference.",
        ),
        ModelSpec(
            name="Decision tree (depth 10)",
            factory=lambda: DecisionTreeClassifier(
                max_depth=10, min_samples_leaf=500, random_state=config.RANDOM_STATE
            ),
            family="tree",
            max_train_rows=3_000_000,
        ),
        ModelSpec(
            name="Random forest (200 trees)",
            factory=lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_leaf=50,
                max_features="sqrt",
                n_jobs=config.N_JOBS,
                random_state=config.RANDOM_STATE,
            ),
            family="bagging",
            max_train_rows=2_000_000,
        ),
        ModelSpec(name="LightGBM", factory=lightgbm_classifier, family="boosting"),
        ModelSpec(name="XGBoost (GPU)", factory=xgboost_classifier, family="boosting"),
    ]
