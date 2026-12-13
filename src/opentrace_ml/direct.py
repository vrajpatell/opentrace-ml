"""Direct multi-horizon forecasts with optional holidays and known-future covariates."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import date, datetime

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from ._temporal import (
    future_timestamps,
    positive_frequency,
    positive_integer,
    regular_traffic_frame,
)


def _supports_multioutput(estimator: object) -> bool:
    from sklearn.neural_network import MLPRegressor

    if isinstance(estimator, MLPRegressor):  # fits 2-D targets; its tags understate this
        return True
    try:  # scikit-learn >= 1.6
        from sklearn.utils import get_tags

        return bool(get_tags(estimator).target_tags.multi_output)
    except ImportError:  # pragma: no cover - older scikit-learn
        return bool(estimator._get_tags().get("multioutput", False))  # type: ignore[attr-defined]


def _covariate_table(covariates: pd.DataFrame, timestamp_column: str) -> pd.DataFrame:
    if not isinstance(covariates, pd.DataFrame):
        raise TypeError("covariates must be a pandas DataFrame")
    if timestamp_column not in covariates.columns:
        raise ValueError(f"covariates must contain a {timestamp_column!r} column")
    table = covariates.copy()
    try:
        index = pd.DatetimeIndex(pd.to_datetime(table.pop(timestamp_column)))
    except (TypeError, ValueError) as error:
        raise ValueError("Covariate timestamps must be valid datetimes") from error
    if index.hasnans or index.has_duplicates:
        raise ValueError("Covariate timestamps must be unique and non-missing")
    if table.shape[1] == 0:
        raise ValueError("covariates must contain at least one value column")
    try:
        values = table.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Covariate values must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError("Covariate values must be finite; encode categories numerically")
    return pd.DataFrame(values, index=index, columns=[str(c) for c in table.columns]).sort_index()


class DirectTrafficForecaster:
    """Forecast every lead at once from one origin instead of feeding back guesses.

    Recursive forecasters reuse their own predictions as inputs, so early errors
    compound across the horizon. This model learns ``horizon`` outputs directly:
    each training example maps the last ``lags`` observations, the calendar
    position of the first target, per-lead holiday flags, and per-lead known
    covariates to the next ``horizon`` observations.

    ``estimator`` is any unfitted scikit-learn regressor. The default is
    ``HistGradientBoostingRegressor``. Single-output estimators are wrapped in
    ``MultiOutputRegressor`` (one model per lead); multi-output estimators such
    as ``MLPRegressor`` learn all leads jointly; set ``joint_outputs`` to override
    the automatic choice. The estimator is cloned on every
    fit, so one forecaster can be reused as a rolling-backtest factory template.

    ``holidays`` are calendar dates known in advance. ``covariates`` is a table
    with a timestamp column and numeric columns that must cover every target
    timestamp used in training and forecasting. Supply only values that would be
    known at forecast time (for example, weather forecasts); using observed
    weather for future hours is an oracle and overstates accuracy.
    """

    def __init__(
        self,
        estimator: RegressorMixin | None = None,
        *,
        lags: int = 24,
        horizon: int = 24,
        frequency: str = "h",
        holidays: Iterable[date | datetime | str] | None = None,
        covariates: pd.DataFrame | None = None,
        covariate_timestamp_column: str = "date_time",
        random_state: int = 42,
        joint_outputs: bool | None = None,
    ) -> None:
        if joint_outputs is not None and not isinstance(joint_outputs, bool):
            raise TypeError("joint_outputs must be True, False, or None")
        self.joint_outputs = joint_outputs
        positive_integer(lags, "lags")
        positive_integer(horizon, "horizon")
        positive_integer(random_state, "random_state", minimum=0)
        positive_frequency(frequency)
        self.estimator = (
            HistGradientBoostingRegressor(random_state=random_state)
            if estimator is None
            else estimator
        )
        if not hasattr(self.estimator, "fit") or not hasattr(self.estimator, "predict"):
            raise TypeError("estimator must be a scikit-learn style regressor")
        self.lags = lags
        self.horizon = horizon
        self.frequency = frequency
        self.random_state = random_state
        if holidays is None:
            holidays = ()
        self.holidays = frozenset(pd.Timestamp(day).date() for day in holidays)
        self._covariates = (
            None
            if covariates is None
            else _covariate_table(covariates, covariate_timestamp_column)
        )
        self._model: RegressorMixin | None = None
        self._history: np.ndarray | None = None
        self._last_timestamp: pd.Timestamp | None = None

    @property
    def covariate_columns(self) -> tuple[str, ...]:
        return () if self._covariates is None else tuple(self._covariates.columns)

    def _target_features(self, targets: pd.DatetimeIndex) -> list[float]:
        first = targets[0]
        hour = first.hour + first.minute / 60 + first.second / 3600
        weekday = first.day_of_week
        features = [
            math.sin(2 * math.pi * hour / 24),
            math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * weekday / 7),
            math.cos(2 * math.pi * weekday / 7),
            float(weekday >= 5),
        ]
        if self.holidays:
            features.extend(float(stamp.date() in self.holidays) for stamp in targets)
        if self._covariates is not None:
            table = self._covariates
            if str(getattr(table.index, "tz", None)) != str(targets.tz):
                raise ValueError("Covariate timestamps must use the traffic timezone")
            missing = targets[~targets.isin(table.index)]
            if len(missing):
                raise ValueError(f"Covariates do not cover target timestamp {missing[0]}")
            features.extend(table.loc[targets].to_numpy().ravel().tolist())
        return features

    def fit_frame(
        self,
        frame: pd.DataFrame,
        *,
        timestamp_column: str = "date_time",
        target_column: str = "traffic_volume",
    ) -> DirectTrafficForecaster:
        """Fit a fresh estimator on every complete (lags, horizon) window."""

        ordered = regular_traffic_frame(frame, timestamp_column, target_column, self.frequency)
        minimum = self.lags + self.horizon + 1
        if len(ordered) < minimum:
            raise ValueError(f"Need at least {minimum} observations for two training windows")
        values = ordered[target_column].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(ordered[timestamp_column])
        rows, targets = [], []
        for origin in range(self.lags - 1, len(values) - self.horizon):
            lead_times = timestamps[origin + 1 : origin + 1 + self.horizon]
            rows.append(
                values[origin - self.lags + 1 : origin + 1].tolist()
                + self._target_features(lead_times)
            )
            targets.append(values[origin + 1 : origin + 1 + self.horizon])
        estimator = clone(self.estimator)
        joint = (
            _supports_multioutput(estimator) if self.joint_outputs is None else self.joint_outputs
        )
        if self.horizon > 1 and not joint:
            estimator = MultiOutputRegressor(estimator)
        y = np.asarray(targets)
        estimator.fit(np.asarray(rows), y if self.horizon > 1 else y.ravel())
        self._model = estimator
        self._history = values[-self.lags :].copy()
        self._last_timestamp = timestamps[-1]
        return self

    def forecast(
        self,
        start: datetime | pd.Timestamp | str,
        *,
        periods: int,
        frequency: str = "h",
    ) -> pd.DataFrame:
        """Forecast up to ``horizon`` steps immediately after the training data."""

        timestamps = future_timestamps(
            self._last_timestamp, start, periods, frequency, self.frequency
        )
        if periods > self.horizon:
            raise ValueError("periods cannot exceed the trained horizon")
        assert self._model is not None and self._history is not None
        lead_times = pd.date_range(timestamps[0], periods=self.horizon, freq=self.frequency)
        row = self._history.tolist() + self._target_features(lead_times)
        output = np.asarray(self._model.predict(np.asarray([row])), dtype=float).reshape(-1)
        if not np.isfinite(output).all():
            raise ValueError("The direct model produced a non-finite forecast")
        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "predicted_traffic_volume": np.maximum(output[:periods], 0.0),
            }
        )
