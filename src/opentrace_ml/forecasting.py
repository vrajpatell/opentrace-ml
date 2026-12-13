"""Incremental traffic-volume forecasting suitable for streaming updates."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

from ._temporal import positive_frequency, positive_integer, validated_traffic_frame
from .drift import PageHinkleyDetector
from .portable_forecasting import PortableTrafficModel


class OnlineTrafficForecaster:
    """Small online forecaster based on calendar signals and recent observations.

    ``update`` calls ``partial_fit`` so a running service can learn from each new
    traffic observation without retraining from scratch.

    Each update first scores the model on the new observation before learning
    from it (prequential evaluation) and stores the error in ``last_residual``.
    Pass a ``drift_detector`` such as :class:`PageHinkleyDetector` to monitor
    absolute errors; detected changes are appended to ``drift_events`` and the
    model keeps learning. Decide in the application whether to alert or retrain.
    """

    def __init__(
        self,
        lags: int = 6,
        random_state: int = 42,
        *,
        step_size: float = 0.2,
        drift_detector: PageHinkleyDetector | None = None,
    ) -> None:
        positive_integer(lags, "lags")
        positive_integer(random_state, "random_state", minimum=0)
        if isinstance(step_size, bool) or not math.isfinite(step_size) or not 0 < step_size <= 1:
            raise ValueError("step_size must be finite and in (0, 1]")
        self.step_size = step_size
        self.lags = lags
        self._history: deque[float] = deque(maxlen=lags)
        self._scaler = StandardScaler()
        self._model = SGDRegressor(
            loss="squared_error",
            penalty=None,
            learning_rate="constant",
            eta0=step_size,
            random_state=random_state,
        )
        self._fitted = False
        self._last_timestamp: pd.Timestamp | None = None
        if drift_detector is not None and not hasattr(drift_detector, "update"):
            raise TypeError("drift_detector must provide update(value) -> bool")
        self.drift_detector = drift_detector
        self.drift_events: list[pd.Timestamp] = []
        self.last_residual: float | None = None

    @staticmethod
    def _as_datetime(value: datetime | pd.Timestamp | str) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError("Timestamp cannot be missing")
        return timestamp

    def _require_later_timestamp(self, timestamp: pd.Timestamp) -> None:
        if self._last_timestamp is None:
            return
        if str(timestamp.tz) != str(self._last_timestamp.tz):
            raise ValueError("Timestamps must use the same timezone as previous observations")
        if timestamp <= self._last_timestamp:
            raise ValueError("Timestamp must be strictly later than the last observation")

    def _features(self, timestamp: pd.Timestamp, history: Iterable[float]) -> np.ndarray:
        values = list(history)
        if len(values) < self.lags:
            raise RuntimeError(f"Need {self.lags} observations before forecasting")

        hour = timestamp.hour + timestamp.minute / 60.0
        weekday = timestamp.day_of_week
        calendar = [
            math.sin(2 * math.pi * hour / 24),
            math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * weekday / 7),
            math.cos(2 * math.pi * weekday / 7),
            float(weekday >= 5),
        ]
        return np.asarray([calendar + values[-self.lags :]], dtype=float)

    def update(self, timestamp: datetime | pd.Timestamp | str, observed_volume: float) -> None:
        """Learn from one newly observed traffic volume."""

        volume = float(observed_volume)
        if not math.isfinite(volume) or volume < 0:
            raise ValueError("Traffic volume must be a finite non-negative number")

        parsed = self._as_datetime(timestamp)
        self._require_later_timestamp(parsed)
        if len(self._history) == self.lags:
            features = self._features(parsed, self._history)
            residual = None
            if self._fitted:
                before = float(self._model.predict(self._scaler.transform(features))[0])
                if math.isfinite(before):
                    residual = volume - max(0.0, before)
            scaler, model = deepcopy(self._scaler), deepcopy(self._model)
            scaler.partial_fit(features)
            if self._fitted:
                # Preserve the raw-space function as the online scaler changes.
                model.intercept_ += np.dot(
                    model.coef_, (scaler.mean_ - self._scaler.mean_) / self._scaler.scale_
                )
                model.coef_ *= scaler.scale_ / self._scaler.scale_
            transformed = scaler.transform(features)
            norm = float(np.dot(transformed[0], transformed[0]))
            if not np.isfinite(norm):
                raise ValueError("Traffic features exceed the supported numeric range")
            # Normalized least-mean-squares step: count-sized residuals are not
            # clipped to Huber's default 0.1, and large features cannot inflate
            # the effective update step. No future observations set this scale.
            model.eta0 = self.step_size / (1.0 + norm)
            model.partial_fit(transformed, np.asarray([volume]))
            if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():
                raise ValueError("Traffic parameters exceed the supported numeric range")
            self._scaler, self._model = scaler, model
            self._fitted = True
            if residual is not None:
                self.last_residual = residual
                if self.drift_detector is not None and self.drift_detector.update(abs(residual)):
                    self.drift_events.append(parsed)
        self._history.append(volume)
        self._last_timestamp = parsed

    def fit_frame(
        self,
        frame: pd.DataFrame,
        *,
        timestamp_column: str = "date_time",
        target_column: str = "traffic_volume",
    ) -> OnlineTrafficForecaster:
        """Append a validated, sorted batch without resetting learned state.

        Duplicate/missing timestamps and invalid targets are rejected before any
        update. A later batch must start after the last learned observation.
        """

        ordered = validated_traffic_frame(frame, timestamp_column, target_column)
        self._require_later_timestamp(ordered.iloc[0][timestamp_column])
        for timestamp, volume in ordered.itertuples(index=False, name=None):
            self.update(timestamp, volume)
        return self

    def predict(self, timestamp: datetime | pd.Timestamp | str) -> float:
        """Predict traffic volume for one timestamp using current history."""

        if not self._fitted:
            raise RuntimeError("The forecaster has not received enough training observations")
        parsed = self._as_datetime(timestamp)
        self._require_later_timestamp(parsed)
        features = self._features(parsed, self._history)
        prediction = float(self._model.predict(self._scaler.transform(features))[0])
        if not math.isfinite(prediction):
            raise ValueError("The online model produced a non-finite prediction")
        return max(0.0, prediction)

    def export_model(self) -> PortableTrafficModel:
        """Copy fitted scaler, linear parameters, and lags for portable inference.

        This is an inference snapshot, not a checkpoint for resuming training.
        Callers must use the same timestamp wall-clock convention and sampling
        cadence as training. No Python objects or pickle payloads are serialized.
        """
        if not self._fitted:
            raise RuntimeError("The forecaster has not received enough training observations")
        return PortableTrafficModel(
            lags=self.lags,
            mean=tuple(self._scaler.mean_.tolist()),
            scale=tuple(self._scaler.scale_.tolist()),
            coefficients=tuple(self._model.coef_.tolist()),
            intercept=float(self._model.intercept_[0]),
            history=tuple(self._history),
        )

    def forecast(
        self,
        start: datetime | pd.Timestamp | str,
        *,
        periods: int,
        frequency: str = "h",
    ) -> pd.DataFrame:
        """Produce a recursive multi-step forecast without mutating the model."""

        positive_integer(periods, "periods")
        offset = positive_frequency(frequency)
        if not self._fitted:
            raise RuntimeError("The forecaster has not received enough training observations")

        parsed = self._as_datetime(start)
        self._require_later_timestamp(parsed)
        timestamps = pd.date_range(start=parsed, periods=periods, freq=offset)
        if timestamps[0] != parsed:
            raise ValueError("Forecast start must be aligned to the requested frequency")
        history: deque[float] = deque(self._history, maxlen=self.lags)
        predictions: list[float] = []
        for timestamp in timestamps:
            features = self._features(timestamp, history)
            value = float(self._model.predict(self._scaler.transform(features))[0])
            if not math.isfinite(value):
                raise ValueError("The online model produced a non-finite forecast")
            value = max(0.0, value)
            predictions.append(value)
            history.append(value)
        return pd.DataFrame({"timestamp": timestamps, "predicted_traffic_volume": predictions})
