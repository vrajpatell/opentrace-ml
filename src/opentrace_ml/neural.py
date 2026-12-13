"""CPU neural-network traffic forecasts with training-only preprocessing."""

from __future__ import annotations

import math
import warnings
from collections import deque
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ._temporal import (
    future_timestamps,
    positive_frequency,
    positive_integer,
    regular_traffic_frame,
)


class NeuralTrafficForecaster:
    """Batch-trained multilayer perceptron using lag and calendar features.

    Input and target scalers are fitted only on training examples. Each example
    uses observations strictly before its target time. ``fit_frame`` replaces
    learned state; use OnlineTrafficForecaster for incremental updates instead.
    Multi-step forecasts recursively consume predictions and never change the
    fitted history. This experimental point forecaster has no uncertainty model;
    wrap it in ConformalTrafficForecaster for calibrated intervals.

    By default the network is trained with L-BFGS for at most ``max_iter``
    iterations. With ``early_stopping=True`` the number of Adam epochs is chosen
    on the chronologically last ``validation_fraction`` of training examples
    (never a random split), then the network is refit on every example for that
    many epochs. ``training_report`` records iterations and convergence.
    """

    def __init__(
        self,
        lags: int = 24,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        *,
        frequency: str = "h",
        alpha: float = 0.01,
        max_iter: int = 500,
        random_state: int = 42,
        early_stopping: bool = False,
        validation_fraction: float = 0.15,
        n_iter_no_change: int = 20,
    ) -> None:
        positive_integer(lags, "lags")
        positive_integer(max_iter, "max_iter")
        positive_integer(random_state, "random_state", minimum=0)
        positive_frequency(frequency)
        if not hidden_layer_sizes:
            raise ValueError("At least one hidden layer is required")
        for width in hidden_layer_sizes:
            positive_integer(width, "hidden layer width")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if not isinstance(early_stopping, bool):
            raise TypeError("early_stopping must be a boolean")
        if (
            isinstance(validation_fraction, bool)
            or not math.isfinite(validation_fraction)
            or not 0 < validation_fraction < 1
        ):
            raise ValueError("validation_fraction must be between 0 and 1")
        positive_integer(n_iter_no_change, "n_iter_no_change")
        self.lags = lags
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.frequency = frequency
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.early_stopping = early_stopping
        self.validation_fraction = float(validation_fraction)
        self.n_iter_no_change = n_iter_no_change
        self._training_report: dict[str, object] | None = None
        self._model: TransformedTargetRegressor | None = None
        self._history: tuple[float, ...] = ()
        self._last_timestamp: pd.Timestamp | None = None

    @staticmethod
    def _features(timestamp: pd.Timestamp, history: list[float]) -> list[float]:
        hour = timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600
        weekday = timestamp.day_of_week
        return history + [
            math.sin(2 * math.pi * hour / 24),
            math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * weekday / 7),
            math.cos(2 * math.pi * weekday / 7),
            float(weekday >= 5),
        ]

    def fit_frame(
        self,
        frame: pd.DataFrame,
        *,
        timestamp_column: str = "date_time",
        target_column: str = "traffic_volume",
    ) -> NeuralTrafficForecaster:
        """Fit a fresh network on at least ``lags + 2`` regular observations.

        Duplicate timestamps, gaps, missing values, and negative/non-finite
        volumes are rejected. Shuffled input is sorted without modifying it.
        Failed validation leaves any previously fitted model intact.
        """

        ordered = regular_traffic_frame(frame, timestamp_column, target_column, self.frequency)
        if len(ordered) < self.lags + 2:
            raise ValueError(f"Need at least {self.lags + 2} observations to train the network")
        values = ordered[target_column].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(ordered[timestamp_column])
        features = np.asarray(
            [
                self._features(timestamps[i], values[i - self.lags : i].tolist())
                for i in range(self.lags, len(values))
            ]
        )
        targets = values[self.lags :]
        if not self.early_stopping:
            # L-BFGS uses all training examples; no random validation split or hidden
            # early-stopping holdout can mix future observations into preprocessing.
            model = self._pipeline(solver="lbfgs", max_iter=self.max_iter)
            model.fit(features, targets)
            network = model.regressor_.named_steps["mlpregressor"]
            report: dict[str, object] = {
                "solver": "lbfgs",
                "iterations": int(network.n_iter_),
                "max_iter": self.max_iter,
                "converged": bool(network.n_iter_ < self.max_iter),
                "early_stopping": False,
            }
        else:
            epochs, validation = self._select_epochs(features, targets)
            model = self._pipeline(solver="adam", max_iter=epochs)
            with warnings.catch_warnings():
                # The epoch count was chosen on validation data, so stopping at
                # it is intentional rather than a convergence failure.
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(features, targets)
            report = {
                "solver": "adam",
                "iterations": epochs,
                "max_iter": self.max_iter,
                "converged": bool(validation["stopped_early"]),
                "early_stopping": True,
                **validation,
            }
        self._model = model
        self._training_report = report
        self._history = tuple(values[-self.lags :])
        self._last_timestamp = timestamps[-1]
        return self

    @property
    def training_report(self) -> dict[str, object]:
        """Copy of solver, iteration count, convergence, and validation details."""
        if self._training_report is None:
            raise RuntimeError("Fit the forecaster before requesting its training report")
        return dict(self._training_report)

    def _pipeline(self, *, solver: str, max_iter: int) -> TransformedTargetRegressor:
        extra: dict[str, object] = {}
        if solver == "adam":
            # Disable the loss-plateau stop so exactly ``max_iter`` epochs run.
            extra = {"tol": 0.0, "n_iter_no_change": max_iter + 1}
        return TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=self.hidden_layer_sizes,
                    activation="relu",
                    solver=solver,
                    alpha=self.alpha,
                    max_iter=max_iter,
                    random_state=self.random_state,
                    **extra,
                ),
            ),
            transformer=StandardScaler(),
        )

    def _select_epochs(
        self, features: np.ndarray, targets: np.ndarray
    ) -> tuple[int, dict[str, object]]:
        """Choose Adam epochs on the latest examples; scalers see only the head."""
        validation_size = max(1, round(len(targets) * self.validation_fraction))
        split = len(targets) - validation_size
        if split < 2:
            raise ValueError("Too few examples for a chronological validation split")
        x_scaler = StandardScaler().fit(features[:split])
        y_scaler = StandardScaler().fit(targets[:split, None])
        train_x = x_scaler.transform(features[:split])
        train_y = y_scaler.transform(targets[:split, None]).ravel()
        valid_x = x_scaler.transform(features[split:])
        network = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            random_state=self.random_state,
        )
        best_mae, best_epoch, stale = math.inf, 1, 0
        epoch = 0
        for epoch in range(1, self.max_iter + 1):
            network.partial_fit(train_x, train_y)
            predicted = y_scaler.inverse_transform(network.predict(valid_x)[:, None]).ravel()
            mae = float(np.mean(np.abs(predicted - targets[split:])))
            if not math.isfinite(mae):
                raise ValueError("Validation loss became non-finite during training")
            if mae < best_mae:
                best_mae, best_epoch, stale = mae, epoch, 0
            else:
                stale += 1
                if stale >= self.n_iter_no_change:
                    break
        return best_epoch, {
            "validation_examples": validation_size,
            "best_epoch": best_epoch,
            "epochs_evaluated": epoch,
            "validation_mae": best_mae,
            "stopped_early": stale >= self.n_iter_no_change,
        }

    def forecast(
        self,
        start: datetime | pd.Timestamp | str,
        *,
        periods: int,
        frequency: str = "h",
    ) -> pd.DataFrame:
        """Recursively forecast consecutive steps immediately after training.

        The requested frequency and timezone must match training. Negative
        estimates are clipped to zero; non-finite model outputs raise an error.
        Convergence warnings during fitting remain visible to callers.
        """

        timestamps = future_timestamps(
            self._last_timestamp, start, periods, frequency, self.frequency
        )
        assert self._model is not None
        history = deque(self._history, maxlen=self.lags)
        predictions: list[float] = []
        for timestamp in timestamps:
            features = np.asarray([self._features(timestamp, list(history))])
            value = float(self._model.predict(features)[0])
            if not math.isfinite(value):
                raise ValueError("The neural network produced a non-finite forecast")
            value = max(0.0, value)
            predictions.append(value)
            history.append(value)
        return pd.DataFrame({"timestamp": timestamps, "predicted_traffic_volume": predictions})

    def export_model(self):
        """Export bounded data-only MLP state for Python/Go fixed-offset inference.

        Train on UTC or an explicit fixed offset. Naive and DST-zone histories
        must be converted explicitly before fitting; export never guesses a zone.
        """
        from .portable_neural import PortableNeuralModel

        if self._model is None or self._last_timestamp is None:
            raise RuntimeError("Fit the forecaster before exporting")
        zone = self._last_timestamp.tz
        if zone is None or not (isinstance(zone, timezone) or str(zone) == "UTC"):
            raise ValueError("Neural export requires training in UTC or a fixed datetime.timezone")
        try:
            nanos = positive_frequency(self.frequency).nanos
        except ValueError as error:
            raise ValueError("Neural export requires a fixed integer-second cadence") from error
        if nanos % 1_000_000_000:
            raise ValueError("Neural export requires a fixed integer-second cadence")
        scaler = self._model.regressor_.named_steps["standardscaler"]
        network = self._model.regressor_.named_steps["mlpregressor"]
        target = self._model.transformer_
        return PortableNeuralModel(
            lags=int(self.lags),
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            weights=[matrix.tolist() for matrix in network.coefs_],  # type: ignore[arg-type]
            biases=[bias.tolist() for bias in network.intercepts_],  # type: ignore[arg-type]
            target_mean=float(target.mean_[0]),
            target_scale=float(target.scale_[0]),
            history=self._history,
            last_timestamp=self._last_timestamp.isoformat(),
            frequency_seconds=nanos // 1_000_000_000,
        )
