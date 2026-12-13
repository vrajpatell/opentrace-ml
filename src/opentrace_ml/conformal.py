"""Split-conformal prediction intervals for any TrafficForecaster, per lead."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime

import numpy as np
import pandas as pd

from ._temporal import positive_frequency, positive_integer, regular_traffic_frame
from .evaluation import rolling_backtest
from .protocols import TrafficForecaster


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """Return the finite-sample conformal quantile of non-negative scores.

    Uses the ``ceil((n + 1) * coverage)``-th smallest score, which gives at least
    ``coverage`` marginal coverage when calibration and test errors are
    exchangeable. Raises ValueError if there are too few scores for that rank.
    """
    values = np.sort(np.asarray(scores, dtype=float).ravel())
    if values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Conformity scores must be finite and non-negative")
    # Tolerance keeps exact ranks such as 10 * 0.9 from rounding up past n.
    rank = math.ceil((values.size + 1) * coverage - 1e-9)
    if rank > values.size:
        needed = math.ceil(coverage / (1 - coverage) - 1e-9)
        raise ValueError(
            f"{values.size} calibration windows cannot support {coverage:.0%} coverage; "
            f"use at least {needed}"
        )
    return float(values[rank - 1])


class ConformalTrafficForecaster:
    """Wrap a forecaster factory with calibrated per-lead prediction intervals.

    ``fit_frame`` runs a rolling backtest over the final calibration windows of
    the training frame, records absolute errors for each forecast lead, and
    takes their conformal quantile. The base model is then refit on all rows.
    ``forecast`` returns the base point forecast plus ``lower_traffic_volume``
    and ``upper_traffic_volume`` columns (lower bounds are clipped at zero).

    Coverage is guaranteed only when future errors resemble calibration errors
    (exchangeability). Traffic series drift and calibration windows with
    ``step < horizon`` overlap, so always check empirical coverage on held-out
    data with :func:`opentrace_ml.interval_metrics`.
    """

    def __init__(
        self,
        forecaster_factory: Callable[[], TrafficForecaster],
        *,
        coverage: float = 0.9,
        horizon: int = 24,
        calibration_windows: int = 10,
        step: int | None = None,
        frequency: str = "h",
    ) -> None:
        if not callable(forecaster_factory):
            raise TypeError("forecaster_factory must be callable")
        if isinstance(coverage, bool) or not math.isfinite(coverage) or not 0 < coverage < 1:
            raise ValueError("coverage must be between 0 and 1")
        positive_integer(horizon, "horizon")
        positive_integer(calibration_windows, "calibration_windows")
        step = horizon if step is None else step
        positive_integer(step, "step")
        positive_frequency(frequency)
        needed = math.ceil(coverage / (1 - coverage) - 1e-9)
        if calibration_windows < needed:
            raise ValueError(
                f"{coverage:.0%} coverage needs at least {needed} calibration windows"
            )
        self.forecaster_factory = forecaster_factory
        self.coverage = float(coverage)
        self.horizon = horizon
        self.calibration_windows = calibration_windows
        self.step = step
        self.frequency = frequency
        self._model: TrafficForecaster | None = None
        self._radius: np.ndarray | None = None
        self._report: dict[str, object] | None = None

    @property
    def calibration_report(self) -> dict[str, object]:
        """JSON-serializable interval radii and calibration settings."""
        if self._report is None:
            raise RuntimeError("Fit the forecaster before requesting its calibration report")
        return dict(self._report)

    def fit_frame(
        self,
        frame: pd.DataFrame,
        *,
        timestamp_column: str = "date_time",
        target_column: str = "traffic_volume",
    ) -> ConformalTrafficForecaster:
        ordered = regular_traffic_frame(frame, timestamp_column, target_column, self.frequency)
        span = (self.calibration_windows - 1) * self.step + self.horizon
        initial_window = len(ordered) - span
        if initial_window < 2:
            raise ValueError(
                f"Need more than {span + 1} observations for {self.calibration_windows} "
                "calibration windows"
            )
        backtest = rolling_backtest(
            ordered,
            forecaster_factory=self.forecaster_factory,
            initial_window=initial_window,
            horizon=self.horizon,
            step=self.step,
            frequency=self.frequency,
            timestamp_column=timestamp_column,
            target_column=target_column,
        )
        errors = np.abs(backtest["actual"].to_numpy() - backtest["predicted"].to_numpy())
        errors = errors.reshape(-1, self.horizon)
        radius = np.asarray(
            [conformal_quantile(errors[:, lead], self.coverage) for lead in range(self.horizon)]
        )
        model = self.forecaster_factory().fit_frame(
            ordered.copy(), timestamp_column=timestamp_column, target_column=target_column
        )
        self._model, self._radius = model, radius
        self._report = {
            "coverage": self.coverage,
            "horizon": self.horizon,
            "calibration_windows": int(errors.shape[0]),
            "step": self.step,
            "calibration_start": ordered.iloc[initial_window][timestamp_column].isoformat(),
            "lead_radius": radius.tolist(),
            "lead_mae": errors.mean(axis=0).tolist(),
        }
        return self

    def forecast(
        self,
        start: datetime | pd.Timestamp | str,
        *,
        periods: int,
        frequency: str = "h",
    ) -> pd.DataFrame:
        if self._model is None or self._radius is None:
            raise RuntimeError("Fit the forecaster before requesting a forecast")
        positive_integer(periods, "periods")
        if periods > self.horizon:
            raise ValueError("periods cannot exceed the calibrated horizon")
        result = self._model.forecast(start, periods=periods, frequency=frequency)
        result = result.loc[:, ["timestamp", "predicted_traffic_volume"]].reset_index(drop=True)
        point = result["predicted_traffic_volume"].to_numpy(dtype=float)
        radius = self._radius[:periods]
        result["lower_traffic_volume"] = np.maximum(point - radius, 0.0)
        result["upper_traffic_volume"] = point + radius
        return result
