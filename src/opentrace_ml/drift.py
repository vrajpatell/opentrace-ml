"""Streaming change detection for online forecast errors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(slots=True)
class PageHinkleyDetector:
    """Page-Hinkley test for a sustained increase in a monitored value.

    Feed one value per observation (for example, the absolute one-step forecast
    error). The statistic accumulates deviations above the running mean minus
    ``delta``; an alarm fires when it rises more than ``threshold`` above its
    minimum after at least ``min_samples`` values. The detector then resets so
    later alarms describe new changes. ``delta`` and ``threshold`` use the units
    of the monitored value (traffic counts for absolute errors).
    """

    delta: float = 0.0
    threshold: float = 50.0
    min_samples: int = 30
    _count: int = field(default=0, init=False, repr=False)
    _mean: float = field(default=0.0, init=False, repr=False)
    _cumulative: float = field(default=0.0, init=False, repr=False)
    _minimum: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("delta must be finite and non-negative")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int):
            raise TypeError("min_samples must be an integer")
        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")

    @property
    def statistic(self) -> float:
        """Current distance of the cumulative sum above its running minimum."""
        return self._cumulative - self._minimum

    def reset(self) -> None:
        self._count, self._mean, self._cumulative, self._minimum = 0, 0.0, 0.0, 0.0

    def update(self, value: float) -> bool:
        """Add one value and return True when a change is detected."""
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Monitored values must be finite")
        self._count += 1
        self._mean += (value - self._mean) / self._count
        self._cumulative += value - self._mean - self.delta
        self._minimum = min(self._minimum, self._cumulative)
        if self._count >= self.min_samples and self.statistic > self.threshold:
            self.reset()
            return True
        return False
