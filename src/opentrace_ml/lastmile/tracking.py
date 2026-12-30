"""Bounded live tracking for one trip, with explicit GPS and network health.

Position comes from a constant-velocity Kalman filter in local metres. The
tracker never snaps to a road: choosing between parallel streets from one noisy
jump is exactly the mistake to avoid. Use :class:`opentrace_ml.HMMMapMatcher`
afterwards for retrospective matching.

All times are arguments, so replaying the same events gives the same output, and
an estimate depends only on what had arrived by then.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ._geometry import LatLon, distance_m, from_xy, to_xy
from .contracts import (
    RADIUS_68_OVER_SIGMA,
    Code,
    LocationObservation,
    ReasonCode,
    aware,
    finite,
    non_negative,
    positive,
)

#: 99.9 % point of a chi-square distribution with two degrees of freedom.
_GATE = -2 * math.log(1 - 0.999)


class TrackState(Code):
    """GPS health. ``recovering`` means fixes are back but not yet trusted."""

    WAITING = "waiting"
    FRESH = "fresh"
    DEGRADED = "degraded"
    STALE = "stale"
    LOST = "lost"
    RECOVERING = "recovering"


class Motion(Code):
    MOVING = "moving"
    STATIONARY = "stationary"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Limits in seconds and metres."""

    fresh_s: float = 6.0
    #: Longest projection past the last accepted fix.
    max_prediction_s: float = 15.0
    lost_s: float = 60.0
    network_stale_s: float = 30.0
    max_accuracy_m: float = 60.0
    good_accuracy_m: float = 25.0
    max_speed_m_s: float = 40.0
    #: White-noise acceleration intensity (m²/s³): how freely velocity may change.
    manoeuvre_m2_s3: float = 2.0
    recovery_fixes: int = 3
    #: Identical coordinates in a row before asking whether the fix is frozen.
    frozen_repeats: int = 4
    stationary_speed_m_s: float = 0.7
    history: int = 32

    def __post_init__(self) -> None:
        for name in ("fresh_s", "max_prediction_s", "lost_s", "network_stale_s",
                     "max_accuracy_m", "good_accuracy_m", "max_speed_m_s",
                     "manoeuvre_m2_s3", "stationary_speed_m_s"):
            positive(getattr(self, name), name)
        if not self.fresh_s <= self.max_prediction_s <= self.lost_s:
            raise ValueError("Require fresh_s <= max_prediction_s <= lost_s")
        for name, low in (("recovery_fixes", 1), ("frozen_repeats", 2), ("history", 8)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer of at least {low}")


@dataclass(frozen=True, slots=True)
class InertialReading:
    """Optional device motion reading: gravity-free acceleration RMS and 0-1 quality."""

    observed_at: datetime
    acceleration_rms_m_s2: float
    quality: float

    def __post_init__(self) -> None:
        aware(self.observed_at, "observed_at")
        non_negative(self.acceleration_rms_m_s2, "acceleration_rms_m_s2")
        if not 0 <= finite(self.quality, "quality") <= 1:
            raise ValueError("quality must be between 0 and 1")


@dataclass(frozen=True, slots=True, repr=False)
class TrackEstimate:
    """What is known at ``as_of``.

    ``position`` is ``None`` once projection has expired; ``last_known`` then holds
    the last filtered position. ``projected`` marks a position that no fix supports
    yet. ``uncertainty_m`` is the filter's 68 % radius and assumes its motion model.
    """

    as_of: datetime
    state: TrackState
    position: LatLon | None
    uncertainty_m: float | None
    projected: bool
    last_known: LatLon | None
    speed_m_s: float | None
    motion: Motion
    gps_age_s: float | None
    network_age_s: float | None
    segment: int
    reasons: tuple[ReasonCode, ...]

    _private_fields = ("position", "last_known")

    def __repr__(self) -> str:
        return f"TrackEstimate(state={self.state}, motion={self.motion}, position=redacted)"


class LiveTracker:
    """Track one trip. Create a new instance per trip and :meth:`clear` it after.

    Memory is constant: the filter state plus ``config.history`` recent fixes.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.clear()

    def __repr__(self) -> str:
        return f"LiveTracker(segment={self._segment}, position=redacted)"

    def clear(self) -> None:
        """Forget everything about the trip."""
        self._origin: LatLon | None = None
        self._x: np.ndarray = np.zeros(4)
        self._p: np.ndarray = np.zeros((4, 4))
        self._time: datetime | None = None
        self._clock: datetime | None = None
        self._last_received: datetime | None = None
        self._last_good: datetime | None = None
        self._newest_seen: datetime | None = None
        self._recent: deque[tuple[datetime, float, float, float]] = deque(
            maxlen=self.config.history
        )
        self._seen: deque[tuple[datetime, float, float]] = deque(maxlen=self.config.history)
        self._rejected: deque[LocationObservation] = deque(maxlen=self.config.recovery_fixes)
        self._repeats = 0
        self._recovering = 0
        self._segment = 0
        self._accuracy = math.inf
        self._inertial: InertialReading | None = None
        self._last_position: LatLon | None = None

    # --- input ----------------------------------------------------------------------

    def _advance_clock(self, now: datetime) -> None:
        aware(now, "time")
        if self._clock is not None and now < self._clock:
            raise ValueError("Tracker time cannot move backwards")
        self._clock = now

    def heartbeat(self, received_at: datetime) -> TrackEstimate:
        """Record network contact that carried no position."""
        self._advance_clock(received_at)
        self._last_received = received_at
        return self._estimate(received_at, [])

    def add_inertial(self, reading: InertialReading) -> None:
        """Supply an optional motion reading, used only to recognise frozen fixes."""
        if self._inertial is None or reading.observed_at >= self._inertial.observed_at:
            self._inertial = reading

    def tick(self, now: datetime) -> TrackEstimate:
        """Report the state at ``now`` without new data."""
        self._advance_clock(now)
        return self._estimate(now, [])

    def update(self, fix: LocationObservation, *, received_at: datetime) -> TrackEstimate:
        """Process one fix in arrival order and return the estimate at ``received_at``."""
        if not isinstance(fix, LocationObservation):
            raise TypeError("fix must be a LocationObservation")
        self._advance_clock(received_at)
        self._last_received = received_at
        reason = self._ingest(fix, received_at)
        extra = [reason]
        if reason is ReasonCode.FIX_ACCEPTED and self._recovering:
            self._recovering -= 1
            if not self._recovering:
                extra.append(ReasonCode.REACQUIRED)
        return self._estimate(received_at, extra)

    def _ingest(self, fix: LocationObservation, received_at: datetime) -> ReasonCode:
        key = (fix.observed_at, fix.latitude, fix.longitude)
        if key in self._seen:
            return ReasonCode.FIX_DUPLICATE
        self._seen.append(key)
        if (fix.observed_at - received_at).total_seconds() > 1.0:
            return ReasonCode.FIX_FROM_FUTURE
        if self._newest_seen is not None and fix.observed_at <= self._newest_seen:
            # Late or conflicting data never rewrites a decision already made.
            return ReasonCode.FIX_OUT_OF_ORDER
        self._newest_seen = fix.observed_at
        if fix.accuracy_m > self.config.max_accuracy_m:
            return ReasonCode.FIX_INACCURATE
        here = (fix.latitude, fix.longitude)
        if self._frozen(fix):
            return ReasonCode.FIX_FROZEN

        gap = math.inf if self._time is None else (fix.observed_at - self._time).total_seconds()
        if self._origin is None or gap > self.config.max_prediction_s:
            resumed = self._origin is not None
            self._start(fix)
            if resumed:
                self._segment += 1
                self._recovering = self.config.recovery_fixes
            return ReasonCode.FIX_ACCEPTED

        self._predict(gap)
        self._time = fix.observed_at
        measured = np.array(to_xy(here, self._origin))
        noise = np.eye(2) * self._variance(fix.accuracy_m)
        innovation = measured - self._x[:2]
        spread = self._p[:2, :2] + noise
        mahalanobis = float(innovation @ np.linalg.solve(spread, innovation))
        speed = distance_m(here, self._position()) / gap if gap > 0 else math.inf
        slack = 2 * fix.accuracy_m / max(gap, 1e-3)
        # A sharp turn leaves the predicted line by up to about 1.5 x the distance ridden.
        turn = 1.5 * gap * math.hypot(self._x[2], self._x[3]) + 2 * fix.accuracy_m
        unexpected = mahalanobis > _GATE and math.hypot(*innovation) > turn
        if unexpected or speed > self.config.max_speed_m_s + slack:
            return self._reject(fix)
        self._rejected.clear()
        self._correct(np.eye(4)[:2], measured, noise)
        if (
            fix.speed_m_s is not None
            and fix.heading_deg is not None
            and fix.speed_accuracy_m_s is not None
            and fix.speed_m_s > 1.0
        ):
            angle = math.radians(fix.heading_deg)
            velocity = fix.speed_m_s * np.array([math.sin(angle), math.cos(angle)])
            self._correct(np.eye(4)[2:], velocity, np.eye(2) * fix.speed_accuracy_m_s**2)
        self._accept(fix)
        return ReasonCode.FIX_ACCEPTED

    def _frozen(self, fix: LocationObservation) -> bool:
        """Identical coordinates while the device reports movement."""
        same = bool(self._recent) and self._recent[-1][1:3] == (fix.latitude, fix.longitude)
        self._repeats = self._repeats + 1 if same else 1
        if self._repeats < self.config.frozen_repeats:
            return False
        moving = fix.speed_m_s is not None and fix.speed_m_s > 1.5
        reading = self._inertial
        if (
            reading is not None
            and reading.quality >= 0.5
            and abs((fix.observed_at - reading.observed_at).total_seconds()) <= 5
        ):
            moving = moving or reading.acceleration_rms_m_s2 > 1.0
        return moving

    def _reject(self, fix: LocationObservation) -> ReasonCode:
        """Hold a jump back until several later fixes agree with each other."""
        previous = self._rejected[-1] if self._rejected else None
        if previous is not None:
            seconds = (fix.observed_at - previous.observed_at).total_seconds()
            apart = distance_m(
                (fix.latitude, fix.longitude), (previous.latitude, previous.longitude)
            )
            allowed = self.config.max_speed_m_s * seconds + 2 * (
                fix.accuracy_m + previous.accuracy_m
            )
            if seconds > self.config.max_prediction_s or apart > allowed:
                self._rejected.clear()
        self._rejected.append(fix)
        if len(self._rejected) >= self.config.recovery_fixes:
            self._start(fix)
            self._segment += 1
            self._recovering = self.config.recovery_fixes
            return ReasonCode.FIX_ACCEPTED
        return ReasonCode.FIX_IMPLAUSIBLE

    # --- filter ---------------------------------------------------------------------

    @staticmethod
    def _variance(accuracy_m: float) -> float:
        return (accuracy_m / RADIUS_68_OVER_SIGMA) ** 2

    def _start(self, fix: LocationObservation) -> None:
        self._origin = (fix.latitude, fix.longitude)
        self._x = np.zeros(4)
        variance = self._variance(fix.accuracy_m)
        self._p = np.diag([variance, variance, 100.0, 100.0])
        self._time = fix.observed_at
        self._rejected.clear()
        self._recent.clear()
        self._accept(fix)

    def _accept(self, fix: LocationObservation) -> None:
        self._last_good = fix.observed_at
        self._accuracy = fix.accuracy_m
        self._recent.append((fix.observed_at, fix.latitude, fix.longitude, fix.accuracy_m))
        self._last_position = self._position()

    def _motion_model(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = seconds
        # Continuous white-noise acceleration: the same growth however time is split.
        block = self.config.manoeuvre_m2_s3 * np.array(
            [[seconds**3 / 3, seconds**2 / 2], [seconds**2 / 2, seconds]]
        )
        noise = np.zeros((4, 4))
        noise[0::2, 0::2] = block  # east and its speed
        noise[1::2, 1::2] = block  # north and its speed
        return f, noise

    def _predict(self, seconds: float) -> None:
        f, noise = self._motion_model(seconds)
        self._x = f @ self._x
        self._p = f @ self._p @ f.T + noise

    def _correct(self, h: np.ndarray, measured: np.ndarray, noise: np.ndarray) -> None:
        gain = np.linalg.solve(h @ self._p @ h.T + noise, h @ self._p).T
        self._x = self._x + gain @ (measured - h @ self._x)
        # Joseph form keeps the covariance symmetric and positive.
        keep = np.eye(4) - gain @ h
        self._p = keep @ self._p @ keep.T + gain @ noise @ gain.T

    def _position(self, state: np.ndarray | None = None) -> LatLon:
        assert self._origin is not None
        x = self._x if state is None else state
        return from_xy(float(x[0]), float(x[1]), self._origin)

    # --- output ---------------------------------------------------------------------

    def _motion(self) -> Motion:
        if self._recovering or len(self._recent) < 3:
            return Motion.UNKNOWN
        window = [r for r in self._recent
                  if (self._recent[-1][0] - r[0]).total_seconds() <= 30]
        seconds = (window[-1][0] - window[0][0]).total_seconds()
        if seconds < 4:
            return Motion.UNKNOWN
        half = len(window) // 2
        # Compare mean positions of both halves, so jitter averages out.
        first = np.mean([r[1:3] for r in window[:half]], axis=0)
        second = np.mean([r[1:3] for r in window[-half:]], axis=0)
        moved = distance_m((float(first[0]), float(first[1])),
                           (float(second[0]), float(second[1])))
        noise = 2 * float(np.mean([r[3] for r in window])) * math.sqrt(2 / half)
        if moved > max(noise, self.config.stationary_speed_m_s * seconds / 2):
            return Motion.MOVING
        if self._repeats >= self.config.frozen_repeats:
            # Identical coordinates: standing still and a frozen receiver look alike.
            return Motion.UNKNOWN
        return Motion.STATIONARY

    def _estimate(self, now: datetime, reasons: list[ReasonCode]) -> TrackEstimate:
        config = self.config
        network_age = (
            None if self._last_received is None else (now - self._last_received).total_seconds()
        )
        if network_age is not None and network_age > config.network_stale_s:
            reasons.append(ReasonCode.NETWORK_STALE)
        if self._last_good is None or self._time is None:
            reasons.append(ReasonCode.NO_FIX_YET)
            return TrackEstimate(
                now, TrackState.WAITING, None, None, False, None, None, Motion.UNKNOWN, None,
                network_age, self._segment, tuple(reasons),
            )
        age = max(0.0, (now - self._last_good).total_seconds())
        ahead = max(0.0, (now - self._time).total_seconds())
        position: LatLon | None = None
        uncertainty: float | None = None
        speed: float | None = None
        projected = False
        if age <= config.max_prediction_s:
            f, noise = self._motion_model(ahead)
            state = f @ self._x
            covariance = f @ self._p @ f.T + noise
            position = self._position(state)
            uncertainty = RADIUS_68_OVER_SIGMA * math.sqrt(
                max(0.0, (covariance[0, 0] + covariance[1, 1]) / 2)
            )
            speed = float(math.hypot(state[2], state[3]))
            projected = age > 0
            if projected:
                reasons.append(ReasonCode.PROJECTED)
        else:
            reasons.append(ReasonCode.PROJECTION_EXPIRED)
        if age > config.lost_s:
            status = TrackState.LOST
        elif age > config.max_prediction_s:
            status = TrackState.STALE
        elif self._recovering:
            status = TrackState.RECOVERING
        elif age > config.fresh_s or self._accuracy > config.good_accuracy_m or self._rejected:
            status = TrackState.DEGRADED
        else:
            status = TrackState.FRESH
        motion = self._motion() if age <= config.fresh_s else Motion.UNKNOWN
        return TrackEstimate(
            now, status, position, uncertainty, projected, self._last_position, speed, motion,
            age, network_age, self._segment, tuple(dict.fromkeys(reasons)),
        )
