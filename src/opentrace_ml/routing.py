"""Transparent route-intelligence scoring built from ML and map signals."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True, slots=True)
class RouteSignals:
    """Normalized signals for one route candidate."""

    route_id: str
    distance_m: float
    shortest_distance_m: float
    potholes: int = 0
    other_hazards: int = 0
    traffic_ratio: float = 0.0
    unmatched_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.route_id, str) or not self.route_id:
            raise ValueError("Route ID must be a non-empty string")
        if any(
            isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0
            for v in (self.distance_m, self.shortest_distance_m)
        ):
            raise ValueError("Route distances must be positive and finite")
        if any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 0
            for v in (self.potholes, self.other_hazards)
        ):
            raise ValueError("Hazard counts must be non-negative integers")
        if (
            isinstance(self.traffic_ratio, bool)
            or not isinstance(self.traffic_ratio, Real)
            or not 0 <= self.traffic_ratio <= 1
        ):
            raise ValueError("traffic_ratio must be between 0 and 1")
        if (
            isinstance(self.unmatched_ratio, bool)
            or not isinstance(self.unmatched_ratio, Real)
            or not 0 <= self.unmatched_ratio <= 1
        ):
            raise ValueError("unmatched_ratio must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class RouteScoreWeights:
    """Penalty weights and caps for :func:`score_route`.

    Defaults reproduce the original fixed score: 7 points per pothole and 3 per
    other hazard (damage capped at 35), up to 30 for traffic, up to 20 for map
    uncertainty, and 50 points per unit of detour ratio (capped at 15).
    """

    pothole: float = 7.0
    other_hazard: float = 3.0
    damage_cap: float = 35.0
    traffic: float = 30.0
    map_uncertainty: float = 20.0
    detour: float = 50.0
    detour_cap: float = 15.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Route weight {name} must be a finite number")
            if value < 0:
                raise ValueError(f"Route weight {name} cannot be negative")

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in asdict(self).items()}


DEFAULT_ROUTE_WEIGHTS = RouteScoreWeights()


def _components(signals: RouteSignals) -> tuple[float, float, float, float, float]:
    detour_ratio = max(0.0, signals.distance_m / signals.shortest_distance_m - 1.0)
    return (
        float(signals.potholes),
        float(signals.other_hazards),
        float(signals.traffic_ratio),
        float(signals.unmatched_ratio),
        detour_ratio,
    )


def score_route(
    signals: RouteSignals, weights: RouteScoreWeights = DEFAULT_ROUTE_WEIGHTS
) -> dict[str, object]:
    """Return a 0–100 reliability score with auditable penalty components."""

    if not isinstance(weights, RouteScoreWeights):
        raise TypeError("weights must be a RouteScoreWeights instance")
    potholes, other, traffic, unmatched, detour_ratio = _components(signals)
    penalties = {
        "damage": min(weights.damage_cap, potholes * weights.pothole + other * weights.other_hazard),
        "traffic": traffic * weights.traffic,
        "map_uncertainty": unmatched * weights.map_uncertainty,
        "detour": min(weights.detour_cap, detour_ratio * weights.detour),
    }
    score = max(0.0, 100.0 - sum(penalties.values()))
    return {
        "route_id": signals.route_id,
        "reliability_score": round(score, 2),
        "penalties": {name: round(value, 2) for name, value in penalties.items()},
    }


def fit_route_weights(
    signals: Sequence[RouteSignals],
    observed_scores: Sequence[float],
    *,
    caps_from: RouteScoreWeights = DEFAULT_ROUTE_WEIGHTS,
) -> RouteScoreWeights:
    """Fit non-negative linear penalty weights to observed 0-100 route scores.

    ``observed_scores`` might be rider ratings or an outcome rescaled to 0-100
    (for example, on-time arrival rate). Weights solve non-negative least
    squares for ``100 - score`` on the uncapped components; the damage and
    detour caps are copied from ``caps_from``. Routes whose penalties would hit
    a cap during fitting bias the weights downward, so keep caps generous and
    inspect residuals. The result remains a transparent linear score.
    """

    from scipy.optimize import nnls

    if len(signals) != len(observed_scores) or len(signals) < 5:
        raise ValueError("Provide at least five routes with one observed score each")
    targets = np.asarray(observed_scores, dtype=float)
    if not np.isfinite(targets).all() or (targets < 0).any() or (targets > 100).any():
        raise ValueError("Observed scores must be finite and between 0 and 100")
    if any(not isinstance(item, RouteSignals) for item in signals):
        raise TypeError("signals must contain RouteSignals")
    design = np.asarray([_components(item) for item in signals], dtype=float)
    coefficients, _ = nnls(design, 100.0 - targets)
    pothole, other, traffic, unmatched, detour = (float(value) for value in coefficients)
    return RouteScoreWeights(
        pothole=pothole,
        other_hazard=other,
        damage_cap=caps_from.damage_cap,
        traffic=traffic,
        map_uncertainty=unmatched,
        detour=detour,
        detour_cap=caps_from.detour_cap,
    )
