"""Estimate a door from past confirmed arrivals at one destination.

Three estimators share one interface so they can be compared: a robust medoid (the
default, no extra import), DBSCAN and HDBSCAN from scikit-learn. All return the
place with the most support, not an average between two doors.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from ..lastmile._geometry import LatLon, from_xy, to_xy
from ..lastmile.contracts import RADIUS_68_OVER_SIGMA, ProcessingConsent, aware
from ..lastmile.entrances import ArrivalObservation

METHODS = ("medoid", "dbscan", "hdbscan", "mean")


@dataclass(frozen=True, slots=True, repr=False)
class DoorEstimate:
    """A likely handover place. ``uncertainty_m`` is a 68 % radius."""

    latitude: float
    longitude: float
    uncertainty_m: float
    trips: int
    ignored_trips: int
    method: str

    def __repr__(self) -> str:
        return f"DoorEstimate(trips={self.trips}, location=redacted)"


def trip_positions(
    arrivals: Iterable[ArrivalObservation], *, consent: ProcessingConsent, now: datetime,
    min_dwell_s: float = 45.0, max_accuracy_m: float = 40.0,
) -> dict[str, list[tuple[LatLon, float]]]:
    """One median position per confirmed trip, grouped by destination."""
    consent.require("entrance_inference")
    aware(now, "now")
    trips: dict[tuple[str, str], list[ArrivalObservation]] = {}
    for item in arrivals:
        if (
            item.handover_confirmed is True and item.dwell_s >= min_dwell_s
            and item.accuracy_m <= max_accuracy_m and item.observed_at <= now
        ):
            trips.setdefault((item.destination_id, item.trip_id), []).append(item)
    found: dict[str, list[tuple[LatLon, float]]] = {}
    for (destination, _), pings in sorted(trips.items()):
        where = (
            statistics.median(p.latitude for p in pings),
            statistics.median(p.longitude for p in pings),
        )
        accuracy = statistics.median(p.accuracy_m for p in pings)
        found.setdefault(destination, []).append((where, accuracy))
    return found


def _weighted(points: Sequence[tuple[float, float]], sigmas: Sequence[float]) -> tuple[float, float]:
    weights = [1 / s**2 for s in sigmas]
    total = sum(weights)
    return (
        sum(w * x for w, (x, _) in zip(weights, points)) / total,
        sum(w * y for w, (_, y) in zip(weights, points)) / total,
    )


def estimate_door(
    positions: Sequence[tuple[LatLon, float]], *, method: str = "medoid", min_trips: int = 3,
    radius_m: float = 20.0,
) -> DoorEstimate | None:
    """The best supported place, or ``None`` when fewer than ``min_trips`` agree."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if min_trips < 3:
        raise ValueError("min_trips must be at least 3")
    if len(positions) < min_trips:
        return None
    origin = positions[0][0]
    points = [to_xy(p, origin) for p, _ in positions]
    sigmas = [max(2.0, a / RADIUS_68_OVER_SIGMA) for _, a in positions]
    if method in ("dbscan", "hdbscan"):
        import numpy as np
        from sklearn.cluster import DBSCAN, HDBSCAN

        model = (
            DBSCAN(eps=radius_m, min_samples=min_trips) if method == "dbscan"
            else HDBSCAN(min_cluster_size=min_trips, allow_single_cluster=True, copy=True)
        )
        labels = model.fit_predict(np.array(points)).tolist()
        sizes = {k: labels.count(k) for k in set(labels) if k >= 0}
        if not sizes:
            return None
        best = max(sorted(sizes), key=sizes.__getitem__)
        chosen = [i for i, label in enumerate(labels) if label == best]
    elif method == "mean":
        chosen = list(range(len(points)))
    else:
        # Distances are cut at the radius, so a far group cannot pull the choice.
        def cost(i: int) -> float:
            return sum(min(radius_m, math.dist(points[i], q)) for q in points)

        centre = min(range(len(points)), key=lambda i: (cost(i), i))
        chosen = [
            i for i, p in enumerate(points)
            if math.dist(points[centre], p) <= max(radius_m, 2 * sigmas[i])
        ]
        if len(chosen) < min_trips:
            return None
    x, y = _weighted([points[i] for i in chosen], [sigmas[i] for i in chosen])
    spread = math.sqrt(
        sum((points[i][0] - x) ** 2 + (points[i][1] - y) ** 2 for i in chosen)
        / (2 * max(1, len(chosen) - 1))
    )
    # Errors between trips at one place are correlated (same buildings, same sky), so
    # the estimate is never treated as better than a few metres.
    error = max(3.0, spread / math.sqrt(len(chosen))) * RADIUS_68_OVER_SIGMA
    latitude, longitude = from_xy(x, y, origin)
    return DoorEstimate(
        latitude, longitude, error, len(chosen), len(points) - len(chosen), method
    )


