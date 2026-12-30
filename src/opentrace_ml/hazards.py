"""Merge repeated detections of the same road defect into one hazard."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from .geo import EARTH_RADIUS_M, haversine_distance_m
from .models import GeoDetection, GeoPoint

DEFAULT_POTHOLE_LABELS: tuple[str, ...] = ("D40", "pothole")


@dataclass(frozen=True, slots=True)
class RoadHazard:
    """One physical defect seen in one or more frames.

    ``latitude``/``longitude`` are the confidence-weighted centroid of the member
    detections. ``frames`` counts distinct frame IDs (detections without a frame
    ID count individually). Timestamps are those of the source detections.
    """

    label: str
    latitude: float
    longitude: float
    detections: int
    frames: int
    max_confidence: float
    mean_confidence: float
    first_seen_seconds: float
    last_seen_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        self.parent[self.find(left)] = self.find(right)


def cluster_detections(
    detections: Sequence[GeoDetection],
    *,
    radius_m: float = 8.0,
    max_gap_seconds: float | None = None,
    min_detections: int = 1,
) -> tuple[RoadHazard, ...]:
    """Group same-label detections within ``radius_m`` of each other.

    Clustering is single-linkage: detections join a hazard when they are within
    ``radius_m`` of any member, so a long crack seen frame after frame stays one
    hazard. ``max_gap_seconds`` additionally requires members to be close in
    time, which is meaningful only for detections from one trip (timestamps are
    trip-relative). Hazards with fewer than ``min_detections`` members (for
    example, one-frame false positives) are dropped. Output is sorted by label,
    then first sighting. A spatial grid limits comparisons to nearby cells, so
    runtime is O(n log n + n k) for k detections near each one, along any road
    direction.
    """

    if isinstance(radius_m, bool) or not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive and finite")
    if max_gap_seconds is not None and (
        not math.isfinite(max_gap_seconds) or max_gap_seconds < 0
    ):
        raise ValueError("max_gap_seconds must be finite and non-negative")
    if isinstance(min_detections, bool) or not isinstance(min_detections, int) or min_detections < 1:
        raise ValueError("min_detections must be a positive integer")
    if any(not isinstance(item, GeoDetection) for item in detections):
        raise TypeError("cluster_detections requires GeoDetection items")

    by_label: dict[str, list[GeoDetection]] = defaultdict(list)
    for item in detections:
        by_label[item.detection.label].append(item)

    hazards: list[RoadHazard] = []
    for label, items in by_label.items():
        items.sort(key=lambda item: (item.latitude, item.longitude))
        sets = _DisjointSet(len(items))
        for i, j in _candidate_pairs(items, radius_m):
            left, right = items[i], items[j]
            if max_gap_seconds is not None and (
                abs(right.detection.timestamp_seconds - left.detection.timestamp_seconds)
                > max_gap_seconds
            ):
                continue
            if (
                haversine_distance_m(
                    GeoPoint(left.latitude, left.longitude, 0.0),
                    GeoPoint(right.latitude, right.longitude, 0.0),
                )
                <= radius_m
            ):
                sets.union(i, j)
        groups: dict[int, list[GeoDetection]] = defaultdict(list)
        for index, item in enumerate(items):
            groups[sets.find(index)].append(item)
        for members in groups.values():
            if len(members) >= min_detections:
                hazards.append(_summarize(label, members))
    hazards.sort(key=lambda hazard: (hazard.label, hazard.first_seen_seconds, hazard.latitude))
    return tuple(hazards)


def _candidate_pairs(
    items: Sequence[GeoDetection], radius_m: float
) -> Iterable[tuple[int, int]]:
    """Yield each index pair ``i < j`` that could lie within ``radius_m``, once.

    Points go into a latitude/longitude grid whose cells are at least as large
    as the largest coordinate difference two points within ``radius_m`` can
    have, so every true neighbor is in the same or an adjacent cell. The bounds
    come from the haversine formula itself (same earth radius), so the grid
    never drops a pair that :func:`haversine_distance_m` would accept:

    * ``|dlat| <= radius_m / R`` (in radians);
    * ``sin(|dlon| / 2) <= sin(radius_m / 2R) / cos(max |lat|)``.

    Columns wrap at the antimeridian. Near the poles the longitude bound stops
    being useful and the grid degrades to latitude bands, which is still exact.
    """

    # The small margin keeps pairs at exactly radius_m safe from float rounding.
    lat_window = math.degrees(radius_m / EARTH_RADIUS_M) * (1 + 1e-9)
    max_abs_lat = min(90.0, max(abs(item.latitude) for item in items))
    min_cos = math.cos(math.radians(max_abs_lat))
    ratio = math.sin(radius_m / (2 * EARTH_RADIUS_M)) / min_cos if min_cos > 0 else math.inf
    lon_window = math.degrees(2 * math.asin(ratio)) * (1 + 1e-9) if ratio < 1 else 360.0
    # Whole number of equal columns around the globe, each at least lon_window wide,
    # so neighbors across the antimeridian are always one column apart.
    columns = max(1, math.floor(360.0 / lon_window))
    column_width = 360.0 / columns

    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        row = math.floor(item.latitude / lat_window)
        column = math.floor((item.longitude + 180.0) / column_width) % columns
        grid[(row, column)].append(index)

    for (row, column), members in grid.items():
        neighbor_columns = {(column + offset) % columns for offset in (-1, 0, 1)}
        for neighbor_row in (row - 1, row, row + 1):
            for neighbor_column in neighbor_columns:
                others = grid.get((neighbor_row, neighbor_column))
                if not others:
                    continue
                # Each unordered cell pair is visited from both sides; i < j keeps one.
                for i in members:
                    for j in others:
                        if i < j:
                            yield i, j


def _summarize(label: str, members: list[GeoDetection]) -> RoadHazard:
    confidences = [item.detection.confidence for item in members]
    total = sum(confidences)
    weights = (
        [value / total for value in confidences]
        if total > 0
        else [1 / len(members)] * len(members)
    )
    frame_ids = {item.detection.frame_id for item in members if item.detection.frame_id}
    unnamed = sum(1 for item in members if not item.detection.frame_id)
    times = [item.detection.timestamp_seconds for item in members]
    angles = [math.radians(item.longitude) for item in members]
    east = sum(w * math.sin(angle) for w, angle in zip(weights, angles))
    north = sum(w * math.cos(angle) for w, angle in zip(weights, angles))
    return RoadHazard(
        label=label,
        latitude=sum(w * item.latitude for w, item in zip(weights, members)),
        longitude=math.degrees(math.atan2(east, north)),
        detections=len(members),
        frames=len(frame_ids) + unnamed,
        max_confidence=max(confidences),
        mean_confidence=total / len(members),
        first_seen_seconds=min(times),
        last_seen_seconds=max(times),
    )


def hazard_route_counts(
    hazards: Iterable[RoadHazard],
    *,
    pothole_labels: Iterable[str] = DEFAULT_POTHOLE_LABELS,
) -> tuple[int, int]:
    """Return ``(potholes, other_hazards)`` for :class:`opentrace_ml.RouteSignals`.

    RDD2022 uses ``D40`` for potholes; cracks (``D00``, ``D10``, ``D20``) count
    as other hazards. Each clustered hazard counts once, however many frames saw it.
    """

    potholes_set = frozenset(pothole_labels)
    potholes = other = 0
    for hazard in hazards:
        if hazard.label in potholes_set:
            potholes += 1
        else:
            other += 1
    return potholes, other


def hazards_to_geojson(hazards: Sequence[RoadHazard]) -> dict[str, object]:
    """Export clustered hazards as a GeoJSON FeatureCollection of points."""

    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    key: value
                    for key, value in hazard.as_dict().items()
                    if key not in ("latitude", "longitude")
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [hazard.longitude, hazard.latitude],
                },
            }
            for hazard in hazards
        ],
    }
