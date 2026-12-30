"""Small planar helpers on a local tangent plane; valid over a few kilometres."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from ..geo import EARTH_RADIUS_M, haversine_distance_m
from ..hmm_matching import RoadEdge
from ..models import GeoPoint

LatLon = tuple[float, float]


def distance_m(a: LatLon, b: LatLon) -> float:
    return haversine_distance_m(GeoPoint(a[0], a[1], 0), GeoPoint(b[0], b[1], 0))


def to_xy(point: LatLon, origin: LatLon) -> tuple[float, float]:
    """East and north metres of ``point`` from ``origin``."""
    scale = math.cos(math.radians(origin[0]))
    return (
        math.radians(point[1] - origin[1]) * scale * EARTH_RADIUS_M,
        math.radians(point[0] - origin[0]) * EARTH_RADIUS_M,
    )


def from_xy(x: float, y: float, origin: LatLon) -> LatLon:
    scale = math.cos(math.radians(origin[0]))
    return (
        origin[0] + math.degrees(y / EARTH_RADIUS_M),
        origin[1] + math.degrees(x / (EARTH_RADIUS_M * scale)),
    )


def point_in_polygon(point: LatLon, polygon: Sequence[LatLon]) -> bool:
    x, y = point[1], point[0]
    inside = False
    for (lat1, lon1), (lat2, lon2) in pairwise([*polygon, polygon[0]]):
        if (lat1 > y) != (lat2 > y) and x < (lon2 - lon1) * (y - lat1) / (lat2 - lat1) + lon1:
            inside = not inside
    return inside


def _segment_distance(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def polygon_distance_m(point: LatLon, polygon: Sequence[LatLon]) -> float:
    """Zero inside the polygon, otherwise distance to its boundary."""
    if point_in_polygon(point, polygon):
        return 0.0
    ring = [to_xy(vertex, point) for vertex in [*polygon, polygon[0]]]
    return min(_segment_distance((0.0, 0.0), a, b) for a, b in pairwise(ring))


def segments_cross(a: LatLon, b: LatLon, c: LatLon, d: LatLon) -> bool:
    """Whether segments ab and cd properly intersect (touching ends do not count)."""

    def side(p: LatLon, q: LatLon, r: LatLon) -> float:
        return (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1])

    return (
        side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0
    )


def _locate(edge: RoadEdge, offset_m: float) -> tuple[int, float]:
    remaining = max(0.0, min(offset_m, edge.length_m))
    parts = list(pairwise(edge.coordinates))
    for index, (start, end) in enumerate(parts):
        length = distance_m(start, end)
        if remaining <= length and length > 0:
            return index, remaining / length
        remaining -= length
    return len(parts) - 1, 1.0


def point_at(edge: RoadEdge, offset_m: float) -> LatLon:
    index, ratio = _locate(edge, offset_m)
    start, end = edge.coordinates[index], edge.coordinates[index + 1]
    return start[0] + ratio * (end[0] - start[0]), start[1] + ratio * (end[1] - start[1])


def bearing_at(edge: RoadEdge, offset_m: float) -> float:
    """Direction of travel in degrees clockwise from north."""
    index, _ = _locate(edge, offset_m)
    x, y = to_xy(edge.coordinates[index + 1], edge.coordinates[index])
    return math.degrees(math.atan2(x, y)) % 360


def slice_coordinates(edge: RoadEdge, start_m: float, end_m: float) -> list[LatLon]:
    first, last = _locate(edge, start_m), _locate(edge, end_m)
    middle = [edge.coordinates[i] for i in range(first[0] + 1, last[0] + 1)]
    return [point_at(edge, start_m), *middle, point_at(edge, end_m)]


def is_left_of(edge: RoadEdge, offset_m: float, point: LatLon) -> bool:
    """Whether ``point`` lies left of the edge's direction of travel."""
    x, y = to_xy(point, point_at(edge, offset_m))
    heading = math.radians(bearing_at(edge, offset_m))
    return math.sin(heading) * y - math.cos(heading) * x > 0


def heading_difference(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)
