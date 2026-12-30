"""In-memory map layers with spatial indexes.

:class:`BuildingLayer` keeps outlines in flat arrays, because a city has hundreds
of thousands of them. Gates, compounds and places are few enough for objects.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..geo import EARTH_RADIUS_M
from ..lastmile._geometry import LatLon, distance_m, point_in_polygon, polygon_distance_m
from ..lastmile.contracts import Access, VehicleClass, coordinate, identifier

_CELL = 0.001
#: Outline vertices are stored as integers of 1e-7 degrees, about a centimetre.
_SCALE = 1e7


def _degrees(metres: float, latitude: float) -> tuple[float, float]:
    lat = math.degrees(metres / EARTH_RADIUS_M)
    return lat, lat / max(0.01, math.cos(math.radians(latitude)))


@dataclass(frozen=True, slots=True)
class Building:
    """A mapped or detected outline, (latitude, longitude), without a closing vertex."""

    building_id: str
    ring: tuple[LatLon, ...]
    source: str
    confidence: float | None = None

    def distance_m(self, latitude: float, longitude: float) -> float:
        return polygon_distance_m((latitude, longitude), self.ring)

    @property
    def centre(self) -> LatLon:
        """Area centroid; for a degenerate outline, the vertex mean."""
        lat0, lon0 = self.ring[0]
        area = lat = lon = 0.0
        for (a_lat, a_lon), (b_lat, b_lon) in pairwise([*self.ring, self.ring[0]]):
            y1, x1, y2, x2 = a_lat - lat0, a_lon - lon0, b_lat - lat0, b_lon - lon0
            cross = x1 * y2 - x2 * y1
            area += cross
            lat += (y1 + y2) * cross
            lon += (x1 + x2) * cross
        if abs(area) < 1e-16:
            count = len(self.ring)
            return sum(p[0] for p in self.ring) / count, sum(p[1] for p in self.ring) / count
        return lat0 + lat / (3 * area), lon0 + lon / (3 * area)


class BuildingLayer:
    """Many outlines in flat arrays, indexed by a uniform grid."""

    def __init__(
        self,
        ids: Sequence[str],
        starts: np.ndarray,
        vertices: np.ndarray,
        confidence: np.ndarray,
        source: np.ndarray,
        source_names: Sequence[str],
    ) -> None:
        self.ids = np.asarray(ids, dtype=str)
        self._starts = np.asarray(starts, dtype=np.int64)
        self._vertices = np.asarray(vertices, dtype=np.int32).reshape(-1, 2)
        self._confidence = np.asarray(confidence, dtype=np.float32)
        self._source = np.asarray(source, dtype=np.int16)
        self.source_names = tuple(source_names)
        count = len(self.ids)
        if (
            len(self._starts) != count + 1 or len(self._confidence) != count
            or len(self._source) != count or self._starts[0] != 0
            or self._starts[-1] != len(self._vertices) or (np.diff(self._starts) < 3).any()
        ):
            raise ValueError("Building arrays do not fit together")
        self._row = {value: i for i, value in enumerate(self.ids.tolist())}
        if len(self._row) != count:
            raise ValueError("Building IDs must be unique")
        if count:
            low = np.minimum.reduceat(self._vertices, self._starts[:-1]) / _SCALE
            high = np.maximum.reduceat(self._vertices, self._starts[:-1]) / _SCALE
        else:
            low = high = np.zeros((0, 2))
        self._low, self._high = low, high
        first = np.floor(low / _CELL).astype(np.int64)
        last = np.floor(high / _CELL).astype(np.int64)
        self._cells: dict[tuple[int, int], list[int]] = {}
        for i, (r0, c0, r1, c1) in enumerate(np.hstack([first, last]).tolist()):
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    self._cells.setdefault((r, c), []).append(i)

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, building_id: str) -> bool:
        return building_id in self._row

    @classmethod
    def build(cls, buildings: Iterable[Building]) -> BuildingLayer:
        items = sorted(buildings, key=lambda b: b.building_id)
        names = sorted({b.source for b in items})
        starts = np.cumsum([0, *(len(b.ring) for b in items)])
        flat = [p for b in items for p in b.ring]
        return cls(
            [b.building_id for b in items],
            starts,
            np.rint(np.asarray(flat, dtype=float).reshape(-1, 2) * _SCALE).astype(np.int32),
            np.array([np.nan if b.confidence is None else b.confidence for b in items]),
            np.array([names.index(b.source) for b in items]),
            names,
        )

    def _at(self, row: int) -> Building:
        ring = self._vertices[self._starts[row] : self._starts[row + 1]] / _SCALE
        confidence = float(self._confidence[row])
        return Building(
            str(self.ids[row]),
            tuple((lat, lon) for lat, lon in ring.tolist()),
            self.source_names[self._source[row]],
            None if math.isnan(confidence) else round(confidence, 4),
        )

    def get(self, building_id: str) -> Building:
        return self._at(self._row[building_id])

    def __iter__(self):
        return (self._at(row) for row in range(len(self.ids)))

    def within(self, latitude: float, longitude: float, radius_m: float) -> list[tuple[Building, float]]:
        """Buildings whose outline is at most ``radius_m`` away, nearest first."""
        coordinate(latitude, longitude)
        d_lat, d_lon = _degrees(radius_m, latitude)
        rows = range(
            math.floor((latitude - d_lat) / _CELL), math.floor((latitude + d_lat) / _CELL) + 1
        )
        columns = range(
            math.floor((longitude - d_lon) / _CELL), math.floor((longitude + d_lon) / _CELL) + 1
        )
        seen = {i for r in rows for c in columns for i in self._cells.get((r, c), ())}
        found = []
        for i in seen:
            low, high = self._low[i], self._high[i]
            if (
                low[0] > latitude + d_lat or high[0] < latitude - d_lat
                or low[1] > longitude + d_lon or high[1] < longitude - d_lon
            ):
                continue
            building = self._at(i)
            gap = building.distance_m(latitude, longitude)
            if gap <= radius_m:
                found.append((building, gap))
        return sorted(found, key=lambda item: (item[1], item[0].building_id))

    def containing(self, latitude: float, longitude: float) -> list[Building]:
        return [b for b, gap in self.within(latitude, longitude, 0.01) if gap == 0.0]

    def save(self, path: Path) -> None:
        with path.open("wb") as stream:
            np.savez_compressed(
                stream, ids=self.ids, starts=self._starts, vertices=self._vertices,
                confidence=self._confidence, source=self._source,
                source_names=np.asarray(self.source_names, dtype=str),
            )

    @classmethod
    def load(cls, path: Path) -> BuildingLayer:
        # allow_pickle stays off: a dataset file must never be able to run code.
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["ids"], data["starts"], data["vertices"], data["confidence"],
                data["source"], data["source_names"].tolist(),
            )


@dataclass(frozen=True, slots=True)
class Gate:
    """A mapped gate. ``access`` is what the tags say; a missing class is unknown.

    ``node_id`` is the network node on the public side when that is known.
    """

    gate_id: str
    latitude: float
    longitude: float
    kind: str = "gate"
    access: Mapping[VehicleClass, Access] = field(default_factory=dict)
    name: str | None = None
    compound_id: str | None = None
    #: Whether stopping beside it is verified; no open map records this.
    stopping: Access = Access.UNKNOWN

    def __post_init__(self) -> None:
        identifier(self.gate_id, "gate_id")
        coordinate(self.latitude, self.longitude)
        object.__setattr__(self, "stopping", Access(self.stopping))
        object.__setattr__(
            self, "access", {VehicleClass(k): Access(v) for k, v in dict(self.access).items()}
        )


@dataclass(frozen=True, slots=True)
class Compound:
    """Private roads joined behind the same gates, and the buildings along them.

    Derived from access tags, so it is a hypothesis about a society, not a survey.
    """

    compound_id: str
    gate_ids: tuple[str, ...]
    building_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    name: str | None = None


@dataclass(frozen=True, slots=True)
class MapPlace:
    """A named public place, used as a landmark or a pickup."""

    place_id: str
    name: str
    category: str
    latitude: float
    longitude: float
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class MapArea:
    """A mapped area such as a residential society or a campus."""

    area_id: str
    kind: str
    ring: tuple[LatLon, ...]
    name: str | None = None

    def contains(self, latitude: float, longitude: float) -> bool:
        return point_in_polygon((latitude, longitude), self.ring)


@dataclass(frozen=True, slots=True)
class Wall:
    """A mapped wall or fence line, (latitude, longitude)."""

    wall_id: str
    line: tuple[LatLon, ...]


class PointIndex:
    """Grid lookup of items by position."""

    def __init__(self, items: Iterable[tuple[str, float, float]]) -> None:
        self._where = {key: (lat, lon) for key, lat, lon in items}
        self._cells: dict[tuple[int, int], list[str]] = {}
        for key, (lat, lon) in self._where.items():
            cell = (math.floor(lat / _CELL), math.floor(lon / _CELL))
            self._cells.setdefault(cell, []).append(key)

    def within(self, latitude: float, longitude: float, radius_m: float) -> list[tuple[str, float]]:
        d_lat, d_lon = _degrees(radius_m, latitude)
        found = []
        for r in range(
            math.floor((latitude - d_lat) / _CELL), math.floor((latitude + d_lat) / _CELL) + 1
        ):
            for c in range(
                math.floor((longitude - d_lon) / _CELL), math.floor((longitude + d_lon) / _CELL) + 1
            ):
                for key in self._cells.get((r, c), ()):
                    gap = distance_m((latitude, longitude), self._where[key])
                    if gap <= radius_m:
                        found.append((key, gap))
        return sorted(found, key=lambda item: (item[1], item[0]))
