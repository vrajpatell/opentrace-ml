"""Google Open Buildings v3: stream one tile and keep one city.

Files are named after S2 cells. They are read as a stream, so memory stays small
whatever the tile size. Detected outlines carry a confidence score and nothing
about use, names, addresses or doors.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ._http import open_url
from .regions import GeoBox

BUCKET = "https://storage.googleapis.com/open-buildings-data/"
TILE_LEVEL = 6
_PATH = "v3/polygons_s2_level_6_gzip_no_header/{token}_buildings.csv.gz"
#: Columns of the header-less level-6 files, in order.
COLUMNS = (
    "latitude", "longitude", "area_in_meters", "confidence", "geometry", "full_plus_code",
)

# Hilbert curve orientation tables of the S2 cell hierarchy.
_POSITION = ((0, 1, 3, 2), (0, 3, 1, 2), (2, 3, 1, 0), (2, 1, 3, 0))
_ORIENTATION = (1, 0, 0, 3)


def s2_token(latitude: float, longitude: float, level: int = TILE_LEVEL) -> str:
    """Token of the S2 cell at ``level`` that contains a point."""
    if not 0 <= level <= 30:
        raise ValueError("level must be between 0 and 30")
    lat, lon = math.radians(latitude), math.radians(longitude)
    point = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    axis = max(range(3), key=lambda i: abs(point[i]))
    face = axis if point[axis] > 0 else axis + 3
    x, y, z = point
    u, v = {
        0: (y / x, z / x), 1: (-x / y, z / y), 2: (-x / z, -y / z),
        3: (z / x, y / x), 4: (z / y, -x / y), 5: (-y / z, -x / z),
    }[face]

    def leaf(value: float) -> int:
        s = (
            0.5 * math.sqrt(1 + 3 * value) if value >= 0
            else 1 - 0.5 * math.sqrt(1 - 3 * value)
        )
        return max(0, min((1 << 30) - 1, math.floor(s * (1 << 30))))

    i, j = leaf(u), leaf(v)
    orientation, position = face & 1, 0
    for depth in range(level):
        shift = 29 - depth
        quadrant = ((i >> shift) & 1) << 1 | ((j >> shift) & 1)
        # The table maps (i, j) quadrants to their place along the curve.
        place = _POSITION[orientation][quadrant]
        position = position << 2 | place
        orientation ^= _ORIENTATION[place]
    cell = (face << 61) | (position << (61 - 2 * level)) | (1 << (60 - 2 * level))
    return f"{cell:016x}".rstrip("0")


def tile_tokens(box: GeoBox) -> list[str]:
    """Tiles touching ``box``. Level-6 cells are over 100 km wide, so a 10 km sample is safe."""
    rows = max(2, math.ceil((box.north - box.south) / 0.1) + 1)
    columns = max(2, math.ceil((box.east - box.west) / 0.1) + 1)
    return sorted(
        {
            s2_token(
                box.south + (box.north - box.south) * r / (rows - 1),
                box.west + (box.east - box.west) * c / (columns - 1),
            )
            for r in range(rows)
            for c in range(columns)
        }
    )


def tile_url(token: str) -> str:
    return BUCKET + _PATH.format(token=token)


@dataclass(frozen=True, slots=True)
class DetectedBuilding:
    """One outline as (longitude, latitude) rings; the first ring is the exterior."""

    plus_code: str
    confidence: float
    area_m2: float
    rings: tuple[tuple[tuple[float, float], ...], ...]


def parse_wkt_polygons(text: str) -> list[tuple[tuple[tuple[float, float], ...], ...]]:
    """Read POLYGON or MULTIPOLYGON text into one entry per polygon."""
    kind, _, body = text.strip().partition("(")
    kind = kind.strip().upper()
    if kind == "POLYGON":
        parts = [body[: body.rindex(")")]]
    elif kind == "MULTIPOLYGON":
        parts = [p.strip(" (") + ")" for p in body.split(")),")]
        parts = [p.replace(")))", ")") for p in parts]
    else:
        raise ValueError("Expected POLYGON or MULTIPOLYGON text")
    polygons = []
    for part in parts:
        rings = []
        for ring in part.split(")"):
            ring = ring.strip(" ,(")
            if not ring:
                continue
            points = tuple(
                (float(lon), float(lat)) for lon, lat in (p.split()[:2] for p in ring.split(","))
            )
            if len(points) < 4 or points[0] != points[-1]:
                raise ValueError("A polygon ring must be closed")
            rings.append(points)
        if not rings:
            raise ValueError("A polygon needs an exterior ring")
        polygons.append(tuple(rings))
    return polygons


def read_rows(lines: Iterator[str], box: GeoBox) -> Iterator[DetectedBuilding]:
    """Buildings whose centre lies in ``box``, from CSV lines without a header."""
    for row in csv.reader(lines):
        latitude, longitude, area, confidence, geometry, plus_code = row
        if not box.contains(float(latitude), float(longitude)):
            continue
        for number, rings in enumerate(parse_wkt_polygons(geometry)):
            suffix = f"#{number}" if number else ""
            yield DetectedBuilding(plus_code + suffix, float(confidence), float(area), rings)


def stream_tile(token: str, box: GeoBox) -> Iterator[DetectedBuilding]:
    """Download one tile and yield only the buildings inside ``box``."""
    with (
        open_url(tile_url(token), timeout_s=120) as response,
        gzip.GzipFile(fileobj=response) as raw,
        io.TextIOWrapper(raw, encoding="utf-8", newline="") as text,
    ):
        yield from read_rows(iter(text), box)


def save_detections(items: Iterable[DetectedBuilding], path: Path) -> int:
    """Cache a clipped tile as gzip JSON lines, sorted so the bytes are repeatable."""
    rows = sorted(items, key=lambda b: (b.plus_code, b.rings))
    with path.open("wb") as file, gzip.GzipFile(
        fileobj=file, mode="wb", mtime=0, filename=""
    ) as stream:
        for b in rows:
            line = [b.plus_code, b.confidence, b.area_m2, b.rings]
            stream.write(json.dumps(line, separators=(",", ":")).encode() + b"\n")
    return len(rows)


def load_detections(path: Path) -> Iterator[DetectedBuilding]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            code, confidence, area, rings = json.loads(line)
            yield DetectedBuilding(
                code, confidence, area, tuple(tuple(map(tuple, r)) for r in rings)
            )
