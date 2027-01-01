"""Translate Overture extracts into fieldkit records. No network access."""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..lastmile._geometry import LatLon
from ..lastmile.contracts import Access, VehicleClass
from ..lastmile.network import RestrictionKind
from .builder import ALL_VEHICLES, MOTOR_VEHICLES, AccessRule, Attribute, RoadRecord, TurnRecord
from .conditional import parse_windows
from .layers import Building, Gate, MapArea, MapPlace, Wall
from .osm import gate_access

_MODES: dict[str, frozenset[VehicleClass]] = {
    "vehicle": MOTOR_VEHICLES,
    "motor_vehicle": MOTOR_VEHICLES,
    "car": frozenset({VehicleClass.CAR}),
    "motorcycle": frozenset({VehicleClass.MOTORCYCLE}),
    "foot": frozenset({VehicleClass.PEDESTRIAN}),
}
#: Categories that describe a public landmark rather than somebody's home or office.
LANDMARK_CATEGORIES = frozenset(
    {
        "hindu_temple", "buddhist_temple", "sikh_temple", "jain_temple", "shinto_shrine", "temple",
        "synagogue", "mosque", "church", "church_cathedral", "religious_organization", "hospital",
        "school", "elementary_school", "high_school", "college_university", "park",
        "shopping_mall", "shopping_center", "department_store", "train_station", "metro_station",
        "bus_station", "airport", "movie_theater", "cinema", "theatre", "museum", "art_museum",
        "library", "stadium_arena", "monument", "landmark_and_historical_building", "gas_station",
        "police_department", "fire_department", "post_office", "town_hall", "embassy",
        "restaurant", "cafe", "coffee_shop", "bakery", "hotel", "supermarket", "pharmacy",
    }
)


def is_landmark(category: str | None) -> bool:
    """Public landmarks and every kind of restaurant, whatever its cuisine."""
    return category is not None and (
        category in LANDMARK_CATEGORIES or category.endswith("_restaurant")
    )


def read_wkb(data: bytes) -> tuple[str, list]:
    """Decode the WKB types Overture uses; coordinates come back as (lat, lon)."""

    def read(offset: int) -> tuple[str, list, int]:
        order = "<" if data[offset] == 1 else ">"
        code = struct.unpack_from(order + "I", data, offset + 1)[0]
        offset += 5
        kind, extra = code % 1000, {0: 0, 1: 1, 2: 1, 3: 2}[code // 1000]
        size = 2 + extra

        def points(count: int, at: int) -> list[LatLon]:
            values = struct.unpack_from(f"{order}{count * size}d", data, at)
            return [(values[i + 1], values[i]) for i in range(0, len(values), size)]

        if kind == 1:
            return "Point", points(1, offset), offset + 8 * size
        count = struct.unpack_from(order + "I", data, offset)[0]
        offset += 4
        if kind == 2:
            return "LineString", points(count, offset), offset + 8 * size * count
        if kind == 3:
            rings = []
            for _ in range(count):
                length = struct.unpack_from(order + "I", data, offset)[0]
                rings.append(points(length, offset + 4))
                offset += 4 + 8 * size * length
            return "Polygon", rings, offset
        if kind in (4, 5, 6):
            parts = []
            for _ in range(count):
                _, part, offset = read(offset)
                parts.append(part)
            return {4: "MultiPoint", 5: "MultiLineString", 6: "MultiPolygon"}[kind], parts, offset
        raise ValueError("Unsupported geometry type")

    try:
        kind, value, _ = read(0)
    except (IndexError, KeyError, struct.error) as error:
        raise ValueError("Malformed geometry") from error
    return kind, value


def _rows(path: Path, columns: Sequence[str]) -> Iterable[dict]:
    from pyarrow import parquet

    file = parquet.ParquetFile(path)
    for batch in file.iter_batches(batch_size=4096, columns=list(columns)):
        yield from batch.to_pylist()


def _span(item: Mapping) -> tuple[float, float]:
    between = item.get("between")
    if not between:
        return 0.0, 1.0
    start, stop = between
    return float(start or 0.0), 1.0 if stop is None else float(stop)


def access_rule(item: Mapping) -> AccessRule | None:
    """Translate one ``access_restrictions`` entry; ``None`` when it does not concern us."""
    when = item.get("when") or {}
    start, stop = _span(item)
    heading = when.get("heading")
    forward, backward = heading != "backward", heading != "forward"
    vehicles = ALL_VEHICLES
    if when.get("mode"):
        vehicles = frozenset(v for m in when["mode"] for v in _MODES.get(m, ()))
        if not vehicles:
            return None  # Bicycles, buses, lorries.
    common: dict[str, Any] = {
        "vehicles": vehicles, "forward": forward, "backward": backward, "start": start, "stop": stop,
    }
    if when.get("vehicle"):
        return AccessRule(Access.UNKNOWN, unsupported="vehicle_dimension", **common)
    denied = item["access_type"] == "denied"
    if when.get("using") or when.get("recognized"):
        # Private, destination-only and customer roads need a permission no map shows.
        return AccessRule(Access.UNKNOWN, **common)
    if when.get("during"):
        closed = parse_windows(when["during"]) if denied else None
        if closed is None:
            return AccessRule(Access.UNKNOWN, unsupported="time_condition", **common)
        return AccessRule(Access.ALLOWED, closed=tuple(closed), **common)
    return AccessRule(Access.PROHIBITED if denied else Access.ALLOWED, **common)


def _source(row: Mapping) -> tuple[str, str]:
    """Dataset name and upstream record without its version suffix."""
    first = (row.get("sources") or [{}])[0]
    return first.get("dataset") or "Overture", (first.get("record_id") or row["id"]).split("@")[0]


def read_roads(path: Path) -> tuple[list[RoadRecord], list[TurnRecord]]:
    """Road segments and their prohibited transitions."""
    columns = (
        "id", "subtype", "class", "subclass", "names", "connectors", "access_restrictions",
        "level_rules", "road_flags", "road_surface", "width_rules", "prohibited_transitions",
        "sources", "geometry",
    )
    records, turns = [], []
    for row in _rows(path, columns):
        if row["subtype"] != "road":
            continue
        kind, line = read_wkb(row["geometry"])
        if kind != "LineString":
            continue
        nodes = sorted({(c["connector_id"], float(c["at"])) for c in row["connectors"]},
                       key=lambda c: c[1])
        if not nodes or nodes[0][1] > 1e-9:
            nodes.insert(0, (f"{row['id']}@start", 0.0))
        if nodes[-1][1] < 1 - 1e-9:
            nodes.append((f"{row['id']}@end", 1.0))
        nodes[0], nodes[-1] = (nodes[0][0], 0.0), (nodes[-1][0], 1.0)
        dataset, way = _source(row)
        structures = [
            Attribute("bridge" if "is_bridge" in f["values"] else "tunnel", *_span(f))
            for f in row["road_flags"] or ()
            if {"is_bridge", "is_tunnel"} & set(f["values"] or ())
        ]
        road_class = row["class"] or "unknown"
        if row["subclass"] == "link" and road_class in ("motorway", "trunk"):
            road_class += "_link"
        records.append(
            RoadRecord(
                row["id"], tuple(line), tuple(nodes), road_class, f"{dataset}:{way}", dataset,
                name=(row["names"] or {}).get("primary"),
                rules=tuple(
                    r for r in map(access_rule, row["access_restrictions"] or ()) if r is not None
                ),
                levels=tuple(Attribute(v["value"], *_span(v)) for v in row["level_rules"] or ()),
                structures=tuple(structures),
                surfaces=tuple(Attribute(v["value"], *_span(v)) for v in row["road_surface"] or ()),
                widths=tuple(Attribute(v["value"], *_span(v)) for v in row["width_rules"] or ()),
            )
        )
        for number, item in enumerate(row["prohibited_transitions"] or ()):
            when = item.get("when") or {}
            timed = when.get("during") or when.get("using") or when.get("recognized")
            vehicles = None
            if when.get("mode"):
                vehicles = frozenset(v for m in when["mode"] for v in _MODES.get(m, ()))
            if timed or when.get("vehicle") or vehicles == frozenset() or not item["sequence"]:
                continue
            turns.append(
                TurnRecord(
                    f"{row['id']}:turn{number}", RestrictionKind.NO, row["id"],
                    tuple((s["connector_id"], s["segment_id"]) for s in item["sequence"]),
                    vehicles,
                    from_forward=None if not when.get("heading") else when["heading"] == "forward",
                    to_forward=(
                        None if not item.get("final_heading")
                        else item["final_heading"] == "forward"
                    ),
                )
            )
    return records, turns


def read_buildings(path: Path, datasets: frozenset[str] | None = None) -> list[Building]:
    """Building outlines, optionally from named upstream datasets only."""
    found = []
    for row in _rows(path, ("id", "sources", "geometry", "is_underground")):
        dataset, _ = _source(row)
        if row["is_underground"] or (datasets is not None and dataset not in datasets):
            continue
        kind, value = read_wkb(row["geometry"])
        parts = [value] if kind == "Polygon" else value if kind == "MultiPolygon" else []
        confidence = (row["sources"] or [{}])[0].get("confidence")
        for number, rings in enumerate(parts):
            ring = rings[0][:-1] if rings[0][0] == rings[0][-1] else rings[0]
            if len(ring) >= 3:
                suffix = f"#{number}" if number else ""
                found.append(Building(row["id"] + suffix, tuple(ring), dataset, confidence))
    return found


def read_listing_addresses(path: Path) -> list[tuple[str, str | None, LatLon]]:
    """Address line, postal code and position of open listings, and nothing else."""
    found = []
    for row in _rows(path, ("addresses", "geometry", "operating_status")):
        first = (row["addresses"] or [None])[0]
        if first and first["freeform"] and row["operating_status"] != "permanently_closed":
            position = read_wkb(row["geometry"])[1][0]
            found.append((first["freeform"], first["postcode"], position))
    return found


def read_building_names(path: Path) -> dict[str, str]:
    """Names mapped on the outlines themselves, by building ID."""
    return {
        row["id"]: row["names"]["primary"] for row in _rows(path, ("id", "names"))
        if row["names"] and row["names"]["primary"]
    }


def read_other_names(path: Path, languages: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """English, local-language, short and former names by record ID, without the main one."""
    wanted = {"en", *languages}
    found = {}
    for row in _rows(path, ("id", "names")):
        names = row["names"]
        if not names or not names["primary"]:
            continue
        others = [value for language, value in names["common"] or () if language in wanted]
        others += [rule["value"] for rule in names["rules"] or ()]
        kept = tuple(dict.fromkeys(v for v in others if v and v != names["primary"]))
        if kept:
            found[row["id"]] = kept
    return found


def read_infrastructure(path: Path) -> tuple[list[Gate], list[Wall]]:
    """Gates and lift gates with their tags, and mapped walls and fences."""
    gates, walls = [], []
    for row in _rows(path, ("id", "subtype", "class", "names", "sources", "source_tags", "geometry")):
        if row["subtype"] != "barrier":
            continue
        kind, value = read_wkb(row["geometry"])
        if row["class"] in ("gate", "lift_gate", "swing_gate", "bollard") and kind == "Point":
            tags = dict(row["source_tags"] or ())
            _, record = _source(row)
            latitude, longitude = value[0]
            gates.append(
                Gate(
                    f"gate:{record}", latitude, longitude, row["class"], gate_access(tags),
                    (row["names"] or {}).get("primary"),
                )
            )
        elif row["class"] in ("wall", "fence", "city_wall", "retaining_wall"):
            lines = [value] if kind == "LineString" else value if kind == "Polygon" else []
            walls += [
                Wall(f"wall:{row['id']}#{i}", tuple(line)) for i, line in enumerate(lines)
            ]
    return gates, walls


def read_areas(path: Path) -> list[MapArea]:
    """Residential societies, campuses and hospitals mapped as areas."""
    wanted = {"residential", "commercial", "industrial", "retail", "school", "college",
              "university", "hospital", "park"}
    found = []
    for row in _rows(path, ("id", "class", "names", "geometry")):
        kind, value = read_wkb(row["geometry"])
        if row["class"] not in wanted or kind not in ("Polygon", "MultiPolygon"):
            continue
        parts = [value] if kind == "Polygon" else value
        for number, rings in enumerate(parts):
            found.append(
                MapArea(f"area:{row['id']}#{number}", row["class"], tuple(rings[0][:-1]),
                        (row["names"] or {}).get("primary"))
            )
    return found


def read_places(path: Path, *, min_confidence: float = 0.6) -> list[MapPlace]:
    """Named public landmarks and food outlets. Phone and email stay behind."""
    found = []
    for row in _rows(path, ("id", "names", "basic_category", "taxonomy", "confidence", "geometry",
                            "operating_status")):
        category = (row["taxonomy"] or {}).get("primary") or row["basic_category"]
        name = (row["names"] or {}).get("primary")
        if (
            not name or not is_landmark(category)
            or (row["confidence"] or 0) < min_confidence
            or row["operating_status"] in ("permanently_closed", "temporarily_closed")
        ):
            continue
        latitude, longitude = read_wkb(row["geometry"])[1][0]
        found.append(
            MapPlace(f"place:{row['id']}", name, category, latitude, longitude,
                     round(row["confidence"], 3))
        )
    return found
