"""Read raw OpenStreetMap extracts, including turn-restriction relations.

``.osm`` and ``.osm.gz`` need no extra package. ``.osm.pbf``, the format Geofabrik
publishes, needs ``pip install 'opentrace-ml[fieldkit]'`` (pyosmium).

Unlike :meth:`RestrictedNetwork.from_osmnx`, this keeps restriction relations, gates,
entrances and simple ``*:conditional`` times. What it cannot read is counted and
leaves the road *unknown*.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from defusedxml.ElementTree import iterparse

from ..lastmile._geometry import LatLon, distance_m
from ..lastmile.contracts import Access, VehicleClass
from ..lastmile.network import RestrictionKind
from ..world import country as country_facts
from .builder import (
    ALL_VEHICLES,
    MOTOR_VEHICLES,
    AccessRule,
    Attribute,
    RoadRecord,
    TurnRecord,
    default_access,
)
from .conditional import parse_conditional
from .layers import Building, Gate, MapArea, Wall
from .regions import GeoBox

_FOOT, _BIKE, _CAR = VehicleClass.PEDESTRIAN, VehicleClass.MOTORCYCLE, VehicleClass.CAR
#: Least to most specific, so a later key overrides an earlier one.
_ACCESS_KEYS: tuple[tuple[str, frozenset[VehicleClass]], ...] = (
    ("access", ALL_VEHICLES),
    ("vehicle", MOTOR_VEHICLES),
    ("motor_vehicle", MOTOR_VEHICLES),
    ("motorcar", frozenset({_CAR})),
    ("motorcycle", frozenset({_BIKE})),
    ("foot", frozenset({_FOOT})),
)
_VALUES = {
    "yes": Access.ALLOWED, "designated": Access.ALLOWED, "permissive": Access.ALLOWED,
    "official": Access.ALLOWED, "no": Access.PROHIBITED,
}
ROAD_CLASSES = frozenset(
    {
        "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
        "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential",
        "living_street", "service", "road", "track", "pedestrian", "footway", "path", "steps",
        "cycleway", "bridleway", "corridor",
    }
)
_GATES = {"gate", "lift_gate", "swing_gate", "sliding_gate", "bollard", "entrance"}
_WALLS = {"wall", "fence", "city_wall", "retaining_wall", "hedge"}
_AREAS = {"residential", "commercial", "industrial", "retail"}
_CAMPUSES = {"school", "college", "university", "hospital"}


@dataclass(frozen=True, slots=True)
class OsmNode:
    latitude: float
    longitude: float
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OsmWay:
    nodes: tuple[int, ...]
    tags: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OsmRelation:
    #: ``(type, ref, role)``
    members: tuple[tuple[str, int, str], ...]
    tags: Mapping[str, str]


@dataclass(slots=True)
class OsmExtract:
    nodes: dict[int, OsmNode] = field(default_factory=dict)
    ways: dict[int, OsmWay] = field(default_factory=dict)
    relations: dict[int, OsmRelation] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MappedEntrance:
    """A tagged door of a building."""

    entrance_id: str
    latitude: float
    longitude: float
    kind: str
    building_id: str | None
    house_number: str | None = None


_OTHER_NAMES = ("name:en", "short_name", "alt_name", "official_name", "old_name")


@dataclass(frozen=True, slots=True)
class OsmLayers:
    roads: tuple[RoadRecord, ...]
    turns: tuple[TurnRecord, ...]
    gates: tuple[Gate, ...]
    walls: tuple[Wall, ...]
    buildings: tuple[Building, ...]
    areas: tuple[MapArea, ...]
    entrances: tuple[MappedEntrance, ...]
    #: House numbers by building ID, where mapped.
    house_numbers: Mapping[str, str]
    report: Mapping[str, int]
    #: Names by building ID, where mapped.
    building_names: Mapping[str, str] = field(default_factory=dict)
    other_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def read_osm(path: Path, *, box: GeoBox | None = None) -> OsmExtract:
    """Load an extract. With ``box``, keep roads and features that touch it."""
    if path.name.endswith(".pbf"):
        return _read_pbf(path, box)
    opener = gzip.open if path.name.endswith(".gz") else open
    extract = OsmExtract()
    with opener(path, "rb") as stream:
        for _, element in iterparse(stream, events=("end",)):
            if element.tag not in ("node", "way", "relation"):
                continue
            tags = {t.get("k"): t.get("v") for t in element.findall("tag")}
            key = int(element.get("id"))
            if element.get("action") == "delete" or element.get("visible") == "false":
                pass
            elif element.tag == "node":
                extract.nodes[key] = OsmNode(
                    float(element.get("lat")), float(element.get("lon")), tags
                )
            elif element.tag == "way":
                extract.ways[key] = OsmWay(
                    tuple(int(n.get("ref")) for n in element.findall("nd")), tags
                )
            else:
                extract.relations[key] = OsmRelation(
                    tuple(
                        (m.get("type"), int(m.get("ref")), m.get("role") or "")
                        for m in element.findall("member")
                    ),
                    tags,
                )
            element.clear()
    return extract if box is None else _clip(extract, box)


def _relevant(tags: Mapping[str, str]) -> bool:
    return any(k in tags for k in ("highway", "building", "barrier", "landuse", "amenity"))


def _clip(extract: OsmExtract, box: GeoBox) -> OsmExtract:
    ways = {
        key: way for key, way in extract.ways.items()
        if any(
            n in extract.nodes
            and box.contains(extract.nodes[n].latitude, extract.nodes[n].longitude)
            for n in way.nodes
        )
    }
    used = {n for way in ways.values() for n in way.nodes}
    nodes = {
        key: node for key, node in extract.nodes.items()
        if key in used or (node.tags and box.contains(node.latitude, node.longitude))
    }
    relations = {
        key: item for key, item in extract.relations.items()
        if any(kind == "way" and ref in ways for kind, ref, _ in item.members)
    }
    return OsmExtract(nodes, ways, relations)


def _read_pbf(path: Path, box: GeoBox | None) -> OsmExtract:
    """Three passes keep memory near the size of the box, not of the file."""
    try:
        import osmium
    except ImportError:
        raise ImportError(
            "Reading .osm.pbf needs pyosmium: pip install 'opentrace-ml[fieldkit]'"
        ) from None
    extract = OsmExtract()

    def objects(kind: Any) -> Iterator[Any]:
        return iter(osmium.FileProcessor(str(path), kind))

    inside: set[int] | None = None
    if box is not None:
        inside = {
            n.id for n in objects(osmium.osm.NODE)
            if box.contains(n.location.lat, n.location.lon)
        }
    for way in objects(osmium.osm.WAY):
        tags = dict(way.tags)
        refs = tuple(n.ref for n in way.nodes)
        if _relevant(tags) and (inside is None or any(r in inside for r in refs)):
            extract.ways[way.id] = OsmWay(refs, tags)
    used = {n for way in extract.ways.values() for n in way.nodes}
    for node in objects(osmium.osm.NODE):
        tagged = len(node.tags) > 0 and (inside is None or node.id in inside)
        if node.id in used or tagged:
            extract.nodes[node.id] = OsmNode(
                node.location.lat, node.location.lon, dict(node.tags) if tagged else {}
            )
    for item in objects(osmium.osm.RELATION):
        if item.tags.get("type") not in ("restriction", "multipolygon"):
            continue
        members = tuple(
            ({"n": "node", "w": "way", "r": "relation"}[m.type], m.ref, m.role)
            for m in item.members
        )
        if any(kind == "way" and ref in extract.ways for kind, ref, _ in members):
            extract.relations[item.id] = OsmRelation(members, dict(item.tags))
    return extract


def gate_access(tags: Mapping[str, str]) -> dict[VehicleClass, Access]:
    """Permission of a gate from its tags. A gate without tags stays unknown."""
    access: dict[VehicleClass, Access] = {}
    for key, vehicles in _ACCESS_KEYS:
        if key in tags:
            for vehicle in vehicles:
                access[vehicle] = _VALUES.get(tags[key], Access.UNKNOWN)
    if tags.get("barrier") == "bollard":
        access.setdefault(_FOOT, Access.ALLOWED)
        access.setdefault(_CAR, Access.PROHIBITED)
    return {v: access.get(v, Access.UNKNOWN) for v in VehicleClass}


def way_rules(
    tags: Mapping[str, str], report: Counter[str] | None = None, country: str | None = None
) -> list[AccessRule]:
    """Access and direction rules of a road way, least specific first."""
    report = Counter() if report is None else report
    rules = []
    current = default_access(tags.get("highway", "road"), country)
    for key, vehicles in _ACCESS_KEYS:
        if key in tags:
            value = _VALUES.get(tags[key], Access.UNKNOWN)
            rules.append(AccessRule(value, vehicles))
            current.update(dict.fromkeys(vehicles, value))
        timed = tags.get(f"{key}:conditional")
        if timed is not None:
            for vehicle in sorted(vehicles):
                parsed = parse_conditional(timed, current[vehicle])
                one = frozenset({vehicle})
                if parsed is None:
                    report["conditions_not_read"] += 1
                    rules.append(AccessRule(Access.UNKNOWN, one, unsupported=f"{key}:conditional"))
                else:
                    standing, closed = parsed
                    rules.append(AccessRule(standing, one, closed=tuple(closed or ())))
    for key in tags:
        if key in ("maxweight", "maxheight", "maxwidth", "oneway:conditional") or (
            key.endswith(":conditional") and key.partition(":")[0] in ("maxwidth", "maxheight")
        ):
            report["conditions_not_read"] += 1
            rules.append(AccessRule(Access.UNKNOWN, MOTOR_VEHICLES, unsupported=key))
    one_way = tags.get("oneway")
    if one_way is None and (
        tags.get("junction") in ("roundabout", "circular")
        or tags.get("highway") in ("motorway", "motorway_link")
    ):
        one_way = "yes"
    if one_way in ("yes", "true", "1", "-1", "reverse"):
        against = one_way in ("-1", "reverse")
        bikes_exempt = tags.get("oneway:motorcycle") == "no"
        vehicles = frozenset({_CAR}) if bikes_exempt else MOTOR_VEHICLES
        rules.append(AccessRule(Access.PROHIBITED, vehicles, forward=against, backward=not against))
    elif one_way in ("reversible", "alternating"):
        rules.append(AccessRule(Access.UNKNOWN, MOTOR_VEHICLES, unsupported="oneway"))
    return rules


def _number(text: str | None) -> float | None:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*m?\s*", text or "")
    return float(match.group(1)) if match else None


def _restrictions(extract: OsmExtract, roads: set[int], report: Counter[str]) -> Iterator[TurnRecord]:
    """Relations of type ``restriction``: ``no_*`` and ``only_*``, via node or ways."""
    vehicle_keys = {"motorcycle": {_BIKE}, "motorcar": {_CAR}, "motor_vehicle": MOTOR_VEHICLES}
    for key, relation in sorted(extract.relations.items()):
        tags = relation.tags
        if tags.get("type") != "restriction":
            continue
        report["restriction_relations"] += 1
        found: list[tuple[str, str, AbstractSet[VehicleClass] | None]] = []
        if "restriction" in tags:
            found.append(("restriction", tags["restriction"], None))
        found += [
            (f"restriction:{name}", tags[f"restriction:{name}"], vehicles)
            for name, vehicles in vehicle_keys.items() if f"restriction:{name}" in tags
        ]
        if not found:
            report["restrictions_not_read"] += 1  # Conditional or lorry-only.
            continue
        sides = {
            role: [(kind, ref) for kind, ref, r in relation.members if r == role]
            for role in ("from", "via", "to")
        }
        ways = [ref for role in ("from", "to") for kind, ref in sides[role] if kind == "way"]
        if len(sides["from"]) != 1 or not sides["via"] or len(sides["to"]) != 1 or len(ways) != 2:
            report["restrictions_not_read"] += 1
            continue
        steps = _steps(extract, sides["from"][0][1], sides["via"], sides["to"][0][1])
        involved = {sides["from"][0][1], *(int(s[1][1:]) for s in steps or ())}
        if steps is None or not involved <= roads:
            report["restrictions_not_read"] += 1
            continue
        exempt = {
            v for name in tags.get("except", "").split(";")
            for v in {"motorcycle": {_BIKE}, "motorcar": {_CAR}}.get(name.strip(), ())
        }
        for name, value, vehicles in found:
            kind = value.partition("_")[0]
            if kind not in ("no", "only"):
                report["restrictions_not_read"] += 1
                continue
            bound = frozenset(vehicles or MOTOR_VEHICLES) - exempt
            if bound:
                yield TurnRecord(
                    f"r{key}:{name}", RestrictionKind(kind), f"w{sides['from'][0][1]}",
                    tuple(steps), bound,
                )


def _steps(
    extract: OsmExtract, start: int, via: Sequence[tuple[str, int]], end: int
) -> list[tuple[str, str]] | None:
    """Chain ``from`` → via → ``to`` as (node reached, next way) pairs."""
    if via[0][0] == "node":
        return [(f"n{via[0][1]}", f"w{end}")] if len(via) == 1 else None
    chain = [ref for kind, ref in via if kind == "way"]
    if len(chain) != len(via) or not {start, end, *chain} <= extract.ways.keys():
        return None
    steps, here = [], start
    entered: int | None = None
    for following in (*chain, end):
        left, right = extract.ways[here].nodes, extract.ways[following].nodes
        shared = {left[0], left[-1]} & {right[0], right[-1]} - {entered}
        if len(shared) != 1:
            return None
        entered = shared.pop()
        steps.append((f"n{entered}", f"w{following}"))
        here = following
    return steps


def to_layers(extract: OsmExtract, country: str | None = None) -> OsmLayers:
    """Convert an extract into the records :func:`build_network` and the pin checks use."""
    report: Counter[str] = Counter()
    roads = {
        key: way for key, way in extract.ways.items()
        if way.tags.get("highway") in ROAD_CLASSES and way.tags.get("area") != "yes"
        and len([n for n in way.nodes if n in extract.nodes]) >= 2
    }
    uses = Counter(n for way in roads.values() for n in way.nodes)
    records = []
    for key, way in sorted(roads.items()):
        line: list[LatLon] = []
        kept: list[int] = []
        for ref in way.nodes:
            node = extract.nodes.get(ref)
            if node is not None and (not kept or kept[-1] != ref):
                kept.append(ref)
                line.append((node.latitude, node.longitude))
        lengths = [0.0]
        for a, b in pairwise(line):
            lengths.append(lengths[-1] + distance_m(a, b))
        if len(kept) < 2 or lengths[-1] == 0:
            continue
        last = len(kept) - 1
        nodes = tuple(
            (f"n{ref}", 0.0 if i == 0 else 1.0 if i == last else min(1.0, lengths[i] / lengths[-1]))
            for i, ref in enumerate(kept) if i in (0, last) or uses[ref] > 1
        )
        tags = way.tags
        structure = [
            Attribute(kind) for kind in ("bridge", "tunnel") if tags.get(kind, "no") != "no"
        ]
        try:
            level = int(tags.get("layer", "0"))
        except ValueError:
            level = 0
        if level == 0 and tags.get("bridge", "no") != "no":
            level = 1
        width = _number(tags.get("width"))
        records.append(
            RoadRecord(
                f"w{key}", tuple(line), nodes, tags["highway"], f"OpenStreetMap:w{key}",
                "OpenStreetMap", name=tags.get("name"), rules=tuple(way_rules(tags, report, country)),
                levels=(Attribute(level),) if level else (), structures=tuple(structure[:1]),
                surfaces=(Attribute(tags["surface"]),) if "surface" in tags else (),
                widths=(Attribute(width),) if width else (),
            )
        )
    gates = [
        Gate(f"gate:n{key}", n.latitude, n.longitude, kind=n.tags["barrier"],
             access=gate_access(n.tags), name=n.tags.get("name"))
        for key, n in sorted(extract.nodes.items()) if n.tags.get("barrier") in _GATES
    ]
    buildings, areas, walls, numbers, names, others = [], [], [], {}, {}, {}
    doors: dict[int, str] = {}
    for key, way in sorted(extract.ways.items()):
        ring = [
            (extract.nodes[n].latitude, extract.nodes[n].longitude)
            for n in way.nodes if n in extract.nodes
        ]
        closed = len(way.nodes) >= 4 and way.nodes[0] == way.nodes[-1] and len(ring) == len(way.nodes)
        tags = way.tags
        if tags.get("building", "no") != "no" and closed:
            building_id = f"w{key}"
            buildings.append(Building(building_id, tuple(ring[:-1]), "OpenStreetMap"))
            doors.update(dict.fromkeys(way.nodes, building_id))
            if "addr:housenumber" in tags:
                numbers[building_id] = tags["addr:housenumber"]
            if "name" in tags:
                names[building_id] = tags["name"]
                more = [tags.get(k) for k in _OTHER_NAMES]
                if country is not None:
                    more += [tags.get(f"name:{x}") for x in country_facts(country).languages]
                extra = tuple(v for v in dict.fromkeys(more) if v and v != tags["name"])
                if extra:
                    others[building_id] = extra
        elif tags.get("barrier") in _WALLS and len(ring) >= 2:
            walls.append(Wall(f"wall:w{key}", tuple(ring)))
        elif closed and (tags.get("landuse") in _AREAS or tags.get("amenity") in _CAMPUSES):
            kind = tags["landuse"] if tags.get("landuse") in _AREAS else tags["amenity"]
            areas.append(MapArea(f"area:w{key}", kind, tuple(ring[:-1]), tags.get("name")))
    entrances = [
        MappedEntrance(f"door:n{key}", n.latitude, n.longitude, n.tags["entrance"],
                       doors.get(key), n.tags.get("addr:housenumber"))
        for key, n in sorted(extract.nodes.items())
        if n.tags.get("entrance", "no") != "no"
    ]
    turns = tuple(_restrictions(extract, {int(r.record_id[1:]) for r in records}, report))
    report["doors"] = len(entrances)
    report["multipolygon_buildings_skipped"] = sum(
        r.tags.get("type") == "multipolygon" and "building" in r.tags
        for r in extract.relations.values()
    )
    return OsmLayers(
        tuple(records), turns, tuple(gates), tuple(walls), tuple(buildings), tuple(areas),
        tuple(entrances), numbers, dict(report), names, others,
    )
