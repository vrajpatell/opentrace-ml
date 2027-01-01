"""Destinations and the entrances that serve them, taken from a dataset."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from ..lastmile._geometry import LatLon, is_left_of
from ..lastmile.contracts import (
    PEDESTRIAN,
    Access,
    Code,
    Purpose,
    VehicleClass,
    VehicleProfile,
    timestamp,
)
from ..lastmile.entrances import Entrance, EntranceSource
from ..lastmile.router import EdgePoint
from .arrivals import DoorEstimate
from .dataset import Dataset
from .layers import MapPlace

BOTH = frozenset({Purpose.PICKUP, Purpose.DELIVERY})


class DestinationLevel(Code):
    BUILDING = "building"
    COMPOUND = "compound"
    AREA = "area"
    PLACE = "place"


@dataclass(frozen=True, slots=True, repr=False)
class Destination:
    """What a delivery is for. ``rings`` may hold several buildings."""

    destination_id: str
    level: DestinationLevel
    rings: tuple[tuple[LatLon, ...], ...]
    centre: LatLon
    name: str | None = None
    compound_id: str | None = None

    def __repr__(self) -> str:
        return f"Destination(level={self.level}, location=redacted)"


def find_destination(dataset: Dataset, destination_id: str) -> Destination | None:
    """Look up a building, compound, area, place or address by its dataset ID."""
    if destination_id in dataset.buildings:
        building = dataset.buildings.get(destination_id)
        return Destination(
            destination_id, DestinationLevel.BUILDING, (building.ring,), building.centre,
            name=dataset.building_names.get(destination_id),
            compound_id=dataset.compound_of.get(destination_id),
        )
    if destination_id in dataset.compound:
        compound = dataset.compound[destination_id]
        found = [dataset.buildings.get(b) for b in compound.building_ids]
        centres = [b.centre for b in found]
        centre = (
            sum(c[0] for c in centres) / len(centres), sum(c[1] for c in centres) / len(centres)
        )
        return Destination(
            destination_id, DestinationLevel.COMPOUND, tuple(b.ring for b in found), centre,
            compound.name, destination_id,
        )
    if destination_id in dataset.area:
        area = dataset.area[destination_id]
        count = len(area.ring)
        centre = (sum(p[0] for p in area.ring) / count, sum(p[1] for p in area.ring) / count)
        return Destination(
            destination_id, DestinationLevel.AREA, (area.ring,), centre, area.name,
            next((c.compound_id for c in dataset.compounds if c.name and c.name == area.name), None),
        )
    found_place = dataset.place.get(destination_id) or dataset.address.get(destination_id)
    if found_place is not None:
        here = (found_place.latitude, found_place.longitude)
        name = found_place.name if isinstance(found_place, MapPlace) else None
        near = dataset.buildings.within(*here, 12.0)
        rings = (near[0][0].ring,) if near else ()
        compound_id = dataset.compound_of.get(near[0][0].building_id) if near else None
        return Destination(
            destination_id, DestinationLevel.PLACE, rings, here, name, compound_id
        )
    return None


def serving_points(
    dataset: Dataset, position: LatLon, profile: VehicleProfile, *, radius_m: float = 30.0,
    limit: int | None = None,
) -> tuple[EdgePoint, ...]:
    """Kerbside places on usable ground-level roads; the fast form of ``approach_points``.

    A divided road counts only from the carriageway on the point's own side. When the
    dataset names no country that side is unknown, so divided roads are left out.
    """
    network, routing = dataset.network, dataset.routing
    tables = routing.tables(profile)
    found = []
    for hit in routing.locator.near(*position, radius_m):
        rule = network.rules[hit.edge_id]
        if tables.access[routing.number[hit.edge_id]] == 0 or rule.level != 0:
            continue
        if (
            rule.divided and profile.vehicle_class is not VehicleClass.PEDESTRIAN
            and is_left_of(network.edges[hit.edge_id], hit.offset_m, position)
            is not dataset.drives_on_left
        ):
            continue
        found.append(EdgePoint(hit.edge_id, hit.offset_m))
        if limit is not None and len(found) >= limit:
            break
    return tuple(found)


def _observed(dataset: Dataset) -> datetime:
    return timestamp(dataset.manifest.created_at, "created_at")


def gate_entrance(
    dataset: Dataset, gate_id: str, destination_id: str, profile: VehicleProfile
) -> Entrance | None:
    """A gate as an entrance, approached from its public side."""
    gate, network = dataset.gate[gate_id], dataset.network
    if gate.compound_id is None:
        return None
    inside = set(dataset.compound[gate.compound_id].edge_ids)
    sides = [n for n in (f"{gate_id}|a", f"{gate_id}|b") if n in network.nodes]
    if len(sides) != 2:
        return None
    crossing = _crossing(dataset, sides[0], sides[1])

    def private(node: str) -> bool:
        around = [
            e for e in (*network.outgoing(node), *_incoming(dataset, node)) if e not in crossing
        ]
        return bool(around) and all(e in inside for e in around)

    inner = [n for n in sides if private(n)]
    if len(inner) == 1:
        walk = inner[0]
    elif len(inner) == 2:
        # Private on both sides: the public road is the one that is closer to it.
        walk = max(sides, key=lambda n: _public_gap(dataset, n, inside))
    else:
        walk = sides[1]
    outer = sides[0] if walk == sides[1] else sides[1]
    entry = next(e for e in crossing if network.edges[e].start_node == outer)
    tables, number = dataset.routing.tables(profile), dataset.routing.number
    approaches = [
        EdgePoint(e, network.length_m(e)) for e in _incoming(dataset, outer)
        if e not in crossing and tables.access[number[e]] > 0
    ]
    if not approaches:
        approaches = list(serving_points(dataset, (gate.latitude, gate.longitude), profile, limit=4))
    return Entrance(
        gate_id, destination_id, gate.latitude, gate.longitude, BOTH, tuple(approaches),
        EntranceSource.MAPPED, _observed(dataset), stopping=gate.stopping, name=gate.name,
        walk_node=outer,
        entry_edge_id=entry,
    )


def _incoming(dataset: Dataset, node: str) -> list[str]:
    routing = dataset.routing
    return [routing.ids[n] for n in routing.incoming[routing.nodes[node]]]


def _crossing(dataset: Dataset, a: str, b: str) -> list[str]:
    network = dataset.network
    return [
        e for n, m in ((a, b), (b, a)) for e in network.outgoing(n)
        if network.edges[e].end_node == m and network.edges[e].length_m == 0
    ]


def _public_gap(dataset: Dataset, node: str, inside: set[str]) -> float:
    """Metres along private roads from ``node`` to the first public one."""
    network, best = dataset.network, {node: 0.0}
    queue = [(0.0, node)]
    while queue:
        queue.sort()
        cost, here = queue.pop(0)
        for edge_id in network.outgoing(here):
            edge = network.edges[edge_id]
            if edge.length_m == 0:
                continue
            if edge_id not in inside:
                return cost
            total = cost + edge.length_m
            if total < best.get(edge.end_node, float("inf")):
                best[edge.end_node] = total
                queue.append((total, edge.end_node))
    return float("inf")


def destination_entrances(
    dataset: Dataset,
    destination: Destination,
    profile: VehicleProfile,
    *,
    door: DoorEstimate | None = None,
    limit: int = 6,
) -> list[Entrance]:
    """Candidate entrances, best evidence first.

    Gates of the compound and mapped doors are ``mapped``. A door learned from past
    arrivals is ``historical``. When neither exists, the sides of the building that
    face a usable street are offered as ``historical`` too, named *street side*: a
    guess to confirm, never a claimed door.
    """
    found: list[Entrance] = []
    name = destination.destination_id
    when = _observed(dataset)
    if destination.compound_id is not None:
        for gate_id in dataset.compound[destination.compound_id].gate_ids:
            entrance = gate_entrance(dataset, gate_id, name, profile)
            if entrance is not None:
                found.append(entrance)
    if not found and destination.level is DestinationLevel.BUILDING:
        for item in dataset.doors_of.get(name, ()):
            here = (item.latitude, item.longitude)
            points = serving_points(dataset, here, profile, limit=4)
            if points:
                found.append(
                    Entrance(item.entrance_id, name, *here, BOTH, points, EntranceSource.MAPPED,
                             when, name=item.house_number)
                )
    if door is not None:
        here = (door.latitude, door.longitude)
        points = serving_points(dataset, here, profile, limit=4)
        if points:
            found.append(
                Entrance(f"arrivals:{name}", name, *here, BOTH, points, EntranceSource.HISTORICAL,
                         when, name="Past arrivals", distinct_trips=door.trips)
            )
    if not found:
        found += street_sides(dataset, destination, profile)
    return found[:limit]


def walk_targets(dataset: Dataset, destination: Destination, *, reach_m: float = 60.0) -> tuple[str, ...]:
    """Network nodes on foot-usable paths closest to the destination.

    The last metres from there to the door are not mapped, and are never drawn.
    """
    if destination.level in (DestinationLevel.COMPOUND, DestinationLevel.AREA):
        return ()
    network, routing = dataset.network, dataset.routing
    access = routing.tables(PEDESTRIAN).access
    for hit in routing.locator.near(*destination.centre, reach_m):
        if access[routing.number[hit.edge_id]] == 0 or network.rules[hit.edge_id].level != 0:
            continue
        edge = network.edges[hit.edge_id]
        start_is_closer = hit.offset_m <= edge.length_m / 2
        return (edge.start_node if start_is_closer else edge.end_node,)
    return ()


def street_sides(
    dataset: Dataset, destination: Destination, profile: VehicleProfile, *, reach_m: float = 45.0
) -> list[Entrance]:
    """The point of the outline closest to each nearby street, one per street."""
    network, routing = dataset.network, dataset.routing
    tables = routing.tables(profile)
    best: dict[str, tuple[float, LatLon, list[EdgePoint]]] = {}
    ring: Sequence[LatLon] = destination.rings[0] if destination.rings else (destination.centre,)
    samples: list[LatLon] = []
    for i, a in enumerate(ring):
        b = ring[(i + 1) % len(ring)]
        samples += [a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)]
    for sample in dict.fromkeys(samples):
        for hit in routing.locator.near(*sample, reach_m):
            rule = network.rules[hit.edge_id]
            if tables.access[routing.number[hit.edge_id]] == 0 or rule.level != 0:
                continue
            way = network.way_id(hit.edge_id)
            known = best.get(way)
            if known is None or hit.distance_m < known[0] - 1e-6:
                best[way] = (hit.distance_m, sample, [EdgePoint(hit.edge_id, hit.offset_m)])
            elif sample == known[1] and abs(hit.distance_m - known[0]) < 1e-6:
                known[2].append(EdgePoint(hit.edge_id, hit.offset_m))
    found = []
    for way, (_, where, points) in sorted(best.items(), key=lambda kv: (kv[1][0], kv[0]))[:4]:
        found.append(
            Entrance(
                f"side:{destination.destination_id}:{way}", destination.destination_id, *where,
                BOTH, tuple(points), EntranceSource.HISTORICAL, _observed(dataset),
                stopping=Access.UNKNOWN,
                name=f"Street side ({network.rules[points[0].edge_id].name or 'unnamed road'})",
            )
        )
    return found
