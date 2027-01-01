"""Turn source road records into a :class:`RestrictedNetwork`.

OpenStreetMap and Overture readers both produce :class:`RoadRecord` items. This
module splits them at junctions, gives each direction its own edge, applies access
rules per vehicle, places gates and translates turn restrictions.

Three rules keep the result honest:

* a road class default (an untagged residential street is public) is recorded as an
  assumption, so results can say how much of a route rests on it;
* a private, destination-only or unreadable rule makes an edge *unknown*;
* ``turn_data_complete`` stays false, because no open source certifies it.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

from ..geo import EARTH_RADIUS_M
from ..hmm_matching import RoadEdge
from ..lastmile._geometry import LatLon, bearing_at, distance_m, heading_difference, point_at, to_xy
from ..lastmile.contracts import Access, VehicleClass, identifier
from ..lastmile.network import (
    FOOT_ONLY_CLASSES,
    Barrier,
    EdgeRules,
    RestrictedNetwork,
    RestrictionKind,
    TurnRestriction,
)
from .conditional import open_outside
from .layers import Building, Compound, Gate

ALL_VEHICLES = frozenset(VehicleClass)
MOTOR_VEHICLES = frozenset({VehicleClass.MOTORCYCLE, VehicleClass.CAR})
#: Marks rules that rest on a road-class default instead of an access tag.
DEFAULT_ACCESS = "class_default"
TAGGED_ACCESS = "tagged"
_DIVIDED_CLASSES = frozenset({"trunk", "primary", "secondary", "tertiary"})
_GATE_SNAP_M = 2.0
_TWIN_GAP_M = 45.0


@dataclass(frozen=True, slots=True)
class AccessRule:
    """One access statement on part of a road, applied in list order.

    ``start`` and ``stop`` are fractions of the road's length. ``closed`` holds
    closed minutes of the week for a timed ban, in which case ``access`` is what
    applies outside them.
    """

    access: Access
    vehicles: frozenset[VehicleClass] = ALL_VEHICLES
    forward: bool = True
    backward: bool = True
    start: float = 0.0
    stop: float = 1.0
    closed: tuple[tuple[int, int], ...] = ()
    unsupported: str | None = None


@dataclass(frozen=True, slots=True)
class Attribute:
    """A value that holds on part of a road."""

    value: object
    start: float = 0.0
    stop: float = 1.0


@dataclass(frozen=True, slots=True)
class RoadRecord:
    """A source road before splitting; ``line`` is (latitude, longitude)."""

    record_id: str
    line: tuple[LatLon, ...]
    #: Junctions as ``(node ID, fraction of length)``, including both ends.
    nodes: tuple[tuple[str, float], ...]
    road_class: str
    way_id: str
    source: str
    name: str | None = None
    rules: tuple[AccessRule, ...] = ()
    levels: tuple[Attribute, ...] = ()
    structures: tuple[Attribute, ...] = ()
    surfaces: tuple[Attribute, ...] = ()
    widths: tuple[Attribute, ...] = ()

    def __post_init__(self) -> None:
        identifier(self.record_id, "record_id")
        places = [f for _, f in self.nodes]
        if len(self.nodes) < 2 or places != sorted(places) or places[0] != 0 or places[-1] != 1:
            raise ValueError("Road nodes must run in order from 0 to 1")


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """A turn rule between road records.

    ``steps`` lists ``(node reached, next record)`` after leaving ``from_record``.
    ``from_forward`` and ``to_forward`` fix a direction when the source gives one.
    """

    turn_id: str
    kind: RestrictionKind
    from_record: str
    steps: tuple[tuple[str, str], ...]
    vehicles: frozenset[VehicleClass] | None = None
    from_forward: bool | None = None
    to_forward: bool | None = None


@dataclass(slots=True)
class BuildReport:
    """What could and could not be translated; published with the dataset."""

    counts: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, int]:
        return dict(sorted(self.counts.items()))


@dataclass(frozen=True, slots=True)
class BuiltNetwork:
    network: RestrictedNetwork
    gates: tuple[Gate, ...]
    report: BuildReport


#: Countries whose motorways are closed to every two-wheeler. Elsewhere it depends on
#: the engine size, which a map cannot know, so the answer stays unknown.
_NO_MOTORCYCLES_ON_MOTORWAYS = frozenset({"IN"})
#: Countries where people may walk on a cycle track that has no sign about it.
_CYCLEWAYS_OPEN_ON_FOOT = frozenset({"IN"})


def default_access(
    road_class: str, country: str | None = None
) -> dict[VehicleClass, Access]:
    """Permission of an untagged road of this class.

    Only what holds everywhere, or is listed for ``country``, is assumed. Unclassified
    imports (``unknown``) and farm tracks stay unknown, as do two-wheelers on motorways
    and pedestrians on cycle tracks in a country without an entry.
    """
    foot, bike, car = VehicleClass.PEDESTRIAN, VehicleClass.MOTORCYCLE, VehicleClass.CAR
    if road_class in FOOT_ONLY_CLASSES:
        return {foot: Access.ALLOWED, bike: Access.PROHIBITED, car: Access.PROHIBITED}
    if road_class in ("path", "cycleway", "bridleway"):
        known = road_class == "path" or country in _CYCLEWAYS_OPEN_ON_FOOT
        return {foot: Access.ALLOWED if known else Access.UNKNOWN, bike: Access.PROHIBITED, car: Access.PROHIBITED}
    if road_class in ("motorway", "motorway_link"):
        riding = (
            Access.PROHIBITED if country in _NO_MOTORCYCLES_ON_MOTORWAYS else Access.UNKNOWN
        )
        return {foot: Access.PROHIBITED, bike: riding, car: Access.ALLOWED}
    if road_class in ("trunk", "trunk_link"):
        return {foot: Access.UNKNOWN, bike: Access.ALLOWED, car: Access.ALLOWED}
    if road_class in ("unknown", "track", "road"):
        return {v: Access.UNKNOWN for v in VehicleClass}
    return {v: Access.ALLOWED for v in VehicleClass}


def _line_lengths(line: Sequence[LatLon]) -> list[float]:
    total, marks = 0.0, [0.0]
    for a, b in pairwise(line):
        total += distance_m(a, b)
        marks.append(total)
    return marks


def _cut(line: Sequence[LatLon], marks: Sequence[float], start: float, stop: float) -> list[LatLon]:
    """Part of ``line`` between two fractions of its length."""
    total = marks[-1]
    low, high = start * total, stop * total

    def locate(target: float) -> LatLon:
        for i in range(len(line) - 1):
            if target <= marks[i + 1] or i == len(line) - 2:
                span = marks[i + 1] - marks[i]
                t = 0.0 if span == 0 else max(0.0, min(1.0, (target - marks[i]) / span))
                a, b = line[i], line[i + 1]
                return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        raise AssertionError("unreachable")

    first = line[0] if start <= 0 else locate(low)
    last = line[-1] if stop >= 1 else locate(high)
    middle = [p for p, m in zip(line, marks) if low + 0.01 < m < high - 0.01]
    return [first, *middle, last]


def _value(attributes: Sequence[Attribute], at: float) -> object | None:
    return next((a.value for a in attributes if a.start <= at <= a.stop), None)


def _breaks(record: RoadRecord) -> list[float]:
    """Fractions where a rule or attribute changes, away from existing nodes."""
    found: set[float] = set()
    for rule in record.rules:
        found.update((rule.start, rule.stop))
    for values in (record.levels, record.structures, record.surfaces, record.widths):
        for value in values:
            found.update((value.start, value.stop))
    known = [f for _, f in record.nodes]
    return sorted(f for f in found if all(abs(f - k) > 1e-6 for k in known))


def _resolve(
    record: RoadRecord, at: float, forward: bool, country: str | None
) -> tuple[dict[VehicleClass, Access], str, tuple[str, ...], dict[VehicleClass, tuple]]:
    """Access per vehicle in one direction at one place, and what it rests on."""
    access = default_access(record.road_class, country)
    basis = DEFAULT_ACCESS
    unsupported: list[str] = []
    timed: dict[VehicleClass, tuple] = {}
    for rule in record.rules:
        if not rule.start <= at <= rule.stop or not (rule.forward if forward else rule.backward):
            continue
        if rule.unsupported is not None:
            unsupported.append(rule.unsupported)
            continue
        one_way = rule.access is Access.PROHIBITED and rule.forward != rule.backward
        for vehicle in rule.vehicles:
            if one_way and vehicle is VehicleClass.PEDESTRIAN and rule.vehicles == ALL_VEHICLES:
                continue  # One-way signs do not bind people on foot.
            access[vehicle] = rule.access
            timed.pop(vehicle, None)
            if rule.closed:
                timed[vehicle] = rule.closed
        if not one_way and not rule.closed:
            basis = TAGGED_ACCESS
    return access, basis, tuple(sorted(set(unsupported))), timed


def _snap_gates(
    records: Sequence[RoadRecord], gates: Sequence[Gate]
) -> tuple[dict[str, list[tuple[float, Gate]]], list[Gate]]:
    """Find the road each gate stands on; gates in open wall stay unattached."""
    grid: dict[tuple[int, int], list[Gate]] = {}
    size = 0.001
    for gate in gates:
        cell = (math.floor(gate.latitude / size), math.floor(gate.longitude / size))
        grid.setdefault(cell, []).append(gate)
    best: dict[str, tuple[float, str, float]] = {}
    for record in records:
        marks = _line_lengths(record.line)
        if marks[-1] == 0:
            continue
        for i, (a, b) in enumerate(pairwise(record.line)):
            for r in range(
                math.floor((min(a[0], b[0]) - 1e-4) / size),
                math.floor((max(a[0], b[0]) + 1e-4) / size) + 1,
            ):
                for c in range(
                    math.floor((min(a[1], b[1]) - 1e-4) / size),
                    math.floor((max(a[1], b[1]) + 1e-4) / size) + 1,
                ):
                    for gate in grid.get((r, c), ()):
                        here = (gate.latitude, gate.longitude)
                        (x1, y1), (x2, y2) = to_xy(a, here), to_xy(b, here)
                        dx, dy = x2 - x1, y2 - y1
                        length = dx * dx + dy * dy
                        t = 0.0 if length == 0 else max(0, min(1, -(x1 * dx + y1 * dy) / length))
                        gap = math.hypot(x1 + t * dx, y1 + t * dy)
                        at = (marks[i] + t * (marks[i + 1] - marks[i])) / marks[-1]
                        found = (gap, record.record_id, at)
                        if gap <= _GATE_SNAP_M and found < best.get(gate.gate_id, (math.inf,)):
                            best[gate.gate_id] = found
    placed: dict[str, list[tuple[float, Gate]]] = {}
    loose = []
    for gate in gates:
        if gate.gate_id in best:
            _, record_id, at = best[gate.gate_id]
            placed.setdefault(record_id, []).append((at, gate))
        else:
            loose.append(gate)
    return placed, loose


def build_network(
    records: Iterable[RoadRecord],
    *,
    gates: Iterable[Gate] = (),
    turns: Iterable[TurnRecord] = (),
    graph_version: str,
    provenance: str,
    turn_data_complete: bool = False,
    country: str | None = None,
    timezone: str | None = None,
) -> BuiltNetwork:
    """Build the directed, restriction-aware network and report what was dropped.

    ``country`` selects class defaults. ``timezone`` is the clock that road signs mean;
    without it, roads with opening hours stay unknown.
    """
    ordered = sorted(records, key=lambda r: r.record_id)
    report = BuildReport()
    placed, loose = _snap_gates(ordered, sorted(gates, key=lambda g: g.gate_id))
    report.counts["gates_on_roads"] = sum(map(len, placed.values()))
    report.counts["gates_off_roads"] = len(loose)
    ends = {r.nodes[0][0] for r in ordered} | {r.nodes[-1][0] for r in ordered}

    edges: list[RoadEdge] = []
    rules: list[EdgeRules] = []
    barriers: list[Barrier] = []
    kept_gates: list[Gate] = [*loose]
    #: (record, node, leaving forward?) → edge IDs that arrive at or leave the node.
    arriving: dict[tuple[str, str], list[tuple[bool, str]]] = {}
    leaving: dict[tuple[str, str], list[tuple[bool, str]]] = {}

    for record in ordered:
        marks = _line_lengths(record.line)
        if marks[-1] < 0.05:
            report.counts["records_without_length"] += 1
            continue
        report.counts["records"] += 1
        stops: list[tuple[float, int, str, str, Gate | None]] = [
            (at, 1, node, node, None) for node, at in record.nodes
        ]
        stops += [
            (at, 1, f"{record.record_id}@{at:.6f}", f"{record.record_id}@{at:.6f}", None)
            for at in _breaks(record)
        ]
        for at, gate in placed.get(record.record_id, ()):
            # A gate at a road's own end sits just inside it, so the junction stays usable.
            inside = min(max(at, 0.0), 1.0)
            order = 0 if inside >= 1.0 else 2
            stops.append(
                (inside, order, f"{gate.gate_id}|a", f"{gate.gate_id}|b", gate)
            )
        stops.sort(key=lambda s: (s[0], s[1], s[2]))
        # The first and last stops must be the record's own ends.
        stops.sort(key=lambda s: (s[2] == record.nodes[-1][0] and s[0] == 1.0, s[0], s[1]))

        def add(piece: str, a: str, b: str, line: list[LatLon], at: float, forward: bool,
                record: RoadRecord = record) -> None:
            edge_id = f"{record.record_id}#{piece}{'+' if forward else '-'}"
            coordinates = tuple(line if forward else line[::-1])
            edges.append(RoadEdge(edge_id, a if forward else b, b if forward else a, coordinates))
            access, basis, unsupported, timed = _resolve(record, at, forward, country)
            level = _value(record.levels, at)
            width = _value(record.widths, at)
            surface = _value(record.surfaces, at)
            rules.append(
                EdgeRules(
                    edge_id, access, way_id=record.way_id, name=record.name,
                    road_class=record.road_class,
                    width_m=float(width) if isinstance(width, (int, float)) and width > 0 else None,
                    surface=str(surface) if surface else None,
                    level=level if isinstance(level, int) else 0,
                    structure=str(_value(record.structures, at) or "surface"),
                    unsupported_restrictions=unsupported,
                    provenance=f"{record.source}; {basis}",
                )
            )
            for vehicle, closed in sorted(timed.items()):
                barriers.append(
                    Barrier(
                        f"timed:{edge_id}:{vehicle.value}", (edge_id,),
                        schedule=None if timezone is None else open_outside(list(closed), timezone),
                        vehicles=frozenset({vehicle}),
                        provenance=record.source,
                    )
                )
            for start_node in {a, b} & {n for n, _ in record.nodes}:
                table = leaving if (start_node == a) == forward else arriving
                table.setdefault((record.record_id, start_node), []).append((forward, edge_id))

        number = 0
        for left, right in pairwise(stops):
            a, b = left[3], right[2]
            line = _cut(record.line, marks, left[0], right[0])
            middle = (left[0] + right[0]) / 2
            for forward in (True, False):
                add(str(number), a, b, line, middle, forward)
            number += 1
        for at, _, a, b, stop_gate in stops:
            if stop_gate is None:
                continue
            place = _cut(record.line, marks, at, at)[0]
            crossing = []
            for forward in (True, False):
                add(f"g{number}", a, b, [place, place], at, forward)
                crossing.append(edges[-1].edge_id)
            number += 1
            barriers.extend(_gate_barriers(stop_gate, tuple(crossing), record.source))
            kept_gates.append(stop_gate)

    network_nodes = Counter(e.start_node for e in edges)
    network_nodes.update(e.end_node for e in edges)
    # At a dead end the only way out is back; anywhere else a U-turn needs evidence.
    u_turns = sorted(n for n in ends if network_nodes[n] == 2)
    built_turns = _build_turns(turns, arriving, leaving, edges, report)
    rules = _mark_divided(edges, rules, report)
    network = RestrictedNetwork(
        edges, rules, graph_version=graph_version, provenance=provenance,
        restrictions=built_turns, barriers=barriers, u_turn_nodes=u_turns,
        turn_data_complete=turn_data_complete,
    )
    report.counts["edges"] = len(edges)
    if timezone is None and any(b.barrier_id.startswith("timed:") for b in barriers):
        report.counts["timed_barriers_without_time_zone"] = sum(
            b.barrier_id.startswith("timed:") for b in barriers
        )
    report.counts["timed_barriers"] = sum(b.barrier_id.startswith("timed:") for b in barriers)
    report.counts["edges_with_unreadable_rules"] = sum(bool(r.unsupported_restrictions) for r in rules)
    return BuiltNetwork(network, tuple(sorted(kept_gates, key=lambda g: g.gate_id)), report)


def _gate_barriers(gate: Gate, edge_ids: tuple[str, ...], source: str) -> list[Barrier]:
    """One barrier per vehicle, since a gate may be open on foot and shut to cars."""
    return [
        Barrier(
            f"{gate.gate_id}:{vehicle.value}", edge_ids,
            standing=gate.access.get(vehicle, Access.UNKNOWN), vehicles=frozenset({vehicle}),
            provenance=source,
        )
        for vehicle in sorted(VehicleClass)
    ]


def _build_turns(
    turns: Iterable[TurnRecord],
    arriving: Mapping[tuple[str, str], list[tuple[bool, str]]],
    leaving: Mapping[tuple[str, str], list[tuple[bool, str]]],
    edges: Sequence[RoadEdge],
    report: BuildReport,
) -> list[TurnRestriction]:
    by_id = {e.edge_id: e for e in edges}
    outgoing: dict[str, list[RoadEdge]] = {}
    for edge in edges:
        outgoing.setdefault(edge.start_node, []).append(edge)

    def through(record: str, first: str, node: str) -> list[str] | None:
        """Edges of one record from ``first`` until it reaches ``node``."""
        path, forward = [first], first.endswith("+")
        while by_id[path[-1]].end_node != node:
            following = [
                e.edge_id for e in outgoing.get(by_id[path[-1]].end_node, ())
                if e.edge_id.rpartition("#")[0] == record and e.edge_id.endswith("+") == forward
            ]
            if len(following) != 1 or len(path) > 200:
                return None
            path.append(following[0])
        return path

    found: list[TurnRestriction] = []
    for turn in sorted(turns, key=lambda t: t.turn_id):
        starts = [
            e for forward, e in arriving.get((turn.from_record, turn.steps[0][0]), ())
            if turn.from_forward is None or forward == turn.from_forward
        ]
        paths: list[list[str]] = [[e] for e in starts]
        for position, (node, record) in enumerate(turn.steps):
            last = position == len(turn.steps) - 1
            grown = []
            for path in paths:
                for forward, edge_id in leaving.get((record, node), ()):
                    if last:
                        if turn.to_forward is None or forward == turn.to_forward:
                            grown.append([*path, edge_id])
                    else:
                        middle = through(record, edge_id, turn.steps[position + 1][0])
                        if middle is not None:
                            grown.append([*path, *middle])
            paths = grown
        # An ambiguous "only" rule would ban legal roads, so it must resolve to one path.
        if not paths or (turn.kind is RestrictionKind.ONLY and len(paths) != 1):
            report.counts["turn_rules_not_placed"] += 1
            continue
        report.counts["turn_rules_placed"] += 1
        found.extend(
            TurnRestriction(f"{turn.turn_id}/{i}", turn.kind, tuple(path), turn.vehicles, "mapped")
            for i, path in enumerate(paths)
        )
    return found


def _mark_divided(
    edges: Sequence[RoadEdge], rules: Sequence[EdgeRules], report: BuildReport
) -> list[EdgeRules]:
    """Mark one-way carriageways that run beside an opposite one-way carriageway.

    Dividers are rarely mapped themselves. Two parallel, opposite one-way roads of the
    same class within 35 m are the usual sign of one.
    """
    def usable(rule: EdgeRules) -> bool:
        return any(rule.access.get(v) is not Access.PROHIBITED for v in MOTOR_VEHICLES)

    twin = {e.edge_id: r for e, r in zip(edges, rules)}
    size = 0.0005
    middles: dict[tuple[int, int], list[tuple[RoadEdge, LatLon, float]]] = {}
    one_way = []
    for edge, rule in zip(edges, rules):
        if rule.road_class not in _DIVIDED_CLASSES or edge.length_m < 1 or not usable(rule):
            continue
        reverse = edge.edge_id[:-1] + ("-" if edge.edge_id.endswith("+") else "+")
        if usable(twin[reverse]):
            continue
        steps = max(1, math.ceil(edge.length_m / 40))
        for i in range(steps):
            offset = (i + 0.5) / steps * edge.length_m
            where = point_at(edge, offset)
            item = (edge, where, bearing_at(edge, offset))
            one_way.append(item)
            cell = (math.floor(where[0] / size), math.floor(where[1] / size))
            middles.setdefault(cell, []).append(item)
    divided: set[str] = set()
    for edge, where, bearing in one_way:
        row, column = math.floor(where[0] / size), math.floor(where[1] / size)
        # A degree of longitude shrinks towards the poles, so look further sideways.
        cell_m = math.radians(size) * EARTH_RADIUS_M * max(0.05, math.cos(math.radians(where[0])))
        reach = math.ceil(_TWIN_GAP_M / cell_m)
        for r in range(row - 1, row + 2):
            for c in range(column - reach, column + reach + 1):
                for other, there, direction in middles.get((r, c), ()):
                    if (
                        other.edge_id != edge.edge_id
                        and twin[other.edge_id].road_class == twin[edge.edge_id].road_class
                        and heading_difference(bearing, direction) > 150
                        and distance_m(where, there) <= _TWIN_GAP_M
                    ):
                        divided.add(edge.edge_id)
    report.counts["divided_edges"] = len(divided)
    return [replace(r, divided=True) if r.edge_id in divided else r for r in rules]


def find_compounds(
    network: RestrictedNetwork, gates: Iterable[Gate], buildings: Iterable[Building],
    *, reach_m: float = 40.0,
) -> tuple[list[Compound], list[Gate]]:
    """Group private roads behind gates and assign the buildings nearest to them.

    A building joins a compound when its closest road is one of the compound's
    private roads. Compounds without a gate or a building are dropped.
    """
    from .routing import EdgeLocator

    locator = EdgeLocator(network)
    foot = VehicleClass.PEDESTRIAN
    crossing = {
        e: b.barrier_id.rpartition(":")[0]
        for b in network.barriers.values()
        if b.vehicles == frozenset({foot}) and not b.barrier_id.startswith("timed:")
        for e in b.edge_ids
    }
    private = {
        e for e, r in network.rules.items()
        if e not in crossing and r.road_class not in ("unknown", "track", "road", "trunk")
        and r.access.get(VehicleClass.CAR) is Access.UNKNOWN
        and not r.unsupported_restrictions
    }
    parent: dict[str, str] = {}

    def root(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for edge_id in sorted(private):
        edge = network.edges[edge_id]
        parent[root(edge.start_node)] = root(edge.end_node)
    groups: dict[str, list[str]] = {}
    for edge_id in sorted(private):
        groups.setdefault(root(network.edges[edge_id].start_node), []).append(edge_id)
    touching: dict[str, set[str]] = {}
    for edge_id, gate_id in crossing.items():
        edge = network.edges[edge_id]
        for node in (edge.start_node, edge.end_node):
            if node in parent:
                touching.setdefault(root(node), set()).add(gate_id)
    member: dict[str, list[str]] = {}
    for building in buildings:
        lat, lon = building.centre
        near = locator.near(lat, lon, reach_m)
        if near and near[0].edge_id in private:
            start = network.edges[near[0].edge_id].start_node
            member.setdefault(root(start), []).append(building.building_id)
    compounds: list[Compound] = []
    owner: dict[str, str] = {}
    for key in sorted(set(groups) & set(touching) & set(member)):
        compound_id = f"compound:{min(touching[key])}"
        compounds.append(
            Compound(
                compound_id, tuple(sorted(touching[key])), tuple(sorted(member[key])),
                tuple(groups[key]),
            )
        )
        for gate_id in touching[key]:
            # A gate between two compounds belongs to the first, deterministically.
            owner.setdefault(gate_id, compound_id)
    return compounds, [
        replace(g, compound_id=owner[g.gate_id]) if g.gate_id in owner else g for g in gates
    ]
