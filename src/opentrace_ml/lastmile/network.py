"""Restriction-aware view of a directed road network.

:class:`RestrictedNetwork` wraps the existing :class:`opentrace_ml.RoadNetwork`
(geometry, spatial index, map matching) and adds what routing needs: permissions
per vehicle class, multi-edge turn restrictions, barriers, legal U-turns, grade
separation and provenance. Edges connect only through shared node IDs, so two
roads that merely cross on the map are never joined.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations, pairwise

from ..hmm_matching import RoadEdge, RoadNetwork
from ._geometry import distance_m, segments_cross
from .access import OpenWindow, WeeklySchedule
from .contracts import (
    CONTRACT_VERSION,
    Access,
    Code,
    ReasonCode,
    VehicleClass,
    VehicleProfile,
    identifier,
    non_negative,
    positive,
)

#: Road classes that motor vehicles never use, whatever their access tags say.
FOOT_ONLY_CLASSES = frozenset(
    {"footpath", "footway", "walkway", "steps", "stairs", "lift", "corridor", "pedestrian"}
)
_NODE_TOLERANCE_M = 5.0


class RestrictionKind(Code):
    NO = "no"
    ONLY = "only"


@dataclass(frozen=True, slots=True)
class EdgeRules:
    """Routing attributes of one directed edge.

    A vehicle class missing from ``access`` is *unknown*, not allowed. Both
    directions of an undivided street share ``way_id``. ``length_override_m``
    gives stairs and lifts a walking length their flat geometry cannot express.
    """

    edge_id: str
    access: Mapping[VehicleClass, Access] = field(default_factory=dict)
    way_id: str | None = None
    name: str | None = None
    road_class: str = "road"
    divided: bool = False
    width_m: float | None = None
    surface: str | None = None
    level: int = 0
    structure: str = "surface"
    length_override_m: float | None = None
    unsupported_restrictions: tuple[str, ...] = ()
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        identifier(self.edge_id, "edge_id")
        object.__setattr__(
            self,
            "access",
            {VehicleClass(key): Access(value) for key, value in dict(self.access).items()},
        )
        if self.width_m is not None:
            positive(self.width_m, "width_m")
        if self.length_override_m is not None:
            non_negative(self.length_override_m, "length_override_m")
        if isinstance(self.level, bool) or not isinstance(self.level, int):
            raise TypeError("level must be an integer")
        if self.structure not in ("surface", "bridge", "tunnel", "indoor"):
            raise ValueError("structure must be surface, bridge, tunnel or indoor")
        object.__setattr__(
            self, "unsupported_restrictions", tuple(self.unsupported_restrictions)
        )


@dataclass(frozen=True, slots=True)
class TurnRestriction:
    """A restriction on an ordered edge path of two or more edges.

    ``no`` forbids traversing the whole path. ``only`` means that after all but
    the last edge, the last edge is the sole legal continuation.
    """

    restriction_id: str
    kind: RestrictionKind
    path: tuple[str, ...]
    vehicles: frozenset[VehicleClass] | None = None
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        identifier(self.restriction_id, "restriction_id")
        object.__setattr__(self, "kind", RestrictionKind(self.kind))
        if isinstance(self.path, str) or len(tuple(self.path)) < 2:
            raise ValueError("A turn restriction needs at least two edges")
        object.__setattr__(self, "path", tuple(self.path))
        if self.vehicles is not None:
            object.__setattr__(
                self, "vehicles", frozenset(VehicleClass(v) for v in self.vehicles)
            )

    def applies_to(self, vehicle: VehicleClass) -> bool:
        # Turn signs govern vehicles; pedestrians only when named explicitly.
        if self.vehicles is None:
            return vehicle is not VehicleClass.PEDESTRIAN
        return vehicle in self.vehicles


@dataclass(frozen=True, slots=True)
class Barrier:
    """A gate, bollard, lift door or similar control on one or more edges.

    ``standing`` is what is known without a schedule or report. Leave it
    ``unknown`` unless an authorized source says the barrier normally stays open.
    """

    barrier_id: str
    edge_ids: tuple[str, ...]
    schedule: WeeklySchedule | None = None
    standing: Access = Access.UNKNOWN
    vehicles: frozenset[VehicleClass] | None = None
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        identifier(self.barrier_id, "barrier_id")
        if isinstance(self.edge_ids, str) or not tuple(self.edge_ids):
            raise ValueError("A barrier needs at least one edge")
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        object.__setattr__(self, "standing", Access(self.standing))
        if self.vehicles is not None:
            object.__setattr__(
                self, "vehicles", frozenset(VehicleClass(v) for v in self.vehicles)
            )


class TurnTable:
    """Turn restrictions of one vehicle class, matched against recent edges."""

    def __init__(self, restrictions: Iterable[TurnRestriction]) -> None:
        self._no: dict[str, list[tuple[str, ...]]] = {}
        self._only: dict[str, list[tuple[str, ...]]] = {}
        self._prefixes: set[tuple[str, ...]] = set()
        for item in restrictions:
            if item.kind is RestrictionKind.NO:
                self._no.setdefault(item.path[-1], []).append(item.path)
            else:
                self._only.setdefault(item.path[-2], []).append(item.path)
            self._prefixes.update(item.path[:n] for n in range(1, len(item.path)))

    def violation(self, history: tuple[str, ...], following: str) -> ReasonCode | None:
        for path in self._no.get(following, ()):
            if history[-(len(path) - 1):] == path[:-1]:
                return ReasonCode.TURN_PROHIBITED
        mandatory = [
            path[-1]
            for path in self._only.get(history[-1], ())
            if history[-(len(path) - 1):] == path[:-1]
        ]
        if mandatory and following not in mandatory:
            return ReasonCode.TURN_MANDATORY
        return None

    def advance(self, history: tuple[str, ...], following: str) -> tuple[str, ...]:
        """Shortest history that still decides every future restriction."""
        longer = (*history, following)
        while len(longer) > 1 and longer not in self._prefixes:
            longer = longer[1:]
        return longer


class RestrictedNetwork:
    """Directed edges plus permissions, turn rules, barriers and provenance.

    ``turn_data_complete`` must be set by whoever verified the turn data. While
    it is ``False`` (the default) no vehicle route is reported as confirmed.
    ``u_turn_nodes`` lists nodes where turning back onto the opposite direction
    of the same way is legal; everywhere else vehicles may not.
    """

    def __init__(
        self,
        edges: Iterable[RoadEdge],
        rules: Iterable[EdgeRules],
        *,
        graph_version: str,
        provenance: str,
        restrictions: Iterable[TurnRestriction] = (),
        barriers: Iterable[Barrier] = (),
        u_turn_nodes: Iterable[str] = (),
        turn_data_complete: bool = False,
    ) -> None:
        self.graph_version = identifier(graph_version, "graph_version")
        self.provenance = identifier(provenance, "provenance")
        self.turn_data_complete = turn_data_complete is True
        self.road_network = RoadNetwork(sorted(edges, key=lambda e: e.edge_id))
        self.edges: dict[str, RoadEdge] = {e.edge_id: e for e in self.road_network.edges}
        self.rules: dict[str, EdgeRules] = {}
        for rule in rules:
            if rule.edge_id not in self.edges:
                raise ValueError("Edge rules refer to an unknown edge")
            if rule.edge_id in self.rules:
                raise ValueError("Each edge accepts one set of rules")
            self.rules[rule.edge_id] = rule
        for edge_id in self.edges:
            self.rules.setdefault(edge_id, EdgeRules(edge_id))

        self.nodes: dict[str, tuple[float, float]] = {}
        self._outgoing: dict[str, list[str]] = {}
        for edge in self.edges.values():
            for node, position in (
                (edge.start_node, edge.coordinates[0]),
                (edge.end_node, edge.coordinates[-1]),
            ):
                known = self.nodes.setdefault(node, position)
                if distance_m(known, position) > _NODE_TOLERANCE_M:
                    raise ValueError("Edges sharing a node must meet at the same place")
            self._outgoing.setdefault(edge.start_node, []).append(edge.edge_id)

        self.restrictions = tuple(sorted(restrictions, key=lambda r: r.restriction_id))
        for restriction in self.restrictions:
            if any(edge_id not in self.edges for edge_id in restriction.path):
                raise ValueError("Turn restrictions refer to an unknown edge")
            if any(
                self.edges[a].end_node != self.edges[b].start_node
                for a, b in pairwise(restriction.path)
            ):
                raise ValueError("Turn restriction edges must be consecutive")
        self.barriers: dict[str, Barrier] = {}
        self._barriers_on: dict[str, list[Barrier]] = {}
        for barrier in sorted(barriers, key=lambda b: b.barrier_id):
            if barrier.barrier_id in self.barriers or barrier.barrier_id in self.edges:
                raise ValueError("Barrier IDs must be unique and differ from edge IDs")
            if any(edge_id not in self.edges for edge_id in barrier.edge_ids):
                raise ValueError("Barriers refer to an unknown edge")
            self.barriers[barrier.barrier_id] = barrier
            for edge_id in barrier.edge_ids:
                self._barriers_on.setdefault(edge_id, []).append(barrier)
        self.u_turn_nodes = frozenset(u_turn_nodes)
        if not self.u_turn_nodes <= self.nodes.keys():
            raise ValueError("u_turn_nodes refers to an unknown node")
        self._tables: dict[VehicleClass, TurnTable] = {}
        self._mapped: dict[tuple[str, VehicleProfile], tuple[Access, ReasonCode]] = {}

    def __repr__(self) -> str:
        return (
            f"RestrictedNetwork(edges={len(self.edges)}, barriers={len(self.barriers)}, "
            f"turn_data_complete={self.turn_data_complete})"
        )

    def outgoing(self, node: str) -> list[str]:
        return self._outgoing.get(node, [])

    def barriers_on(self, edge_id: str) -> list[Barrier]:
        return self._barriers_on.get(edge_id, [])

    def way_id(self, edge_id: str) -> str:
        return self.rules[edge_id].way_id or edge_id

    def length_m(self, edge_id: str) -> float:
        override = self.rules[edge_id].length_override_m
        return self.edges[edge_id].length_m if override is None else override

    def mapped_access(self, edge_id: str, profile: VehicleProfile) -> tuple[Access, ReasonCode]:
        """Permission from map data alone, before gates, schedules and reports."""
        key = (edge_id, profile)
        if key not in self._mapped:
            self._mapped[key] = self._mapped_access(self.rules[edge_id], profile)
        return self._mapped[key]

    @staticmethod
    def _mapped_access(rule: EdgeRules, profile: VehicleProfile) -> tuple[Access, ReasonCode]:
        on_foot = profile.vehicle_class is VehicleClass.PEDESTRIAN
        if not on_foot and rule.road_class in FOOT_ONLY_CLASSES:
            return Access.PROHIBITED, ReasonCode.FOOT_ONLY_PATH
        declared = rule.access.get(profile.vehicle_class, Access.UNKNOWN)
        if declared is Access.PROHIBITED:
            return Access.PROHIBITED, ReasonCode.MAPPED_PROHIBITION
        if rule.width_m is not None and rule.width_m < profile.width_m + profile.clearance_m:
            return Access.PROHIBITED, ReasonCode.WIDTH_TOO_NARROW
        if rule.surface is not None and rule.surface in profile.blocked_surfaces:
            return Access.PROHIBITED, ReasonCode.SURFACE_UNSUITABLE
        if rule.unsupported_restrictions:
            return Access.UNKNOWN, ReasonCode.UNSUPPORTED_RESTRICTION
        if declared is Access.UNKNOWN:
            return Access.UNKNOWN, ReasonCode.ACCESS_NOT_RECORDED
        return Access.ALLOWED, ReasonCode.MAPPED_PERMISSION

    def turn_table(self, vehicle: VehicleClass) -> TurnTable:
        if vehicle not in self._tables:
            self._tables[vehicle] = TurnTable(
                r for r in self.restrictions if r.applies_to(vehicle)
            )
        return self._tables[vehicle]

    def turn_violation(
        self, history: tuple[str, ...], following: str, vehicle: VehicleClass
    ) -> ReasonCode | None:
        """Why ``following`` may not come after ``history``, or ``None`` if it may."""
        previous, edge = self.edges[history[-1]], self.edges[following]
        if previous.end_node != edge.start_node:
            return ReasonCode.DISCONNECTED
        if (
            vehicle is not VehicleClass.PEDESTRIAN
            and edge.end_node == previous.start_node
            and self.way_id(following) == self.way_id(previous.edge_id)
            and previous.end_node not in self.u_turn_nodes
        ):
            return ReasonCode.U_TURN_NOT_PERMITTED
        return self.turn_table(vehicle).violation(history, following)

    def matchable_edges(self, profile: VehicleProfile) -> list[RoadEdge]:
        """Edges :meth:`matching_network` would hold; possibly none."""
        return [
            edge
            for edge_id, edge in self.edges.items()
            if self.mapped_access(edge_id, profile)[0] is not Access.PROHIBITED
            and edge.length_m > 0
        ]

    def matching_network(self, profile: VehicleProfile) -> RoadNetwork:
        """Edges not prohibited for ``profile``, for :class:`HMMMapMatcher`.

        Keeping *unknown* edges matters: matching describes where a rider went,
        and says nothing about whether they were allowed to.
        """
        return RoadNetwork(self.matchable_edges(profile))

    def crossings_without_junction(self) -> list[tuple[str, str]]:
        """Edge pairs that cross on the map without sharing a node.

        A data-quality aid: each pair should be a flyover, underpass or a missing
        junction. Compares all pairs, so run it when building a graph.
        """
        found = []
        for a, b in combinations(sorted(self.edges), 2):
            left, right = self.edges[a], self.edges[b]
            if {left.start_node, left.end_node} & {right.start_node, right.end_node}:
                continue
            if any(
                segments_cross(p, q, r, s)
                for p, q in pairwise(left.coordinates)
                for r, s in pairwise(right.coordinates)
            ):
                found.append((a, b))
        return found

    @classmethod
    def from_osmnx(
        cls,
        graph: object,
        *,
        graph_version: str,
        assume_default_access: bool = False,
        restrictions: Iterable[TurnRestriction] = (),
        turn_data_complete: bool = False,
    ) -> RestrictedNetwork:
        """Build from an OSMnx graph (``pip install '.[geo]'``).

        OSMnx drops turn-restriction relations and gate schedules, so supply
        ``restrictions`` separately; until ``turn_data_complete`` is set, plans on
        this network stay unconfirmed. Untagged access is *unknown* unless
        ``assume_default_access`` accepts OSM's defaults for public roads.
        """
        base = RoadNetwork.from_osmnx(graph)
        rules = []
        for u, v, key, data in graph.edges(keys=True, data=True):  # type: ignore[attr-defined]
            rules.append(
                rules_from_osm_tags(
                    f"{u}-{v}-{key}", data, assume_default_access=assume_default_access
                )
            )
        return cls(
            base.edges,
            rules,
            graph_version=graph_version,
            provenance="OpenStreetMap contributors, ODbL 1.0",
            restrictions=restrictions,
            turn_data_complete=turn_data_complete,
        )

    def to_dict(self) -> dict[str, object]:
        """Versioned JSON document; coordinates are ``[longitude, latitude]``."""
        return {
            "contract": CONTRACT_VERSION,
            "graph_version": self.graph_version,
            "provenance": self.provenance,
            "turn_data_complete": self.turn_data_complete,
            "u_turn_nodes": sorted(self.u_turn_nodes),
            "edges": [self._edge_dict(edge) for edge in self.edges.values()],
            "restrictions": [
                {
                    "restriction_id": r.restriction_id,
                    "kind": r.kind.value,
                    "path": list(r.path),
                    "vehicles": _vehicle_list(r.vehicles),
                    "provenance": r.provenance,
                }
                for r in self.restrictions
            ],
            "barriers": [
                {
                    "barrier_id": b.barrier_id,
                    "edge_ids": list(b.edge_ids),
                    "standing": b.standing.value,
                    "vehicles": _vehicle_list(b.vehicles),
                    "schedule": None if b.schedule is None else schedule_to_dict(b.schedule),
                    "provenance": b.provenance,
                }
                for b in self.barriers.values()
            ],
        }

    def _edge_dict(self, edge: RoadEdge) -> dict[str, object]:
        rule = self.rules[edge.edge_id]
        return {
            "edge_id": edge.edge_id,
            "start_node": edge.start_node,
            "end_node": edge.end_node,
            "coordinates": [[lon, lat] for lat, lon in edge.coordinates],
            "access": {k.value: v.value for k, v in sorted(rule.access.items())},
            "way_id": rule.way_id,
            "name": rule.name,
            "road_class": rule.road_class,
            "divided": rule.divided,
            "width_m": rule.width_m,
            "surface": rule.surface,
            "level": rule.level,
            "structure": rule.structure,
            "length_override_m": rule.length_override_m,
            "unsupported_restrictions": list(rule.unsupported_restrictions),
            "provenance": rule.provenance,
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> RestrictedNetwork:
        """Load :meth:`to_dict` output; rejects other contract versions."""
        if not isinstance(document, Mapping) or document.get("contract") != CONTRACT_VERSION:
            raise ValueError(f"Network documents must declare contract '{CONTRACT_VERSION}'")
        try:
            edges, rules = [], []
            for item in document["edges"]:  # type: ignore[attr-defined]
                values = dict(item)
                edges.append(
                    RoadEdge(
                        values["edge_id"],
                        values.pop("start_node"),
                        values.pop("end_node"),
                        tuple((lat, lon) for lon, lat in values.pop("coordinates")),
                    )
                )
                rules.append(EdgeRules(**values))
            return cls(
                edges,
                rules,
                graph_version=document["graph_version"],  # type: ignore[arg-type]
                provenance=document["provenance"],  # type: ignore[arg-type]
                turn_data_complete=document["turn_data_complete"] is True,
                u_turn_nodes=document["u_turn_nodes"],  # type: ignore[arg-type]
                restrictions=[
                    TurnRestriction(**item)
                    for item in document["restrictions"]  # type: ignore[attr-defined]
                ],
                barriers=[
                    Barrier(**{**item, "schedule": schedule_from_dict(item["schedule"])})
                    for item in document["barriers"]  # type: ignore[attr-defined]
                ],
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed network document") from error


def _vehicle_list(vehicles: frozenset[VehicleClass] | None) -> list[str] | None:
    return None if vehicles is None else sorted(v.value for v in vehicles)


def schedule_to_dict(schedule: WeeklySchedule) -> dict[str, object]:
    return {
        "timezone": schedule.timezone,
        "windows": [
            {"days": sorted(w.days), "opens": w.opens, "closes": w.closes}
            for w in schedule.windows
        ],
    }


def schedule_from_dict(document: Mapping[str, object] | None) -> WeeklySchedule | None:
    if document is None:
        return None
    return WeeklySchedule(
        tuple(
            OpenWindow(frozenset(w["days"]), w["opens"], w["closes"])
            for w in document["windows"]  # type: ignore[attr-defined]
        ),
        document["timezone"],  # type: ignore[arg-type]
    )


_OSM_ACCESS = {
    "yes": Access.ALLOWED,
    "designated": Access.ALLOWED,
    "permissive": Access.ALLOWED,
    "official": Access.ALLOWED,
    "no": Access.PROHIBITED,
    # Private roads need permission this data cannot show.
    "private": Access.UNKNOWN,
    "delivery": Access.UNKNOWN,
    "destination": Access.UNKNOWN,
    "customers": Access.UNKNOWN,
}
_OSM_KEYS = {
    VehicleClass.MOTORCYCLE: ("motorcycle", "motor_vehicle", "vehicle", "access"),
    VehicleClass.CAR: ("motorcar", "motor_vehicle", "vehicle", "access"),
    VehicleClass.PEDESTRIAN: ("foot", "access"),
}
_OSM_FOOT = {"footway", "pedestrian", "steps", "corridor", "path"}
_OSM_MOTORWAY = {"motorway", "motorway_link"}
_OSM_NO_FOOT = _OSM_MOTORWAY | {"trunk", "trunk_link"}


def rules_from_osm_tags(
    edge_id: str, tags: Mapping[str, object], *, assume_default_access: bool = False
) -> EdgeRules:
    """Translate common OSM way tags; the most specific access key wins.

    Conditional and vehicle-size tags are not interpreted. They are listed in
    ``unsupported_restrictions``, which makes the edge *unknown* rather than open.
    """
    highway = tags.get("highway")
    road_class = highway if isinstance(highway, str) else "road"
    access: dict[VehicleClass, Access] = {}
    for vehicle, keys in _OSM_KEYS.items():
        for key in keys:
            value = tags.get(key)
            if isinstance(value, str):
                access[vehicle] = _OSM_ACCESS.get(value, Access.UNKNOWN)
                break
        else:
            foot = vehicle is VehicleClass.PEDESTRIAN
            if assume_default_access and isinstance(highway, str):
                if foot:
                    allowed = highway not in _OSM_NO_FOOT
                else:
                    allowed = highway not in _OSM_FOOT
                access[vehicle] = Access.ALLOWED if allowed else Access.PROHIBITED
                if vehicle is VehicleClass.MOTORCYCLE and highway in _OSM_MOTORWAY:
                    access[vehicle] = Access.UNKNOWN  # Depends on country and engine size.
    unsupported = tuple(
        sorted(k for k in tags if ":conditional" in k or k in ("maxweight", "maxheight", "hgv"))
    )
    width = None
    try:
        width = float(str(tags["width"])) if "width" in tags else None
    except ValueError:
        unsupported = (*unsupported, "width")
    try:
        level = int(str(tags.get("layer", 0)))
    except ValueError:
        level = 0
    bridge, tunnel = tags.get("bridge", "no") != "no", tags.get("tunnel", "no") != "no"
    name, surface = tags.get("name"), tags.get("surface")
    return EdgeRules(
        edge_id,
        access,
        way_id=str(tags["osmid"]) if "osmid" in tags else None,
        name=name if isinstance(name, str) else None,
        road_class=road_class,
        width_m=width if width and width > 0 else None,
        surface=surface if isinstance(surface, str) else None,
        level=level,
        structure="bridge" if bridge else "tunnel" if tunnel else "surface",
        unsupported_restrictions=unsupported,
        provenance="OpenStreetMap contributors, ODbL 1.0",
    )
