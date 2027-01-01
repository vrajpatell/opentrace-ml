"""Offline reference router over a :class:`RestrictedNetwork`.

Dijkstra's algorithm on (edge, recent-edge history) states, so turn restrictions
of any length are exact. The cost is distance. Traversal times use the profile's
one assumed speed, which keeps distance order and time order the same.

A prohibited edge or turn is never expanded, whatever its cost. An edge whose
access is unknown is used only when ``allow_unknown=True``, and is then listed in
``RoutePath.unknown_edge_ids`` so callers can ask before giving directions.

The router does not plan to wait. If a gate opens later in the trip, it reports
the gate closed at the earliest arrival instead of suggesting a delay.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..models import GeoPoint
from ._geometry import (
    LatLon,
    bearing_at,
    heading_difference,
    is_left_of,
    slice_coordinates,
)
from .access import AccessPolicy, AccessReport, WeeklySchedule, resolve_access
from .contracts import (
    Access,
    LocationObservation,
    ReasonCode,
    VehicleClass,
    VehicleProfile,
    aware,
    identifier,
    non_negative,
)
from .network import RestrictedNetwork


@dataclass(frozen=True, slots=True)
class EdgePoint:
    """A position on a directed edge, metres from its start.

    ``via`` lists the edges just travelled, so a turn restriction still applies
    after a stop in the middle of it.
    """

    edge_id: str
    offset_m: float
    via: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        identifier(self.edge_id, "edge_id")
        object.__setattr__(self, "offset_m", non_negative(self.offset_m, "offset_m"))


@dataclass(frozen=True, slots=True)
class NodePoint:
    """A network node, used for walking legs."""

    node_id: str


Endpoint = EdgePoint | NodePoint


@dataclass(frozen=True, slots=True)
class EdgePortion:
    edge_id: str
    start_m: float
    end_m: float

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


@dataclass(frozen=True, slots=True)
class BlockedEdge:
    """An edge the search reached but was not allowed to use, and why."""

    edge_id: str
    reason: ReasonCode


@dataclass(frozen=True, slots=True)
class RoutePath:
    """An ordered path of directed edge portions.

    ``assumed_duration_s`` follows from the profile's assumed speed. It decides
    when gates are checked and is not an arrival estimate.
    """

    profile: str
    portions: tuple[EdgePortion, ...]
    distance_m: float
    assumed_duration_s: float
    unknown_edge_ids: tuple[str, ...]
    destination_index: int

    @property
    def edge_ids(self) -> tuple[str, ...]:
        return tuple(portion.edge_id for portion in self.portions)

    @property
    def confirmed(self) -> bool:
        return not self.unknown_edge_ids


@dataclass(frozen=True, slots=True)
class RouteSearch:
    """Search outcome: a path, or the edges and rules that prevented one."""

    path: RoutePath | None
    blocked: tuple[BlockedEdge, ...]
    expanded_states: int


@dataclass(frozen=True, slots=True)
class PathViolation:
    position: int
    edge_id: str
    reason: ReasonCode


@dataclass(slots=True)
class _Label:
    cost: float
    history: tuple[str, ...]
    portion: EdgePortion | None
    parent: int


class LastMileRouter:
    """Route under one snapshot of closure reports, as known at ``now``."""

    def __init__(
        self,
        network: RestrictedNetwork,
        *,
        now: datetime,
        reports: Iterable[AccessReport] = (),
        policy: AccessPolicy | None = None,
    ) -> None:
        if not isinstance(network, RestrictedNetwork):
            raise TypeError("network must be a RestrictedNetwork")
        self.network = network
        self.now = aware(now, "now")
        self.policy = policy or AccessPolicy()
        self._reports: dict[str, list[AccessReport]] = {}
        seen: dict[str, AccessReport] = {}
        for report in reports:
            if not isinstance(report, AccessReport):
                raise TypeError("reports must contain AccessReport items")
            if seen.setdefault(report.report_id, report) != report:
                raise ValueError("Different reports cannot share a report_id")
        for report in seen.values():
            self._reports.setdefault(report.target_id, []).append(report)

    def edge_access(
        self, edge_id: str, profile: VehicleProfile, enter_at: datetime, leave_at: datetime
    ) -> tuple[Access, ReasonCode]:
        """Combine map permission, gates, schedules and reports for one traversal."""
        access, reason = self.network.mapped_access(edge_id, profile)
        if access is Access.PROHIBITED:
            return access, reason
        targets: list[tuple[str, WeeklySchedule | None, Access]] = []
        if edge_id in self._reports:
            targets.append((edge_id, None, Access.ALLOWED))
        for barrier in self.network.barriers_on(edge_id):
            if barrier.vehicles is None or profile.vehicle_class in barrier.vehicles:
                targets.append((barrier.barrier_id, barrier.schedule, barrier.standing))
        until = leave_at + timedelta(seconds=self.policy.arrival_margin_s)
        for target, schedule, standing in targets:
            states = [
                resolve_access(
                    target,
                    at=at,
                    now=self.now,
                    vehicle=profile.vehicle_class,
                    reports=self._reports.get(target, ()),
                    schedule=schedule,
                    standing=standing,
                    policy=self.policy,
                )
                for at in (enter_at, until)
            ]
            if states[0].access is Access.PROHIBITED:
                return Access.PROHIBITED, states[0].reasons[0]
            if states[0].access is Access.UNKNOWN and access is Access.ALLOWED:
                access, reason = Access.UNKNOWN, states[0].reasons[-1]
            elif states[1].access is not Access.ALLOWED and access is Access.ALLOWED:
                access, reason = Access.UNKNOWN, ReasonCode.ACCESS_CHANGES_NEAR_ARRIVAL
            elif access is Access.ALLOWED:
                reason = states[0].reasons[0]
        return access, reason

    def _check_endpoint(self, endpoint: Endpoint) -> None:
        if isinstance(endpoint, NodePoint):
            if endpoint.node_id not in self.network.nodes:
                raise ValueError("Endpoint refers to an unknown node")
        elif isinstance(endpoint, EdgePoint):
            if endpoint.edge_id not in self.network.edges:
                raise ValueError("Endpoint refers to an unknown edge")
            if endpoint.offset_m > self.network.length_m(endpoint.edge_id) + 0.5:
                raise ValueError("Endpoint offset lies beyond the end of its edge")
        else:
            raise TypeError("Endpoints must be EdgePoint or NodePoint")

    def route(
        self,
        origins: Sequence[Endpoint],
        destinations: Sequence[Endpoint],
        profile: VehicleProfile,
        *,
        depart_at: datetime,
        allow_unknown: bool = False,
        avoid: frozenset[str] = frozenset(),
    ) -> RouteSearch:
        """Shortest permitted path from any origin to any destination."""
        aware(depart_at, "depart_at")
        for endpoint in (*origins, *destinations):
            self._check_endpoint(endpoint)
        network, vehicle = self.network, profile.vehicle_class
        table = network.turn_table(vehicle)
        goals: dict[str, list[tuple[float, int]]] = {}
        goal_nodes: dict[str, int] = {}
        for index, end in enumerate(destinations):
            if isinstance(end, NodePoint):
                goal_nodes.setdefault(end.node_id, index)
            else:
                goals.setdefault(end.edge_id, []).append((end.offset_m, index))

        blocked: dict[str, ReasonCode] = {}
        labels: list[_Label] = []
        # Keys are (cost, kind, history, index); ties never depend on input order.
        queue: list[tuple[float, int, tuple[str, ...], int, int]] = []
        best: dict[tuple[str, ...], float] = {}

        def usable(edge_id: str, start: float, end: float) -> bool:
            if edge_id in avoid:
                return False
            enter = depart_at + timedelta(seconds=start / profile.assumed_speed_m_s)
            leave = depart_at + timedelta(seconds=end / profile.assumed_speed_m_s)
            access, reason = self.edge_access(edge_id, profile, enter, leave)
            if access is Access.ALLOWED or (access is Access.UNKNOWN and allow_unknown):
                return True
            blocked.setdefault(edge_id, reason)
            return False

        def enter_edge(
            edge_id: str, cost: float, offset: float, history: tuple[str, ...], parent: int
        ) -> None:
            length = max(network.length_m(edge_id), offset)
            if not usable(edge_id, cost, cost + length - offset):
                return
            for goal_offset, index in goals.get(edge_id, ()):
                stop = min(goal_offset, length)
                if stop >= offset:
                    portion = EdgePortion(edge_id, offset, stop)
                    labels.append(_Label(cost + stop - offset, history, portion, parent))
                    heapq.heappush(
                        queue, (labels[-1].cost, 0, history, index, len(labels) - 1)
                    )
            total = cost + length - offset
            if total < best.get(history, float("inf")):
                best[history] = total
                labels.append(
                    _Label(total, history, EdgePortion(edge_id, offset, length), parent)
                )
                heapq.heappush(queue, (total, 1, history, -1, len(labels) - 1))

        for origin in origins:
            if isinstance(origin, NodePoint):
                if origin.node_id in goal_nodes:
                    labels.append(_Label(0.0, (), None, -1))
                    index = goal_nodes[origin.node_id]
                    heapq.heappush(queue, (0.0, 0, (), index, len(labels) - 1))
                for edge_id in network.outgoing(origin.node_id):
                    enter_edge(edge_id, 0.0, 0.0, (edge_id,), -1)
            else:
                history: tuple[str, ...] = ()
                for edge_id in (*origin.via, origin.edge_id):
                    history = table.advance(history, edge_id)
                enter_edge(origin.edge_id, 0.0, origin.offset_m, history, -1)

        expanded = 0
        while queue:
            cost, kind, recent, index, label_index = heapq.heappop(queue)
            if kind == 0:
                return RouteSearch(
                    self._path(labels, label_index, index, profile, depart_at),
                    self._blocked(blocked),
                    expanded,
                )
            if cost > best[recent]:
                continue
            expanded += 1
            node = network.edges[recent[-1]].end_node
            if node in goal_nodes:
                heapq.heappush(queue, (cost, 0, recent, goal_nodes[node], label_index))
            for following in network.outgoing(node):
                violation = network.turn_violation(recent, following, vehicle)
                if violation is not None:
                    blocked.setdefault(following, violation)
                    continue
                enter_edge(following, cost, 0.0, table.advance(recent, following), label_index)
        return RouteSearch(None, self._blocked(blocked), expanded)

    @staticmethod
    def _blocked(blocked: dict[str, ReasonCode]) -> tuple[BlockedEdge, ...]:
        return tuple(BlockedEdge(edge_id, blocked[edge_id]) for edge_id in sorted(blocked))

    def _path(
        self,
        labels: list[_Label],
        index: int,
        destination: int,
        profile: VehicleProfile,
        depart_at: datetime,
    ) -> RoutePath:
        distance = labels[index].cost
        portions: list[EdgePortion] = []
        while index >= 0:
            portion = labels[index].portion
            if portion is not None:
                portions.append(portion)
            index = labels[index].parent
        portions.reverse()
        unknown, travelled = [], 0.0
        for portion in portions:
            times = [
                depart_at + timedelta(seconds=value / profile.assumed_speed_m_s)
                for value in (travelled, travelled + portion.length_m)
            ]
            if self.edge_access(portion.edge_id, profile, *times)[0] is not Access.ALLOWED:
                unknown.append(portion.edge_id)
            travelled += portion.length_m
        return RoutePath(
            profile.name,
            tuple(portions),
            distance,
            distance / profile.assumed_speed_m_s,
            tuple(dict.fromkeys(unknown)),
            destination,
        )

    def alternatives(
        self,
        origins: Sequence[Endpoint],
        destinations: Sequence[Endpoint],
        profile: VehicleProfile,
        *,
        depart_at: datetime,
        limit: int = 3,
    ) -> list[RoutePath]:
        """The shortest confirmed path plus others that avoid one of its edges.

        Every result obeys the same rules as :meth:`route`. This is a small,
        predictable set for comparison, not a full k-shortest-paths search.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        first = self.route(origins, destinations, profile, depart_at=depart_at).path
        if first is None:
            return []
        found = {first.edge_ids: first}
        for edge_id in dict.fromkeys(first.edge_ids):
            other = self.route(
                origins, destinations, profile, depart_at=depart_at, avoid=frozenset({edge_id})
            ).path
            if other is not None:
                found.setdefault(other.edge_ids, other)
        return sorted(found.values(), key=lambda p: (p.distance_m, p.edge_ids))[:limit]

    def check_path(
        self,
        portions: Sequence[EdgePortion],
        profile: VehicleProfile,
        *,
        depart_at: datetime,
        allow_unknown: bool = False,
    ) -> tuple[PathViolation, ...]:
        """Independently re-check a path: every turn, permission, gate and closure."""
        found = []
        travelled = 0.0
        edge_ids = tuple(p.edge_id for p in portions)
        for position, portion in enumerate(portions):
            if portion.edge_id not in self.network.edges:
                raise ValueError("Path refers to an unknown edge")
            if position:
                violation = self.network.turn_violation(
                    edge_ids[:position], portion.edge_id, profile.vehicle_class
                )
                if violation is not None:
                    found.append(PathViolation(position, portion.edge_id, violation))
            times = [
                depart_at + timedelta(seconds=value / profile.assumed_speed_m_s)
                for value in (travelled, travelled + portion.length_m)
            ]
            access, reason = self.edge_access(portion.edge_id, profile, *times)
            if access is Access.PROHIBITED or (access is Access.UNKNOWN and not allow_unknown):
                found.append(PathViolation(position, portion.edge_id, reason))
            travelled += portion.length_m
        return tuple(found)

    def geometry(self, path: RoutePath) -> list[LatLon]:
        """Private (latitude, longitude) line for ``path``."""
        line: list[LatLon] = []
        for portion in path.portions:
            for point in slice_coordinates(
                self.network.edges[portion.edge_id], portion.start_m, portion.end_m
            ):
                if not line or line[-1] != point:
                    line.append(point)
        return line


@dataclass(frozen=True, slots=True)
class OriginMatch:
    """Edges a rider may currently occupy."""

    origins: tuple[EdgePoint, ...]
    reasons: tuple[ReasonCode, ...]


def attach_origin(
    network: RestrictedNetwork,
    observation: LocationObservation,
    profile: VehicleProfile,
    *,
    radius_m: float = 40.0,
) -> OriginMatch:
    """Connect a position to directed edges, respecting heading and carriageway.

    A heading keeps only edges within 60 degrees of it. Without one, both
    directions of an undivided street are possible origins. If an unconnected
    parallel road (the other carriageway, or a flyover above) fits the fix equally
    well, the result carries ``origin_road_ambiguous``.
    """
    reach = max(radius_m, observation.accuracy_m)
    candidates = [
        c
        for c in network.road_network.candidates(
            observation.geo_point(), reach, len(network.edges)
        )
        if network.mapped_access(c.edge.edge_id, profile)[0] is not Access.PROHIBITED
        and network.rules[c.edge.edge_id].length_override_m is None
    ]
    moving = observation.speed_m_s is None or observation.speed_m_s >= 1.5
    if observation.heading_deg is not None and moving:
        candidates = [
            c
            for c in candidates
            if heading_difference(bearing_at(c.edge, c.offset_m), observation.heading_deg) <= 60
        ]
    if not candidates:
        return OriginMatch((), (ReasonCode.ORIGIN_OFF_NETWORK,))
    nearest = candidates[0]
    way = network.way_id(nearest.edge.edge_id)
    chosen = [c for c in candidates if network.way_id(c.edge.edge_id) == way]
    # Several edges of one way can be near a node; keep those tied with the nearest.
    chosen = [c for c in chosen if c.distance_m <= nearest.distance_m + 1.0]
    nodes = {n for c in chosen for n in (c.edge.start_node, c.edge.end_node)}
    ambiguous = any(
        network.way_id(c.edge.edge_id) != way
        and c.distance_m - nearest.distance_m <= observation.accuracy_m
        and not {c.edge.start_node, c.edge.end_node} & nodes
        for c in candidates
    )
    return OriginMatch(
        tuple(
            sorted(
                (EdgePoint(c.edge.edge_id, c.offset_m) for c in chosen),
                key=lambda p: p.edge_id,
            )
        ),
        (ReasonCode.ORIGIN_ROAD_AMBIGUOUS,) if ambiguous else (),
    )


def approach_points(
    network: RestrictedNetwork,
    latitude: float,
    longitude: float,
    profile: VehicleProfile,
    *,
    drives_on_left: bool,
    radius_m: float = 30.0,
) -> tuple[EdgePoint, ...]:
    """Directed edge positions from which a kerbside point can be served.

    On a divided road only the carriageway with the point on its kerb side counts,
    so a stop across the divider is never treated as reached. That side depends on the
    country: see ``opentrace_ml.world.country(code).drives_on_left``.
    """
    found = []
    for candidate in network.road_network.candidates(
        GeoPoint(latitude, longitude, 0.0), radius_m, len(network.edges)
    ):
        edge_id = candidate.edge.edge_id
        rule = network.rules[edge_id]
        if network.mapped_access(edge_id, profile)[0] is Access.PROHIBITED or rule.level != 0:
            continue
        if rule.divided and profile.vehicle_class is not VehicleClass.PEDESTRIAN:
            left = is_left_of(candidate.edge, candidate.offset_m, (latitude, longitude))
            if left is not drives_on_left:
                continue
        found.append(EdgePoint(edge_id, candidate.offset_m))
    return tuple(sorted(found, key=lambda p: (p.edge_id, p.offset_m)))
