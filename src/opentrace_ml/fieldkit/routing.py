"""Faster search over a :class:`RestrictedNetwork`, with the same rules.

:class:`FastRouter` replaces only the search of :class:`LastMileRouter`. Permissions,
gates, reports, schedules and turn rules still come from the core, so every existing
function that takes a router accepts it. Three algorithms are available:

* ``dijkstra`` - the reference order, on the same precomputed tables;
* ``astar`` (default) - the same result, guided by straight-line distance;
* ``bidirectional`` - used only when nothing on the network depends on time and no
  turn rule spans more than two roads. Otherwise ``astar`` runs instead.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import count, pairwise

from ..geo import EARTH_RADIUS_M
from ..lastmile._geometry import LatLon, point_at, to_xy
from ..lastmile.access import AccessPolicy, AccessReport
from ..lastmile.contracts import (
    PEDESTRIAN,
    Access,
    Code,
    ReasonCode,
    VehicleClass,
    VehicleProfile,
    aware,
)
from ..lastmile.network import RestrictedNetwork
from ..lastmile.router import (
    BlockedEdge,
    EdgePoint,
    EdgePortion,
    Endpoint,
    LastMileRouter,
    NodePoint,
    RoutePath,
    RouteSearch,
)

ALGORITHMS = ("astar", "dijkstra", "bidirectional")
_PROHIBITED, _UNKNOWN, _ALLOWED = 0, 1, 2
_CODE = {
    Access.PROHIBITED: _PROHIBITED, Access.UNKNOWN: _UNKNOWN, Access.ALLOWED: _ALLOWED,
}
#: Straight-line distances are shrunk by this much, so map projection error can
#: never make the A* bound larger than a real route.
_BOUND = 0.995
_CELL = 0.0005


@dataclass(frozen=True, slots=True)
class RoadHit:
    """The closest place on one directed edge. ``left`` is the side of travel."""

    edge_id: str
    offset_m: float
    distance_m: float
    left: bool


class EdgeLocator:
    """Nearest-road lookup. Opposite directions of a street are projected once."""

    def __init__(self, network: RestrictedNetwork) -> None:
        shapes: dict[tuple[LatLon, ...], int] = {}
        self._lines: list[tuple[LatLon, ...]] = []
        self._members: list[list[tuple[str, bool]]] = []
        self._cells: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self._lengths: list[float] = []
        for edge in network.edges.values():
            if edge.length_m == 0:
                continue
            line, reverse = edge.coordinates, edge.coordinates[::-1]
            key = min(line, reverse)
            number = shapes.get(key)
            if number is None:
                number = shapes[key] = len(self._lines)
                self._lines.append(key)
                self._members.append([])
                self._lengths.append(edge.length_m)
                for i, (a, b) in enumerate(pairwise(key)):
                    for cell in _cells_on(a, b):
                        self._cells.setdefault(cell, []).append((number, i))
            self._members[number].append((edge.edge_id, line != key))

    def near(self, latitude: float, longitude: float, radius_m: float) -> list[RoadHit]:
        """Directed edges within ``radius_m``, nearest first."""
        scale = math.radians(1) * EARTH_RADIUS_M
        shrink = scale * math.cos(math.radians(latitude))
        rows = math.ceil(radius_m / scale / _CELL)
        columns = math.ceil(radius_m / shrink / _CELL)
        row, column = math.floor(latitude / _CELL), math.floor(longitude / _CELL)
        best: dict[int, tuple[float, int, float, bool]] = {}
        seen: set[tuple[int, int]] = set()
        for r in range(row - rows, row + rows + 1):
            for c in range(column - columns, column + columns + 1):
                for item in self._cells.get((r, c), ()):
                    if item in seen:
                        continue
                    seen.add(item)
                    number, i = item
                    line = self._lines[number]
                    a, b = line[i], line[i + 1]
                    x1, y1 = (a[1] - longitude) * shrink, (a[0] - latitude) * scale
                    dx, dy = (b[1] - a[1]) * shrink, (b[0] - a[0]) * scale
                    length = dx * dx + dy * dy
                    t = 0.0 if length == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / length))
                    gap = math.hypot(x1 + t * dx, y1 + t * dy)
                    if gap <= radius_m and gap < best.get(number, (math.inf,))[0]:
                        best[number] = (gap, i, t, dy * x1 - dx * y1 > 0)
        found = []
        for number, (gap, i, t, left) in best.items():
            line = self._lines[number]
            pieces = [
                math.hypot((q[1] - p[1]) * shrink, (q[0] - p[0]) * scale) for p, q in pairwise(line)
            ]
            total = sum(pieces)
            along = (sum(pieces[:i]) + t * pieces[i]) / total if total else 0.0
            length = self._lengths[number]
            for edge_id, flipped in self._members[number]:
                offset = min(length, max(0.0, (1 - along if flipped else along) * length))
                found.append(RoadHit(edge_id, offset, gap, left != flipped))
        found.sort(key=lambda h: (h.distance_m, h.edge_id))
        return found


def _cells_on(a: LatLon, b: LatLon) -> set[tuple[int, int]]:
    """Grid cells near a segment, sampled finely enough not to skip any."""
    steps = max(1, math.ceil(max(abs(a[0] - b[0]), abs(a[1] - b[1])) / (_CELL / 2)))
    cells = set()
    for i in range(steps + 1):
        lat = a[0] + (b[0] - a[0]) * i / steps
        lon = a[1] + (b[1] - a[1]) * i / steps
        # A half-cell margin covers corners the samples cut.
        for d_lat in (-_CELL / 4, _CELL / 4):
            for d_lon in (-_CELL / 4, _CELL / 4):
                cells.add((math.floor((lat + d_lat) / _CELL), math.floor((lon + d_lon) / _CELL)))
    return cells


class _VehicleTables:
    """Per-profile tables that hold for every request without live reports."""

    def __init__(self, index: RoutingIndex, profile: VehicleProfile) -> None:
        network, vehicle = index.network, profile.vehicle_class
        when = datetime(2000, 1, 1).astimezone()
        plain = LastMileRouter(network, now=when)
        self.access = bytearray(len(index.ids))
        #: Edges whose permission changes with the clock.
        self.timed: set[int] = set()
        for number, edge_id in enumerate(index.ids):
            state = network.mapped_access(edge_id, profile)[0]
            barriers = [
                b for b in network.barriers_on(edge_id)
                if b.vehicles is None or vehicle in b.vehicles
            ]
            if state is not Access.PROHIBITED and any(b.schedule for b in barriers):
                self.timed.add(number)
            elif barriers:
                state = plain.edge_access(edge_id, profile, when, when)[0]
            self.access[number] = _CODE[state]
        rules = [r for r in network.restrictions if r.applies_to(vehicle)]
        self.special = {index.number[e] for r in rules for e in r.path}
        self.longest = max((len(r.path) for r in rules), default=0)
        self.table = network.turn_table(vehicle)
        self._index, self._vehicle = index, vehicle
        self._next: list[tuple[int, ...] | None] = [None] * len(index.ids)
        self._previous: list[tuple[int, ...] | None] = [None] * len(index.ids)

    def following(self, number: int) -> tuple[int, ...]:
        """Edges that may follow, judged on the last edge alone."""
        known = self._next[number]
        if known is None:
            index = self._index
            history = (index.ids[number],)
            known = tuple(
                n for n in index.outgoing[index.end[number]]
                if index.network.turn_violation(history, index.ids[n], self._vehicle) is None
            )
            self._next[number] = known
        return known

    def preceding(self, number: int) -> tuple[int, ...]:
        known = self._previous[number]
        if known is None:
            index = self._index
            known = tuple(
                n for n in index.incoming[index.start[number]] if number in self.following(n)
            )
            self._previous[number] = known
        return known


class RoutingIndex:
    """Tables shared by every router on one network. Build once and reuse."""

    def __init__(self, network: RestrictedNetwork) -> None:
        self.network = network
        self.ids = list(network.edges)
        self.number = {edge_id: i for i, edge_id in enumerate(self.ids)}
        nodes = {node: i for i, node in enumerate(network.nodes)}
        self.nodes = nodes
        self.origin = next(iter(network.nodes.values()))
        self.place = [to_xy(p, self.origin) for p in network.nodes.values()]
        self.length = [network.length_m(e) for e in self.ids]
        self.start = [nodes[network.edges[e].start_node] for e in self.ids]
        self.end = [nodes[network.edges[e].end_node] for e in self.ids]
        self.outgoing: list[list[int]] = [[] for _ in nodes]
        self.incoming: list[list[int]] = [[] for _ in nodes]
        # A lift or stair may be shorter on foot than its line on the map.
        self.bound = _BOUND
        for i, edge_id in enumerate(self.ids):
            self.outgoing[self.start[i]].append(i)
            self.incoming[self.end[i]].append(i)
            if network.rules[edge_id].length_override_m is not None:
                straight = math.dist(self.place[self.start[i]], self.place[self.end[i]])
                if straight > 0:
                    self.bound = min(self.bound, _BOUND * self.length[i] / straight)
        self.locator = EdgeLocator(network)
        self._tables: dict[VehicleProfile, _VehicleTables] = {}

    def tables(self, profile: VehicleProfile) -> _VehicleTables:
        if profile not in self._tables:
            self._tables[profile] = _VehicleTables(self, profile)
        return self._tables[profile]

    def xy(self, endpoint: Endpoint) -> tuple[float, float]:
        if isinstance(endpoint, NodePoint):
            return self.place[self.nodes[endpoint.node_id]]
        edge = self.network.edges[endpoint.edge_id]
        length = self.network.length_m(endpoint.edge_id)
        ratio = min(1.0, endpoint.offset_m / length) if length else 0.0
        return to_xy(point_at(edge, ratio * edge.length_m), self.origin)


class FastRouter(LastMileRouter):
    """Drop-in :class:`LastMileRouter` for city-sized networks."""

    def __init__(
        self,
        network: RestrictedNetwork,
        *,
        now: datetime,
        reports: Iterable[AccessReport] = (),
        policy: AccessPolicy | None = None,
        index: RoutingIndex | None = None,
        algorithm: str = "astar",
    ) -> None:
        super().__init__(network, now=now, reports=reports, policy=policy)
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {', '.join(ALGORITHMS)}")
        if index is not None and index.network is not network:
            raise ValueError("The index belongs to another network")
        self.index = index or RoutingIndex(network)
        self.algorithm = algorithm
        #: Algorithm that answered the last request, after any fallback.
        self.used_algorithm = algorithm
        self._reported: set[int] = set()
        for target in self._reports:
            if target in network.edges:
                self._reported.add(self.index.number[target])
            elif target in network.barriers:
                self._reported.update(
                    self.index.number[e] for e in network.barriers[target].edge_ids
                )

    def route(
        self,
        origins: Sequence[Endpoint],
        destinations: Sequence[Endpoint],
        profile: VehicleProfile,
        *,
        depart_at: datetime,
        allow_unknown: bool = False,
        avoid: frozenset[str] = frozenset(),
        arrival_cost_m: Sequence[float] | None = None,
    ) -> RouteSearch:
        """Shortest permitted path; see :meth:`LastMileRouter.route`.

        ``arrival_cost_m`` adds a cost per destination, such as the walk that starts
        there. It affects the choice but not the reported distance.
        """
        aware(depart_at, "depart_at")
        for endpoint in (*origins, *destinations):
            self._check_endpoint(endpoint)
        extra = [0.0] * len(destinations) if arrival_cost_m is None else list(arrival_cost_m)
        if len(extra) != len(destinations) or any(not 0 <= x < math.inf for x in extra):
            raise ValueError("Give one non-negative arrival cost per destination")
        if not origins or not destinations:
            return RouteSearch(None, (), 0)
        tables = self.index.tables(profile)
        dynamic = tables.timed | self._reported
        static = not dynamic and tables.longest <= 2
        self.used_algorithm = self.algorithm
        if self.algorithm == "bidirectional":
            plain = all(isinstance(e, EdgePoint) and not e.via for e in (*origins, *destinations))
            if static and plain:
                return self._bidirectional(
                    origins, destinations, profile, tables, depart_at, allow_unknown, avoid, extra
                )
            self.used_algorithm = "astar"
        if self._cut_off(origins, destinations, tables, dynamic, allow_unknown, avoid):
            return RouteSearch(None, (), 0)
        return self._guided(
            origins, destinations, profile, tables, dynamic, depart_at, allow_unknown, avoid, extra
        )

    def _cut_off(
        self, origins: Sequence[Endpoint], destinations: Sequence[Endpoint],
        tables: _VehicleTables, dynamic: set[int], allow_unknown: bool, avoid: frozenset[str],
        limit: int = 400,
    ) -> bool:
        """Whether the destinations sit in a small area with no permitted way in.

        Without this check, asking for a closed society would search the whole city.
        Time and long turn rules are ignored, which can only keep a search going.
        """
        index = self.index
        least = _UNKNOWN if allow_unknown else _ALLOWED
        sources = {
            index.number[o.edge_id] for o in origins if isinstance(o, EdgePoint)
        }
        starts = {index.nodes[o.node_id] for o in origins if isinstance(o, NodePoint)}

        def usable(n: int) -> bool:
            return (tables.access[n] >= least or n in dynamic) and index.ids[n] not in avoid

        stack = []
        for end in destinations:
            if isinstance(end, NodePoint):
                node = index.nodes[end.node_id]
                if node in starts:
                    return False
                stack.extend(index.incoming[node])
            else:
                stack.append(index.number[end.edge_id])
        seen: set[int] = set()
        while stack:
            number = stack.pop()
            if number in seen or not usable(number):
                continue
            if number in sources or index.start[number] in starts:
                return False
            seen.add(number)
            if len(seen) > limit:
                return False
            stack.extend(tables.preceding(number))
        return True

    def _guided(
        self, origins: Sequence[Endpoint], destinations: Sequence[Endpoint],
        profile: VehicleProfile, tables: _VehicleTables, dynamic: set[int], depart_at: datetime,
        allow_unknown: bool, avoid: frozenset[str], extra: Sequence[float],
    ) -> RouteSearch:
        index, ids, length = self.index, self.index.ids, self.index.length
        access, special, table = tables.access, tables.special, tables.table
        least = _UNKNOWN if allow_unknown else _ALLOWED
        vehicle, speed = profile.vehicle_class, profile.assumed_speed_m_s
        skipped = {index.number[e] for e in avoid if e in index.number}
        goals: dict[int, list[tuple[float, int]]] = {}
        goal_nodes: dict[int, list[int]] = {}
        for i, end in enumerate(destinations):
            if isinstance(end, NodePoint):
                goal_nodes.setdefault(index.nodes[end.node_id], []).append(i)
            else:
                goals.setdefault(index.number[end.edge_id], []).append((end.offset_m, i))
        targets = [(*index.xy(end), cost) for end, cost in zip(destinations, extra)]
        guided, place, bound = self.algorithm != "dijkstra", index.place, index.bound
        estimates: dict[int, float] = {}

        def estimate(node: int) -> float:
            if not guided:
                return 0.0
            known = estimates.get(node)
            if known is None:
                x, y = place[node]
                known = min(math.hypot(x - a, y - b) * bound + c for a, b, c in targets)
                estimates[node] = known
            return known

        blocked: dict[str, ReasonCode] = {}
        # Labels: (cost, state, edge, start offset, end offset, parent label, goal).
        labels: list[tuple[float, int | tuple[str, ...], int, float, float, int, int]] = []
        queue: list[tuple[float, int, int, int]] = []
        best: dict[int | tuple[str, ...], float] = {}
        ticket = count()

        def usable(number: int, start: float, stop: float) -> bool:
            if number in skipped:
                return False
            if number in dynamic:
                enter = depart_at + timedelta(seconds=start / speed)
                leave = depart_at + timedelta(seconds=stop / speed)
                state, why = self.edge_access(ids[number], profile, enter, leave)
                if _CODE[state] >= least:
                    return True
                blocked.setdefault(ids[number], why)
                return False
            if access[number] >= least:
                return True
            if ids[number] not in blocked:
                state, why = self.edge_access(ids[number], profile, depart_at, depart_at)
                blocked[ids[number]] = why
            return False

        def enter_edge(
            number: int, cost: float, offset: float, state: int | tuple[str, ...], parent: int
        ) -> None:
            size = max(length[number], offset)
            total = cost + size - offset
            has_goal = number in goals
            if not has_goal and total >= best.get(state, math.inf):
                return
            if not usable(number, cost, total):
                return
            for goal_offset, which in goals.get(number, ()):
                stop = min(goal_offset, size)
                if stop >= offset:
                    labels.append((cost + stop - offset, state, number, offset, stop, parent, which))
                    rank = cost + stop - offset + extra[which]
                    heapq.heappush(queue, (rank, 0, next(ticket), len(labels) - 1))
            if total < best.get(state, math.inf):
                best[state] = total
                labels.append((total, state, number, offset, size, parent, -1))
                rank = total + estimate(index.end[number])
                heapq.heappush(queue, (rank, 1, next(ticket), len(labels) - 1))

        def state_after(history: int | tuple[str, ...], number: int) -> int | tuple[str, ...]:
            if number not in special:
                return number
            before = (ids[history],) if isinstance(history, int) else history
            after = table.advance(before, ids[number])
            return number if len(after) == 1 else after

        for origin in origins:
            if isinstance(origin, NodePoint):
                node = index.nodes[origin.node_id]
                for which in goal_nodes.get(node, ()):
                    labels.append((0.0, -1, -1, 0.0, 0.0, -1, which))
                    heapq.heappush(queue, (extra[which], 0, next(ticket), len(labels) - 1))
                for number in index.outgoing[node]:
                    enter_edge(number, 0.0, 0.0, number, -1)
            else:
                history: tuple[str, ...] = ()
                for edge_id in (*origin.via, origin.edge_id):
                    history = table.advance(history, edge_id)
                number = index.number[origin.edge_id]
                enter_edge(
                    number, 0.0, origin.offset_m, number if len(history) == 1 else history, -1
                )
        expanded = 0
        while queue:
            _, kind, _, at = heapq.heappop(queue)
            cost, state, number, _, _, _, which = labels[at]
            if kind == 0:
                path = self._assemble(labels, at, which, profile, depart_at)
                return RouteSearch(path, self._blocked(blocked), expanded)
            if cost > best[state]:
                continue
            expanded += 1
            node = index.end[number]
            for which in goal_nodes.get(node, ()):
                labels.append((cost, state, -1, 0.0, 0.0, at, which))
                heapq.heappush(queue, (cost + extra[which], 0, next(ticket), len(labels) - 1))
            if isinstance(state, int):
                for following in tables.following(number):
                    enter_edge(following, cost, 0.0, state_after(state, following), at)
            else:
                for following in index.outgoing[node]:
                    if self.network.turn_violation(state, ids[following], vehicle) is None:
                        enter_edge(following, cost, 0.0, state_after(state, following), at)
        return RouteSearch(None, self._blocked(blocked), expanded)

    def _assemble(
        self, labels: list, at: int, destination: int, profile: VehicleProfile, depart_at: datetime
    ) -> RoutePath:
        portions = []
        while at >= 0:
            _, _, number, start, stop, parent, _ = labels[at]
            if number >= 0:
                portions.append(EdgePortion(self.index.ids[number], start, stop))
            at = parent
        portions.reverse()
        return self._finished(portions, destination, profile, depart_at)

    def _finished(
        self, portions: Sequence[EdgePortion], destination: int, profile: VehicleProfile,
        depart_at: datetime,
    ) -> RoutePath:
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
            profile.name, tuple(portions), travelled, travelled / profile.assumed_speed_m_s,
            tuple(dict.fromkeys(unknown)), destination,
        )

    def _bidirectional(
        self, origins: Sequence[Endpoint], destinations: Sequence[Endpoint],
        profile: VehicleProfile, tables: _VehicleTables, depart_at: datetime,
        allow_unknown: bool, avoid: frozenset[str], extra: Sequence[float],
    ) -> RouteSearch:
        """Meet in the middle. ``ahead`` is the cost to an edge's end, ``behind`` from it."""
        index, length = self.index, self.index.length
        least = _UNKNOWN if allow_unknown else _ALLOWED
        skipped = {index.number[e] for e in avoid if e in index.number}

        def usable(number: int) -> bool:
            return tables.access[number] >= least and number not in skipped

        ahead: dict[int, float] = {}
        behind: dict[int, float] = {}
        came: dict[int, tuple[int, float]] = {}
        goes: dict[int, tuple[int, float, int]] = {}
        front: list[tuple[float, int]] = []
        back: list[tuple[float, int]] = []
        best, meeting = math.inf, -1
        direct: tuple[int, float, float, int] | None = None
        ends: dict[int, list[tuple[float, int]]] = {}
        for which, end in enumerate(destinations):
            assert isinstance(end, EdgePoint)
            number = index.number[end.edge_id]
            if usable(number):
                stop = min(end.offset_m, length[number])
                ends.setdefault(number, []).append((stop, which))
                for before in tables.preceding(number):
                    cost = stop + extra[which]
                    if usable(before) and cost < behind.get(before, math.inf):
                        behind[before], goes[before] = cost, (number, stop, which)
                        heapq.heappush(back, (cost, before))
        for origin in origins:
            assert isinstance(origin, EdgePoint)
            number = index.number[origin.edge_id]
            if not usable(number):
                continue
            for stop, which in ends.get(number, ()):
                cost = stop - origin.offset_m + extra[which]
                if stop >= origin.offset_m and cost < best:
                    best, direct = cost, (number, origin.offset_m, stop, which)
            cost = max(length[number], origin.offset_m) - origin.offset_m
            if cost < ahead.get(number, math.inf):
                ahead[number], came[number] = cost, (-1, origin.offset_m)
                heapq.heappush(front, (cost, number))
        expanded = 0
        while front and back and front[0][0] + back[0][0] < best:
            forward = front[0][0] <= back[0][0]
            cost, number = heapq.heappop(front if forward else back)
            known, other = (ahead, behind) if forward else (behind, ahead)
            if cost > known[number]:
                continue
            expanded += 1
            if number in other and cost + other[number] < best:
                best, meeting = cost + other[number], number
            if forward:
                for following in tables.following(number):
                    total = cost + length[following]
                    if usable(following) and total < ahead.get(following, math.inf):
                        ahead[following], came[following] = total, (number, 0.0)
                        heapq.heappush(front, (total, following))
                        if following in behind and total + behind[following] < best:
                            best, meeting = total + behind[following], following
            else:
                total = cost + length[number]
                for before in tables.preceding(number):
                    if usable(before) and total < behind.get(before, math.inf):
                        behind[before], goes[before] = total, (number, length[number], -1)
                        heapq.heappush(back, (total, before))
                        if before in ahead and total + ahead[before] < best:
                            best, meeting = total + ahead[before], before
        if meeting < 0:
            if direct is None:
                return RouteSearch(None, (), expanded)
            number, offset, stop, which = direct
            portions = [EdgePortion(index.ids[number], offset, stop)]
            return RouteSearch(
                self._finished(portions, which, profile, depart_at), (), expanded
            )
        portions, number = [], meeting
        while number >= 0:
            before, offset = came[number]
            portions.append(
                EdgePortion(index.ids[number], offset, max(length[number], offset))
            )
            number = before
        portions.reverse()
        number, which = meeting, -1
        while which < 0:
            number, stop, which = goes[number]
            portions.append(EdgePortion(index.ids[number], 0.0, stop))
        return RouteSearch(self._finished(portions, which, profile, depart_at), (), expanded)

    def alternatives(
        self,
        origins: Sequence[Endpoint],
        destinations: Sequence[Endpoint],
        profile: VehicleProfile,
        *,
        depart_at: datetime,
        limit: int = 3,
        allow_unknown: bool = False,
        max_stretch: float = 1.6,
    ) -> list[RoutePath]:
        """The shortest path plus others that skip a different third of it.

        The core tries every edge in turn, which is exact but slow on long city
        routes. Every path returned obeys the same rules.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")

        def search(avoid: frozenset[str]) -> RoutePath | None:
            return self.route(
                origins, destinations, profile, depart_at=depart_at,
                allow_unknown=allow_unknown, avoid=avoid,
            ).path

        first = search(frozenset())
        if first is None:
            return []
        found = {first.edge_ids: first}
        inner = first.portions[1:-1]
        travelled = first.portions[0].length_m if first.portions else 0.0
        thirds: tuple[list[str], ...] = ([], [], [])
        for portion in inner:
            share = (travelled + portion.length_m / 2) / max(first.distance_m, 1e-9)
            thirds[min(2, int(share * 3))].append(portion.edge_id)
            travelled += portion.length_m
        for part in (thirds[1], thirds[0], thirds[2]):
            if len(found) >= limit or not part:
                continue
            other = search(frozenset(part))
            if other is not None and other.distance_m <= max_stretch * first.distance_m:
                found.setdefault(other.edge_ids, other)
        return sorted(found.values(), key=lambda p: (p.distance_m, p.edge_ids))[:limit]


# --- Stopping and walking -------------------------------------------------------------


class StopConcern(Code):
    """Why a place is a poor stop. No open map says where stopping is allowed."""

    FAST_ROAD = "fast_road"
    BRIDGE_OR_TUNNEL = "bridge_or_tunnel"
    NEAR_JUNCTION = "near_junction"
    NARROW = "narrow"


_FAST = frozenset({"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"})


def stop_concerns(
    network: RestrictedNetwork, point: EdgePoint, *, junction_m: float = 10.0
) -> tuple[StopConcern, ...]:
    """Mapped reasons not to stop at ``point``. An empty result is not permission."""
    rule, edge = network.rules[point.edge_id], network.edges[point.edge_id]
    found = []
    if rule.road_class in _FAST:
        found.append(StopConcern.FAST_ROAD)
    if rule.structure in ("bridge", "tunnel"):
        found.append(StopConcern.BRIDGE_OR_TUNNEL)
    if rule.width_m is not None and rule.width_m < 3.0:
        found.append(StopConcern.NARROW)
    for node, gap in (
        (edge.start_node, point.offset_m), (edge.end_node, edge.length_m - point.offset_m)
    ):
        ways = {network.way_id(e) for e in network.outgoing(node) if network.edges[e].length_m > 0}
        if gap < junction_m and len(network.outgoing(node)) > 2 and len(ways) > 1:
            found.append(StopConcern.NEAR_JUNCTION)
            break
    return tuple(found)


@dataclass(frozen=True, slots=True)
class RideAndWalk:
    """A ride, a stop and a walk. ``concerns`` lists what is known against the stop."""

    ride: RoutePath
    walk: RoutePath
    stop: EdgePoint
    concerns: tuple[StopConcern, ...]


def walk_costs(
    index: RoutingIndex, targets: Sequence[Endpoint], limit_m: float, *, allow_unknown: bool = False
) -> dict[int, float]:
    """Walking metres from the start of each edge to the nearest target."""
    tables = index.tables(PEDESTRIAN)
    least = _UNKNOWN if allow_unknown else _ALLOWED
    cost: dict[int, float] = {}
    queue: list[tuple[float, int]] = []

    def offer(number: int, value: float) -> None:
        if tables.access[number] >= least and value < min(limit_m, cost.get(number, math.inf)):
            cost[number] = value
            heapq.heappush(queue, (value, number))

    for target in targets:
        if isinstance(target, NodePoint):
            for number in index.incoming[index.nodes[target.node_id]]:
                offer(number, index.length[number])
        else:
            offer(index.number[target.edge_id], target.offset_m)
    while queue:
        value, number = heapq.heappop(queue)
        if value > cost[number]:
            continue
        for before in index.incoming[index.start[number]]:
            offer(before, value + index.length[before])
    return cost


def ride_and_walk(
    router: FastRouter,
    origins: Sequence[Endpoint],
    doors: Sequence[Endpoint],
    profile: VehicleProfile,
    *,
    depart_at: datetime,
    max_walk_m: float = 300.0,
    walk_factor: float = 3.0,
    allow_unknown: bool = False,
    max_stops: int = 40,
) -> RideAndWalk | None:
    """Best permitted combination of a ride and a final walk to one of ``doors``.

    A walked metre counts ``walk_factor`` ridden metres. Stops on fast roads, bridges
    and in tunnels are never proposed. Both parts are ordinary permitted paths.
    """
    if profile.vehicle_class is VehicleClass.PEDESTRIAN:
        raise ValueError("ride_and_walk needs a vehicle; use route() to walk all the way")
    index, network = router.index, router.network
    costs = walk_costs(index, doors, max_walk_m, allow_unknown=allow_unknown)
    tables = index.tables(profile)
    least = _UNKNOWN if allow_unknown else _ALLOWED
    choices: list[tuple[float, EdgePoint, tuple[StopConcern, ...]]] = []
    for number, walk in costs.items():
        edge_id = index.ids[number]
        # Walking may start along this street or its opposite direction.
        for riding in (number, *index.incoming[index.start[number]]):
            if tables.access[riding] < least or index.length[riding] == 0:
                continue
            offset = 0.0 if riding == number else index.length[riding]
            point = EdgePoint(index.ids[riding], offset)
            concerns = stop_concerns(network, point)
            if {StopConcern.FAST_ROAD, StopConcern.BRIDGE_OR_TUNNEL} & set(concerns):
                continue
            choices.append((walk, point, concerns))
        del edge_id
    for door in doors:
        if isinstance(door, EdgePoint):
            number = index.number[door.edge_id]
            if tables.access[number] >= least:
                concerns = stop_concerns(network, door)
                if not {StopConcern.FAST_ROAD, StopConcern.BRIDGE_OR_TUNNEL} & set(concerns):
                    choices.append((0.0, door, concerns))
    unique: dict[tuple[str, float], tuple[float, EdgePoint, tuple[StopConcern, ...]]] = {}
    for walk, point, concerns in sorted(choices, key=lambda c: (c[0], c[1].edge_id, c[1].offset_m)):
        unique.setdefault((point.edge_id, point.offset_m), (walk, point, concerns))
    stops = list(unique.values())[:max_stops]
    if not stops:
        return None
    ride = router.route(
        origins, [p for _, p, _ in stops], profile, depart_at=depart_at,
        allow_unknown=allow_unknown, arrival_cost_m=[w * walk_factor for w, _, _ in stops],
    ).path
    if ride is None:
        return None
    _, stop, concerns = stops[ride.destination_index]
    arrive = depart_at + timedelta(seconds=ride.assumed_duration_s)
    walk_path = router.route(
        both_directions(index, stop), doors, PEDESTRIAN, depart_at=arrive,
        allow_unknown=allow_unknown,
    ).path
    return None if walk_path is None else RideAndWalk(ride, walk_path, stop, concerns)


def both_directions(index: RoutingIndex, point: EdgePoint) -> list[Endpoint]:
    """The same place on both directions of a street, for somebody on foot."""
    number = index.number[point.edge_id]
    line = index.network.edges[point.edge_id].coordinates
    found: list[Endpoint] = [point]
    for other in index.outgoing[index.end[number]]:
        edge = index.network.edges[index.ids[other]]
        if index.end[other] == index.start[number] and edge.coordinates == line[::-1]:
            found.append(EdgePoint(edge.edge_id, max(0.0, edge.length_m - point.offset_m)))
    return found


def rule_basis(network: RestrictedNetwork, path: RoutePath) -> Mapping[str, float]:
    """Metres of a path by what its permission rests on: a tag or a class default."""
    totals: dict[str, float] = {}
    for portion in path.portions:
        basis = network.rules[portion.edge_id].provenance.rpartition("; ")[2] or "unspecified"
        totals[basis] = totals.get(basis, 0.0) + portion.length_m
    return totals


def snap(
    index: RoutingIndex, latitude: float, longitude: float, profile: VehicleProfile,
    *, radius_m: float = 60.0, heading_deg: float | None = None, allow_unknown: bool = True,
) -> list[EdgePoint]:
    """Directed places on the nearest usable street, for routing from or to a point."""
    from ..lastmile._geometry import bearing_at, heading_difference

    tables = index.tables(profile)
    least = _UNKNOWN if allow_unknown else _ALLOWED
    hits = [
        h for h in index.locator.near(latitude, longitude, radius_m)
        if tables.access[index.number[h.edge_id]] >= least
    ]
    if heading_deg is not None:
        hits = [
            h for h in hits
            if heading_difference(
                bearing_at(index.network.edges[h.edge_id], h.offset_m), heading_deg
            ) <= 60
        ]
    if not hits:
        return []
    return [
        EdgePoint(h.edge_id, h.offset_m) for h in hits if h.distance_m <= hits[0].distance_m + 0.5
    ]


__all__ = [
    "ALGORITHMS", "BlockedEdge", "EdgeLocator", "FastRouter", "RideAndWalk", "RoadHit",
    "RoutingIndex", "StopConcern", "both_directions", "ride_and_walk", "rule_basis", "snap",
    "stop_concerns", "walk_costs",
]
