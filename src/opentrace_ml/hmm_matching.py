"""Hidden-Markov-model map matching (Newson and Krumm, 2009) on a road network.

The matcher needs no routing service: give it directed road edges with their
geometry, or build the network from an OSMnx graph. It implements the
:class:`opentrace_ml.MapMatcher` contract, so its output passes the same
validation as any other adapter and never publishes raw points.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from .geo import EARTH_RADIUS_M as _EARTH_RADIUS_M
from .geo import haversine_distance_m
from .map_matching import CallableMapMatcher, MapMatchResult, RawMapMatch
from .models import GeoPoint
from .trace import PreparedTrace

_GRID_DEGREES = 0.002


def _validate_coordinate(latitude: float, longitude: float) -> None:
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        raise ValueError("Edge coordinates must be finite")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Edge coordinates must be valid latitude/longitude pairs")


@dataclass(frozen=True, slots=True)
class RoadEdge:
    """A directed road edge; ``coordinates`` are (latitude, longitude) in travel order."""

    edge_id: str
    start_node: str
    end_node: str
    coordinates: tuple[tuple[float, float], ...]
    length_m: float = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.edge_id, str) or not self.edge_id.strip():
            raise ValueError("edge_id must be a non-empty string")
        if not self.start_node or not self.end_node:
            raise ValueError("Edges need start and end node IDs")
        points = tuple((float(lat), float(lon)) for lat, lon in self.coordinates)
        if len(points) < 2:
            raise ValueError("Edges need at least two coordinates")
        for lat, lon in points:
            _validate_coordinate(lat, lon)
        object.__setattr__(self, "coordinates", points)
        object.__setattr__(
            self,
            "length_m",
            sum(
                haversine_distance_m(GeoPoint(a[0], a[1], 0), GeoPoint(b[0], b[1], 0))
                for a, b in pairwise(points)
            ),
        )


@dataclass(frozen=True, slots=True)
class _Candidate:
    edge: RoadEdge
    offset_m: float
    distance_m: float
    latitude: float
    longitude: float


def _project(latitude: float, longitude: float, edge: RoadEdge) -> _Candidate:
    """Closest point on an edge using a local equirectangular projection."""
    scale = math.cos(math.radians(latitude))

    def xy(point: tuple[float, float]) -> tuple[float, float]:
        return (
            math.radians(point[1] - longitude) * scale * _EARTH_RADIUS_M,
            math.radians(point[0] - latitude) * _EARTH_RADIUS_M,
        )

    best: tuple[float, float, int, float] | None = None
    travelled = 0.0
    for index, (start, end) in enumerate(pairwise(edge.coordinates)):
        (x1, y1), (x2, y2) = xy(start), xy(end)
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / length_sq))
        px, py = x1 + t * dx, y1 + t * dy
        distance = math.hypot(px, py)
        segment = math.sqrt(length_sq)
        if best is None or distance < best[0]:
            best = (distance, travelled + t * segment, index, t)
        travelled += segment
    assert best is not None
    distance, offset, index, t = best
    start, end = edge.coordinates[index], edge.coordinates[index + 1]
    # Rescale the planar offset onto the geodesic edge length.
    offset = offset * edge.length_m / travelled if travelled else 0.0
    return _Candidate(
        edge,
        offset,
        distance,
        start[0] + t * (end[0] - start[0]),
        start[1] + t * (end[1] - start[1]),
    )


class RoadNetwork:
    """Directed road edges with a spatial index and bounded shortest paths."""

    def __init__(self, edges: Iterable[RoadEdge], *, bidirectional: bool = False) -> None:
        collected: list[RoadEdge] = []
        for edge in edges:
            if not isinstance(edge, RoadEdge):
                raise TypeError("RoadNetwork requires RoadEdge items")
            collected.append(edge)
            if bidirectional:
                collected.append(
                    RoadEdge(
                        f"{edge.edge_id}~reverse",
                        edge.end_node,
                        edge.start_node,
                        tuple(reversed(edge.coordinates)),
                    )
                )
        if not collected:
            raise ValueError("A road network needs at least one edge")
        identifiers = [edge.edge_id for edge in collected]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Edge IDs must be unique")
        self.edges: tuple[RoadEdge, ...] = tuple(collected)
        self._outgoing: dict[str, list[RoadEdge]] = defaultdict(list)
        self._grid: dict[tuple[int, int], list[RoadEdge]] = defaultdict(list)
        for edge in self.edges:
            self._outgoing[edge.start_node].append(edge)
            lats = [lat for lat, _ in edge.coordinates]
            lons = [lon for _, lon in edge.coordinates]
            for row in range(
                math.floor(min(lats) / _GRID_DEGREES), math.floor(max(lats) / _GRID_DEGREES) + 1
            ):
                for column in range(
                    math.floor(min(lons) / _GRID_DEGREES),
                    math.floor(max(lons) / _GRID_DEGREES) + 1,
                ):
                    self._grid[(row, column)].append(edge)

    @classmethod
    def from_osmnx(cls, graph: object) -> RoadNetwork:
        """Build directed edges from an OSMnx MultiDiGraph (``pip install '.[geo]'``).

        Edge IDs are ``"u-v-key"``. Two-way streets already appear as two
        directed edges in OSMnx graphs, so no reverse copies are added.
        """
        nodes = graph.nodes  # type: ignore[attr-defined]
        edges = []
        for u, v, key, data in graph.edges(keys=True, data=True):  # type: ignore[attr-defined]
            geometry = data.get("geometry")
            if geometry is not None:
                coordinates = tuple((lat, lon) for lon, lat in geometry.coords)
            else:
                coordinates = (
                    (nodes[u]["y"], nodes[u]["x"]),
                    (nodes[v]["y"], nodes[v]["x"]),
                )
            edges.append(RoadEdge(f"{u}-{v}-{key}", str(u), str(v), coordinates))
        return cls(edges)

    def candidates(self, point: GeoPoint, radius_m: float, limit: int) -> list[_Candidate]:
        """Closest projection on each edge within ``radius_m``, nearest first."""
        lat_cells = radius_m / 111_320.0 / _GRID_DEGREES
        lon_cells = lat_cells / max(math.cos(math.radians(point.latitude)), 1e-6)
        row = math.floor(point.latitude / _GRID_DEGREES)
        column = math.floor(point.longitude / _GRID_DEGREES)
        seen: set[str] = set()
        found: list[_Candidate] = []
        for r in range(row - math.ceil(lat_cells), row + math.ceil(lat_cells) + 1):
            for c in range(column - math.ceil(lon_cells), column + math.ceil(lon_cells) + 1):
                for edge in self._grid.get((r, c), ()):
                    if edge.edge_id in seen:
                        continue
                    seen.add(edge.edge_id)
                    candidate = _project(point.latitude, point.longitude, edge)
                    if candidate.distance_m <= radius_m:
                        found.append(candidate)
        found.sort(key=lambda item: (item.distance_m, item.edge.edge_id))
        return found[:limit]

    def node_distances(self, source: str, limit_m: float) -> dict[str, float]:
        """Dijkstra distances from ``source`` to nodes within ``limit_m``."""
        distances = {source: 0.0}
        queue = [(0.0, source)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance > distances.get(node, math.inf):
                continue
            for edge in self._outgoing.get(node, ()):
                total = distance + edge.length_m
                if total <= limit_m and total < distances.get(edge.end_node, math.inf):
                    distances[edge.end_node] = total
                    heapq.heappush(queue, (total, edge.end_node))
        return distances


def _logsumexp(values: Sequence[float]) -> float:
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(sum(math.exp(value - peak) for value in values))


class HMMMapMatcher:
    """Match a prepared trace with Viterbi decoding over nearby road edges.

    Emission log-likelihood is Gaussian in the GPS-to-road distance
    (``sigma_m``); transition log-likelihood is exponential in
    ``|route distance - great-circle distance|`` (``beta_m``), following Newson
    and Krumm (2009). Points with no edge within ``search_radius_m`` are
    reported unmatched and split the HMM into independent runs; a run also
    breaks when no candidate pair is reachable within the route-distance bound.
    Each match's confidence is its posterior probability from forward-backward
    smoothing within its run.

    GPS noise can place a later sample slightly behind an earlier one on the
    same edge; moves back by at most ``backward_tolerance_m`` (default
    ``2 * sigma_m``) count as standing still instead of forcing a U-turn.

    Defaults suit roughly 1-10 s sampling of consumer GPS. Increase ``beta_m``
    for sparse samples and ``sigma_m`` for noisy receivers.
    """

    def __init__(
        self,
        network: RoadNetwork,
        *,
        sigma_m: float = 4.07,
        beta_m: float = 3.0,
        search_radius_m: float = 50.0,
        max_candidates: int = 8,
        max_route_factor: float = 5.0,
        min_route_bound_m: float = 500.0,
        backward_tolerance_m: float | None = None,
    ) -> None:
        if not isinstance(network, RoadNetwork):
            raise TypeError("network must be a RoadNetwork")
        for name, value in (
            ("sigma_m", sigma_m),
            ("beta_m", beta_m),
            ("search_radius_m", search_radius_m),
            ("max_route_factor", max_route_factor),
            ("min_route_bound_m", min_route_bound_m),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int):
            raise TypeError("max_candidates must be an integer")
        if max_candidates < 1:
            raise ValueError("max_candidates must be at least 1")
        tolerance = 2 * sigma_m if backward_tolerance_m is None else backward_tolerance_m
        if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("backward_tolerance_m must be finite and non-negative")
        self.backward_tolerance_m = float(tolerance)
        self.network = network
        self.sigma_m = sigma_m
        self.beta_m = beta_m
        self.search_radius_m = search_radius_m
        self.max_candidates = max_candidates
        self.max_route_factor = max_route_factor
        self.min_route_bound_m = min_route_bound_m

    def _emission(self, candidate: _Candidate) -> float:
        return -0.5 * (candidate.distance_m / self.sigma_m) ** 2

    def _transitions(
        self, previous: list[_Candidate], current: list[_Candidate], gap_m: float
    ) -> list[list[float]]:
        bound = max(self.min_route_bound_m, gap_m * self.max_route_factor)
        table = []
        cache: dict[str, dict[str, float]] = {}
        for left in previous:
            row = []
            for right in current:
                same_edge = left.edge.edge_id == right.edge.edge_id
                if same_edge and right.offset_m >= left.offset_m - self.backward_tolerance_m:
                    route = max(0.0, right.offset_m - left.offset_m)
                else:
                    head = left.edge.length_m - left.offset_m
                    source = left.edge.end_node
                    if source not in cache:
                        cache[source] = self.network.node_distances(source, bound)
                    middle = cache[source].get(right.edge.start_node, math.inf)
                    route = head + middle + right.offset_m
                if route > bound:
                    row.append(-math.inf)
                else:
                    row.append(-abs(route - gap_m) / self.beta_m)
            table.append(row)
        return table

    def _decode(
        self,
        layers: list[list[_Candidate]],
        transitions: list[list[list[float]]],
    ) -> list[tuple[_Candidate, float]]:
        """Viterbi path plus posterior confidence for one connected run.

        ``transitions[i]`` links ``layers[i]`` to ``layers[i + 1]``. The caller
        guarantees every layer has at least one state reachable from the start.
        """
        count = len(layers)
        emissions = [[self._emission(c) for c in layer] for layer in layers]
        score = list(emissions[0])
        parents: list[list[int]] = []
        for i in range(1, count):
            step, back = [], []
            for j, emission in enumerate(emissions[i]):
                options = [score[k] + transitions[i - 1][k][j] for k in range(len(score))]
                best = max(range(len(options)), key=options.__getitem__)
                step.append(options[best] + emission)
                back.append(best)
            score = step
            parents.append(back)
        path = [max(range(len(score)), key=score.__getitem__)]
        for back in reversed(parents):
            path.append(back[path[-1]])
        path.reverse()
        forward = [list(emissions[0])]
        for i in range(1, count):
            previous = forward[-1]
            forward.append(
                [
                    emission
                    + _logsumexp(
                        [previous[k] + transitions[i - 1][k][j] for k in range(len(previous))]
                    )
                    for j, emission in enumerate(emissions[i])
                ]
            )
        backward = [[0.0] * len(layers[-1])]
        for i in range(count - 2, -1, -1):
            following = backward[0]
            backward.insert(
                0,
                [
                    _logsumexp(
                        [
                            transitions[i][k][j] + emissions[i + 1][j] + following[j]
                            for j in range(len(layers[i + 1]))
                        ]
                    )
                    for k in range(len(layers[i]))
                ],
            )
        decoded = []
        for i, choice in enumerate(path):
            joint = [f + b for f, b in zip(forward[i], backward[i])]
            posterior = math.exp(joint[choice] - _logsumexp(joint))
            decoded.append((layers[i][choice], min(1.0, max(posterior, 1e-6))))
        return decoded

    def raw_matches(self, trace: PreparedTrace) -> list[RawMapMatch]:
        """Return one RawMapMatch per trace point, in order."""
        points = trace.points
        layers = [
            self.network.candidates(point, self.search_radius_m, self.max_candidates)
            for point in points
        ]
        matches: list[RawMapMatch] = [RawMapMatch(i) for i in range(len(points))]
        run: list[int] = []
        tables: list[list[list[float]]] = []
        alive: list[float] = []

        def flush() -> None:
            if run:
                decoded = self._decode([layers[i] for i in run], tables)
                for index, (candidate, confidence) in zip(run, decoded):
                    matches[index] = RawMapMatch(
                        index,
                        GeoPoint(
                            candidate.latitude,
                            candidate.longitude,
                            points[index].timestamp_seconds,
                        ),
                        confidence,
                        candidate.edge.edge_id,
                    )
            run.clear()
            tables.clear()

        for index, layer in enumerate(layers):
            if not layer:
                flush()
                continue
            emissions = [self._emission(candidate) for candidate in layer]
            if run:
                gap = haversine_distance_m(points[run[-1]], points[index])
                table = self._transitions(layers[run[-1]], layer, gap)
                reached = [
                    emission + max(alive[k] + table[k][j] for k in range(len(alive)))
                    for j, emission in enumerate(emissions)
                ]
                if any(value > -math.inf for value in reached):
                    run.append(index)
                    tables.append(table)
                    alive = reached
                    continue
                # No road path explains this move: decode the finished run.
                flush()
            run.append(index)
            alive = emissions
        flush()
        return matches

    def match(self, trace: PreparedTrace) -> MapMatchResult:
        """Match a consented, pseudonymized trace; validated like any adapter."""
        if not isinstance(trace, PreparedTrace):
            raise TypeError("Map matchers require a PreparedTrace")
        matches = self.raw_matches(trace)
        return CallableMapMatcher(lambda _: matches).match(trace)
