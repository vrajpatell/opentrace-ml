"""Random fictional societies for exercising rankers and routers.

The customer's choice follows a rule written in this file, so results show that
training, splitting and calibration work. They say nothing about real riders.
Labels include a per-site gate preference that no feature reveals directly; only
its trace in *earlier* arrivals is visible, as in a real deployment.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise

from ..hmm_matching import RoadEdge
from ._geometry import from_xy
from .access import AccessReport, ReportSource
from .address import AddressParts
from .contracts import (
    Access,
    DecisionStatus,
    LocationObservation,
    ObservationSource,
    Purpose,
    VehicleClass,
)
from .entrances import Entrance, EntranceDecision, EntranceRanker, EntranceSource, rank_entrances
from .network import Barrier, EdgeRules, RestrictedNetwork, RestrictionKind, TurnRestriction
from .ranker import RankingExample
from .router import EdgePoint, LastMileRouter
from .synthetic import IST, PROVENANCE

_ROAD = {
    VehicleClass.MOTORCYCLE: Access.ALLOWED,
    VehicleClass.CAR: Access.ALLOWED,
    VehicleClass.PEDESTRIAN: Access.ALLOWED,
}
_WALK = {
    VehicleClass.MOTORCYCLE: Access.PROHIBITED,
    VehicleClass.CAR: Access.PROHIBITED,
    VehicleClass.PEDESTRIAN: Access.ALLOWED,
}
_SIDES = ("South", "East", "North", "West")


@dataclass(frozen=True, slots=True)
class SimulatedSite:
    """A walled society inside a ring of streets, with 2-4 gates and some towers."""

    site_id: str
    network: RestrictedNetwork
    entrances: tuple[Entrance, ...]
    towers: tuple[str, ...]
    origin: tuple[float, float]
    #: Hidden from every feature; drives part of the true choice.
    preference: dict[str, float]


def simulate_site(site_id: str, rng: random.Random, opened: datetime) -> SimulatedSite:
    origin = (22.25 + rng.random() * 0.1, 73.13 + rng.random() * 0.1)
    width, height = rng.uniform(140, 380), rng.uniform(120, 300)
    corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    points = {f"corner{i}": c for i, c in enumerate(corners)}
    points["start"] = (-200.0, 0.0)
    gates = sorted(rng.sample(range(4), rng.randint(2, 4)))
    edges: list[RoadEdge] = []
    rules: list[EdgeRules] = []

    def add(edge_id: str, a: str, b: str, walk: bool = False, way: str | None = None) -> None:
        ends = (from_xy(*points[a], origin), from_xy(*points[b], origin))
        edges.append(RoadEdge(edge_id, a, b, ends))
        rules.append(
            EdgeRules(edge_id, _WALK if walk else _ROAD, way_id=way,
                      road_class="walkway" if walk else "road", provenance=PROVENANCE)
        )

    towers = tuple(f"tower{i}" for i in range(rng.randint(2, 5)))
    for name in towers:
        points[name] = (rng.uniform(25, width - 25), rng.uniform(25, height - 25))
    add("approach", "start", "corner0")
    entrances, barriers = [], []
    preference = {}
    # One side may be one-way, which makes a nearby gate a long ride.
    one_way = rng.choice([None, 0, 1, 2, 3])
    for side in range(4):
        a, b = corners[side], corners[(side + 1) % 4]
        stops = [f"corner{side}"]
        if side in gates:
            ratio = rng.uniform(0.2, 0.8)
            points[f"gate{side}"] = (a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1]))
            stops.append(f"gate{side}")
        stops.append(f"corner{(side + 1) % 4}")
        for first, second in pairwise(stops):
            add(f"{first}>{second}", first, second, way=f"side{side}")
            if side != one_way:
                add(f"{second}>{first}", second, first, way=f"side{side}")
        if side not in gates:
            continue
        gate = f"gate{side}"
        inside = tuple(p + 6 * d for p, d in zip(points[gate], ((0, 1), (-1, 0), (0, -1), (1, 0))[side]))
        points[f"inside{side}"] = (inside[0], inside[1])
        entry = f"entry{side}"
        add(entry, gate, f"inside{side}", walk=True)
        for tower in towers:
            add(f"{entry}>{tower}", f"inside{side}", tower, walk=True)
        barriers.append(Barrier(f"barrier{side}", (entry,), standing=Access.ALLOWED,
                                provenance=PROVENANCE))
        arrivals = [e for e in edges if e.end_node == gate]
        preference[f"{site_id}:{gate}"] = rng.gauss(0, 0.6)
        entrances.append(
            Entrance(
                f"{site_id}:{gate}", site_id, *from_xy(*points[gate], origin),
                frozenset({Purpose.DELIVERY}),
                tuple(EdgePoint(e.edge_id, e.length_m) for e in arrivals),
                rng.choice([EntranceSource.AUTHORIZED, EntranceSource.MAPPED]),
                opened - timedelta(days=rng.uniform(0, 150)), stopping=Access.ALLOWED,
                name=f"{_SIDES[side]} Gate", walk_node=gate, entry_edge_id=entry,
            )
        )
    network = RestrictedNetwork(
        edges, rules, graph_version=f"{site_id}/1", provenance=PROVENANCE, barriers=barriers,
        turn_data_complete=True, u_turn_nodes=[n for n in points if n.startswith("corner")],
    )
    return SimulatedSite(site_id, network, tuple(entrances), towers, origin, preference)


@dataclass(frozen=True, slots=True)
class SimulatedDecision:
    """One delivery: what the ranker saw and which gate the customer used."""

    site_id: str
    decided_at: datetime
    decision: EntranceDecision
    chosen_id: str
    nearest_id: str

    def example(self) -> RankingExample | None:
        """Training row, or ``None`` when only one gate was reachable."""
        ranked = self.decision.ranked
        if len(ranked) < 2:
            return None
        ids = [a.entrance_id for a in ranked]
        return RankingExample(
            f"{self.site_id}@{self.decided_at.isoformat()}", self.site_id, self.decided_at,
            tuple(a.features for a in ranked), ids.index(self.chosen_id), True,
        )


def simulate_decisions(
    *,
    sites: int,
    deliveries: int,
    seed: int = 0,
    start: datetime | None = None,
    days: float = 180.0,
    ranker: EntranceRanker | None = None,
) -> Iterator[SimulatedDecision]:
    """Yield deliveries site by site, each using only that site's earlier arrivals."""
    start = start or datetime(2026, 1, 1, 9, 0, tzinfo=IST)
    for number in range(sites):
        # Independent streams keep a site identical whatever the other settings are.
        rng = random.Random(f"{seed}:{number}")
        site = simulate_site(f"site{number:04d}", rng, start)
        history = {e.entrance_id: 0 for e in site.entrances}
        moments = sorted(rng.uniform(0, days) for _ in range(deliveries))
        for moment in moments:
            now = start + timedelta(days=moment)
            yield _simulate_one(site, rng, now, history, ranker)


def _simulate_one(
    site: SimulatedSite,
    rng: random.Random,
    now: datetime,
    history: dict[str, int],
    ranker: EntranceRanker | None,
) -> SimulatedDecision:
    tower = rng.choice(site.towers)
    network = site.network
    reports = []
    if rng.random() < 0.25:
        gate = rng.choice(sorted(network.barriers))
        if len(site.entrances) > 1:
            reports.append(
                AccessReport("closure", gate, False, now - timedelta(hours=1),
                             now + timedelta(hours=3), ReportSource.SOCIETY, "desk")
            )
    entrances = tuple(
        Entrance(
            e.entrance_id, e.destination_id, e.latitude, e.longitude, e.purposes, e.approaches,
            e.source, e.observed_at, e.stopping, e.name, e.walk_node, e.entry_edge_id,
            distinct_trips=history[e.entrance_id],
        )
        for e in site.entrances
    )
    router = LastMileRouter(network, now=now, reports=reports)
    origins = [EdgePoint("approach", 0.0)]
    common = {
        "destination_id": site.site_id, "purpose": Purpose.DELIVERY, "origins": origins,
        "depart_at": now, "walk_targets": (tower,),
    }
    # The customer's own rule: ride + walk effort, a hidden habit and randomness.
    options = rank_entrances(router, entrances, **common).ranked  # type: ignore[arg-type]

    def effort(assessment) -> float:
        ride = assessment.vehicle_path.distance_m
        walk = assessment.walk_path.distance_m if assessment.walk_path else 0.0
        return (ride + 4.0 * walk) / 250

    utility = {
        a.entrance_id: -effort(a) + 2 * site.preference[a.entrance_id]
        - math.log(-math.log(rng.uniform(1e-9, 1 - 1e-9))) * 0.5
        for a in options
    }
    chosen = max(sorted(utility), key=utility.__getitem__)
    where = {e.entrance_id: (e.latitude, e.longitude) for e in entrances}
    # Pins: mostly at the tower, sometimes at the used gate, sometimes far off.
    kind, noise = rng.random(), rng.uniform(5, 30)
    if kind < 0.6:
        base = network.nodes[tower]
    elif kind < 0.9:
        base = where[chosen]
    else:
        base, noise = network.nodes[tower], 120.0
    latitude, longitude = from_xy(rng.gauss(0, noise), rng.gauss(0, noise), base)
    pin = LocationObservation(latitude, longitude, max(5.0, min(noise, 40.0) * 1.51), now,
                              ObservationSource.CUSTOMER_PIN)
    gate_name = None
    if rng.random() < 0.25:
        named = chosen if rng.random() < 0.85 else rng.choice(sorted(where))
        gate_name = next(e.name for e in entrances if e.entrance_id == named)
    address = AddressParts("", gate=gate_name)
    decision = rank_entrances(
        router, entrances, pin=pin, address=address, ranker=ranker, **common  # type: ignore
    )
    assert decision.status is not DecisionStatus.NO_PERMITTED_OPTION
    nearest = min(
        where,
        key=lambda i: (
            (where[i][0] - latitude) ** 2
            + ((where[i][1] - longitude) * math.cos(math.radians(latitude))) ** 2,
            i,
        ),
    )
    # Only now does this arrival become history for later deliveries.
    history[chosen] += 1
    return SimulatedDecision(site.site_id, now, decision, chosen, nearest)


def simulate_grid(size: int, rng: random.Random, *, spacing_m: float = 80.0) -> RestrictedNetwork:
    """A ``size`` x ``size`` street grid with random one-ways, bans and closed gates."""
    origin = (22.30, 73.18)
    edges: list[RoadEdge] = []
    rules: list[EdgeRules] = []
    restrictions: list[TurnRestriction] = []
    barriers: list[Barrier] = []
    for x in range(size):
        for y in range(size):
            for dx, dy in ((1, 0), (0, 1)):
                if x + dx >= size or y + dy >= size:
                    continue
                a, b = f"n{x}_{y}", f"n{x + dx}_{y + dy}"
                ends = [from_xy(x * spacing_m, y * spacing_m, origin),
                        from_xy((x + dx) * spacing_m, (y + dy) * spacing_m, origin)]
                roll = rng.random()
                for edge_id, start, end, line in (
                    (f"{a}>{b}", a, b, ends), (f"{b}>{a}", b, a, ends[::-1])
                ):
                    access = dict(_ROAD)
                    if roll < 0.08 or (roll < 0.2 and edge_id.startswith(b)):
                        access[VehicleClass.MOTORCYCLE] = Access.PROHIBITED
                    edges.append(RoadEdge(edge_id, start, end, tuple(line)))
                    rules.append(EdgeRules(edge_id, access, way_id=f"{a}|{b}",
                                           provenance=PROVENANCE))
                    if rng.random() < 0.03:
                        barriers.append(Barrier(f"gate:{edge_id}", (edge_id,),
                                                standing=Access.PROHIBITED,
                                                provenance=PROVENANCE))
    outgoing: dict[str, list[RoadEdge]] = {}
    for edge in edges:
        outgoing.setdefault(edge.start_node, []).append(edge)
    for edge in edges:
        for middle in outgoing[edge.end_node]:
            if middle.end_node == edge.start_node:
                continue
            if rng.random() < 0.06:
                restrictions.append(TurnRestriction(f"r{len(restrictions)}", RestrictionKind.NO,
                                                    (edge.edge_id, middle.edge_id)))
            for last in outgoing[middle.end_node]:
                if last.end_node != middle.start_node and rng.random() < 0.03:
                    path = (edge.edge_id, middle.edge_id, last.edge_id)
                    kind = RestrictionKind.ONLY if rng.random() < 0.15 else RestrictionKind.NO
                    restrictions.append(TurnRestriction(f"r{len(restrictions)}", kind, path))
    return RestrictedNetwork(
        edges, rules, graph_version=f"grid-{size}/1", provenance=PROVENANCE,
        restrictions=restrictions, barriers=barriers, turn_data_complete=True,
    )
