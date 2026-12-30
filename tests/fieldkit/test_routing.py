"""The fast router must give the core router's answers, on every algorithm."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml.fieldkit import load_dataset
from opentrace_ml.fieldkit.routing import (
    ALGORITHMS,
    EdgeLocator,
    FastRouter,
    RoutingIndex,
    StopConcern,
    ride_and_walk,
    rule_basis,
    snap,
    stop_concerns,
)
from opentrace_ml.lastmile import (
    CAR,
    PEDESTRIAN,
    SCOOTER,
    AccessReport,
    EdgePoint,
    LastMileRouter,
    NodePoint,
    ReportSource,
)
from opentrace_ml.lastmile._geometry import from_xy
from opentrace_ml.lastmile.simulation import simulate_grid
from opentrace_ml.models import GeoPoint

NOW = datetime(2027, 1, 15, 7, 30, tzinfo=timezone.utc)  # 13:00 in India


def at(x, y):
    return from_xy(x, y, (22.3, 73.2))


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10**6), profile=st.sampled_from([SCOOTER, CAR, PEDESTRIAN]),
       allow_unknown=st.booleans(), with_report=st.booleans())
def test_every_algorithm_equals_the_core_search(seed, profile, allow_unknown, with_report):
    rng = random.Random(seed)
    network = simulate_grid(5, rng)
    ids = sorted(network.edges)
    reports = []
    if with_report:
        reports = [
            AccessReport(f"r{i}", rng.choice(ids), False, NOW, NOW + timedelta(hours=1),
                         ReportSource.AUTHORITY, "x")
            for i in range(6)
        ]
    core = LastMileRouter(network, now=NOW, reports=reports)
    index = RoutingIndex(network)

    def place():
        if rng.random() < 0.3:
            return NodePoint(rng.choice(sorted(network.nodes)))
        edge = rng.choice(ids)
        return EdgePoint(edge, rng.uniform(0, network.length_m(edge)))

    starts, ends = [place(), place()], [place(), place()]
    options = {"depart_at": NOW, "allow_unknown": allow_unknown}
    expected = core.route(starts, ends, profile, **options).path
    for name in ALGORITHMS:
        router = FastRouter(network, now=NOW, reports=reports, index=index, algorithm=name)
        found = router.route(starts, ends, profile, **options).path
        assert (found is None) == (expected is None)
        if found is not None:
            assert found.distance_m == pytest.approx(expected.distance_m, abs=1e-6)
            assert not core.check_path(found.portions, profile, **options)
            assert found.distance_m == pytest.approx(sum(p.length_m for p in found.portions))


def test_bidirectional_falls_back_when_rules_depend_on_time():
    town = load_dataset("synthetic_town")
    router = FastRouter(town.network, now=NOW, index=town.routing, algorithm="bidirectional")
    router.route([EdgePoint("mill-lane#0-", 5)], [EdgePoint("lake-road#0+", 5)], SCOOTER,
                 depart_at=NOW)
    assert router.used_algorithm == "astar"
    router.route([EdgePoint("mill-lane#0-", 5)], [EdgePoint("lake-road#0+", 5)], PEDESTRIAN,
                 depart_at=NOW)
    assert router.used_algorithm in ("astar", "bidirectional")


def test_locator_matches_the_core_candidate_search():
    town, rng = load_dataset("vadodara_demo"), random.Random(4)
    network, locator = town.network, EdgeLocator(town.network)
    box = town.box
    for _ in range(40):
        lat, lon = rng.uniform(box.south, box.north), rng.uniform(box.west, box.east)
        core = {
            c.edge.edge_id: c.distance_m
            for c in network.road_network.candidates(GeoPoint(lat, lon, 0), 60, len(network.edges))
            if c.edge.length_m > 0
        }
        mine = {h.edge_id: h.distance_m for h in locator.near(lat, lon, 60)}
        clear = {e for e, d in core.items() if d < 59.5}
        assert clear <= set(mine)
        for edge_id in clear:
            assert mine[edge_id] == pytest.approx(core[edge_id], abs=0.05)


def route(town, start, end, profile=SCOOTER, now=NOW, **options):
    router = FastRouter(town.network, now=now, index=town.routing)
    return router.route(
        snap(town.routing, *at(*start), profile), snap(town.routing, *at(*end), profile), profile,
        depart_at=now, **options,
    ).path


def roads(path):
    return list(dict.fromkeys(e.partition("#")[0] for e in path.edge_ids))


def test_town_rules():
    town = load_dataset("synthetic_town")
    # The banned right turn sends vehicles round by the east; walkers turn right.
    assert "east-road" in roads(route(town, (20, 0), (300, -100)))
    assert roads(route(town, (20, 0), (300, -100), PEDESTRIAN)) == ["station-road-east", "school-lane"]
    # Station Road is divided: no U-turn except at an opening.
    crossing = roads(route(town, (100, 0), (100, 14)))
    assert "opening-600" in crossing
    # The flyover passes over School Lane without joining it.
    flyover = route(town, (20, -120), (300, -60))
    assert "lake-road" in roads(flyover) or "east-road" in roads(flyover)
    # Potter Lane is 0.9 m wide: too narrow to ride, fine to walk.
    assert route(town, (20, 0), (750, 100)) is None
    assert route(town, (20, 0), (750, 100), PEDESTRIAN) is not None


def test_dead_ends_allow_turning_back():
    town = load_dataset("synthetic_town")
    assert roads(route(town, (160, 100), (0, 200), allow_unknown=True))[0].startswith("sunrise")


def test_scheduled_gate_opens_and_closes():
    town = load_dataset("synthetic_town")
    night = NOW + timedelta(hours=11)  # 00:00 in India
    assert route(town, (20, 0), (450, -190)) is not None
    assert route(town, (20, 0), (450, -190), now=night) is None


def test_reported_closure_applies_until_it_expires():
    town = load_dataset("synthetic_town")
    gate = "gate:sunrise-main:motorcycle"
    report = AccessReport("r", gate, False, NOW, NOW + timedelta(minutes=30),
                          ReportSource.SOCIETY, "guard")
    start = snap(town.routing, *at(20, 14), SCOOTER)
    end = snap(town.routing, *at(160, 140), SCOOTER)
    for depart, expected in ((NOW, False), (NOW + timedelta(hours=1), True)):
        router = FastRouter(town.network, now=NOW, reports=[report], index=town.routing)
        assert (router.route(start, end, SCOOTER, depart_at=depart).path is not None) is expected


def test_ride_and_walk_never_proposes_a_bad_stop():
    town = load_dataset("synthetic_town")
    router = FastRouter(town.network, now=NOW, index=town.routing)
    trip = ride_and_walk(
        router, snap(town.routing, *at(20, 0), SCOOTER),
        snap(town.routing, *at(750, 100), PEDESTRIAN), SCOOTER, depart_at=NOW,
    )
    assert trip is not None
    assert trip.ride.distance_m > 0 and trip.walk.distance_m <= 330
    assert not {StopConcern.FAST_ROAD, StopConcern.BRIDGE_OR_TUNNEL} & set(trip.concerns)
    core = LastMileRouter(town.network, now=NOW)
    assert not core.check_path(trip.ride.portions, SCOOTER, depart_at=NOW)
    assert not core.check_path(trip.walk.portions, PEDESTRIAN, depart_at=NOW)
    assert StopConcern.BRIDGE_OR_TUNNEL in stop_concerns(town.network, EdgePoint("flyover#0+", 400))
    with pytest.raises(ValueError):
        ride_and_walk(router, [], [], PEDESTRIAN, depart_at=NOW)


def test_alternatives_are_different_and_legal():
    town = load_dataset("vadodara_demo")
    router = FastRouter(town.network, now=NOW, index=town.routing)
    core, rng, several = LastMileRouter(town.network, now=NOW), random.Random(2), 0
    usable = [e for e, n in town.routing.number.items()
              if town.routing.tables(SCOOTER).access[n] == 2 and town.network.length_m(e) > 30]
    for _ in range(25):
        a, b = rng.sample(usable, 2)
        found = router.alternatives([EdgePoint(a, 1)], [EdgePoint(b, 1)], SCOOTER, depart_at=NOW)
        assert len({p.edge_ids for p in found}) == len(found)
        assert [p.distance_m for p in found] == sorted(p.distance_m for p in found)
        several += len(found) > 1
        for path in found:
            assert not core.check_path(path.portions, SCOOTER, depart_at=NOW)
            assert sum(rule_basis(town.network, path).values()) == pytest.approx(path.distance_m)
    assert several > 5


def test_closed_area_is_answered_without_searching_everything():
    town = load_dataset("synthetic_town")
    found = FastRouter(town.network, now=NOW, index=town.routing).route(
        [EdgePoint("mill-lane#0-", 5)], [EdgePoint("potter-lane#0+", 50)], SCOOTER, depart_at=NOW
    )
    assert found.path is None and found.expanded_states == 0


def test_bad_arguments():
    town = load_dataset("synthetic_town")
    with pytest.raises(ValueError, match="algorithm"):
        FastRouter(town.network, now=NOW, algorithm="guess")
    other = replace(town, manifest=town.manifest)
    assert other.network is town.network
    with pytest.raises(ValueError, match="another network"):
        FastRouter(simulate_grid(3, random.Random(0)), now=NOW, index=town.routing)
    router = FastRouter(town.network, now=NOW, index=town.routing)
    with pytest.raises(ValueError, match="arrival cost"):
        router.route([EdgePoint("mill-lane#0-", 5)], [EdgePoint("mill-lane#0-", 9)], SCOOTER,
                     depart_at=NOW, arrival_cost_m=[])
