"""Access evidence, network rules and the restricted router."""

import random
from datetime import datetime, timedelta, timezone
from itertools import pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml import GeoPoint, RoadEdge, RoadHazard
from opentrace_ml.geo import haversine_distance_m
from opentrace_ml.lastmile import (
    CAR,
    PEDESTRIAN,
    SCOOTER,
    Access,
    AccessReport,
    Barrier,
    EdgePoint,
    EdgeRules,
    LastMileRouter,
    LocationObservation,
    NodePoint,
    ObservationSource,
    OpenWindow,
    ReasonCode,
    ReportSource,
    RestrictedNetwork,
    RestrictionKind,
    SegmentForecast,
    TravelTimeEvidence,
    TurnRestriction,
    VehicleClass,
    WeeklySchedule,
    attach_origin,
    decide_replan,
    rank_routes,
    resolve_access,
    rules_from_osm_tags,
    usable_traffic_ratio,
)
from opentrace_ml.lastmile._geometry import distance_m
from opentrace_ml.lastmile.router import approach_points
from opentrace_ml.lastmile.simulation import simulate_grid
from opentrace_ml.lastmile.synthetic import DEMO_NOW, IST, at, build_network, gate_report

INDIA = "Asia/Kolkata"

YES, NO, UNKNOWN = Access.ALLOWED, Access.PROHIBITED, Access.UNKNOWN
M = VehicleClass.MOTORCYCLE
OPEN = {M: YES, VehicleClass.CAR: YES, VehicleClass.PEDESTRIAN: YES}


def decide(reports=(), *, when=DEMO_NOW, now=DEMO_NOW, **options):
    return resolve_access("gate", at=when, now=now, vehicle=M, reports=reports, **options)


def report(number, is_open, minutes_ago, *, source=ReportSource.SOCIETY, who=None, hours=4.0):
    return gate_report(
        f"r{number}", "gate", is_open, observed=DEMO_NOW - timedelta(minutes=minutes_ago),
        hours=hours, source=source, reporter=who or f"p{number}",
    )


# --- Access --------------------------------------------------------------------------


def test_schedule_handles_midnight_weekdays_and_time_zones():
    night = WeeklySchedule((OpenWindow(frozenset({0}), "22:00", "02:00"),), INDIA)
    monday = datetime(2026, 3, 2, 0, 0, tzinfo=IST)
    assert not night.is_open(monday + timedelta(hours=1))  # belongs to Sunday night
    assert night.is_open(monday + timedelta(hours=22))
    assert night.is_open(monday + timedelta(hours=25, minutes=59))
    assert not night.is_open(monday + timedelta(hours=26))
    # The same instant in UTC: 16:30Z on Monday is 22:00 in Vadodara.
    assert night.is_open(datetime(2026, 3, 2, 16, 30, tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="timezone-aware"):
        night.is_open(datetime(2026, 3, 2, 22, 0))
    all_day = WeeklySchedule((OpenWindow(frozenset(range(7)), "00:00", "24:00"),), INDIA)
    assert all(all_day.is_open(monday + timedelta(hours=h)) for h in range(48))


@pytest.mark.parametrize("bad", ["9:00", "25:00", "24:01", "09:00:00", "noon"])
def test_malformed_clock_times_are_rejected(bad):
    with pytest.raises(ValueError):
        OpenWindow(frozenset({0}), bad, "10:00")


def test_report_precedence():
    schedule = WeeklySchedule((OpenWindow(frozenset(range(7)), "06:00", "23:00"),), INDIA)
    assert decide(schedule=schedule).access is YES
    assert decide([report(1, False, 10)], schedule=schedule).access is NO
    # Newest trusted report wins once the older one is outside the conflict window.
    assert decide([report(1, False, 60), report(2, True, 5)]).access is YES
    conflict = decide([report(1, False, 10), report(2, True, 5)])
    assert conflict.access is UNKNOWN
    assert conflict.reasons == (ReasonCode.CONFLICTING_REPORTS,)


def test_rider_reports_need_corroboration_and_never_open_a_closed_gate():
    rider = {"source": ReportSource.RIDER}
    one = decide([report(1, False, 5, **rider)], standing=YES)
    assert (one.access, one.reasons) == (UNKNOWN, (ReasonCode.REPORT_UNCONFIRMED,))
    repeated = [report(n, False, n, who="same", **rider) for n in range(1, 6)]
    assert decide(repeated, standing=YES).access is UNKNOWN
    assert decide([report(1, False, 5, **rider), report(2, False, 4, **rider)],
                  standing=YES).access is NO
    closed = WeeklySchedule((OpenWindow(frozenset(range(7)), "18:00", "20:00"),), INDIA)
    claims = [report(n, True, n, **rider) for n in range(1, 9)]
    assert decide(claims, schedule=closed).access is NO
    assert decide(claims).access is UNKNOWN


def test_expired_closure_is_not_evidence_of_an_open_gate():
    old = report(1, False, 600, hours=1)
    result = decide([old])
    assert result.access is UNKNOWN
    assert ReasonCode.CLOSURE_REPORT_EXPIRED in result.reasons


def test_reports_from_the_future_are_invisible_when_replaying_a_decision():
    late = report(1, False, -5)
    assert decide([late], standing=YES).access is YES
    assert decide([late], standing=YES, now=DEMO_NOW + timedelta(minutes=6),
                  when=DEMO_NOW + timedelta(minutes=6)).access is NO


@given(st.lists(
    st.tuples(st.booleans(), st.integers(0, 300), st.sampled_from(list(ReportSource)),
              st.integers(0, 3), st.floats(0.1, 12)),
    max_size=7,
), st.randoms(use_true_random=False))
def test_access_is_independent_of_report_order(rows, rng):
    reports = [
        report(n, is_open, minutes, source=source, who=f"p{who}", hours=hours)
        for n, (is_open, minutes, source, who, hours) in enumerate(rows)
    ]
    first = decide(reports)
    rng.shuffle(reports)
    assert decide(reports) == first


# --- Network -------------------------------------------------------------------------


def line(edge_id, a, b, nodes, access=OPEN, **rules):
    return (
        RoadEdge(edge_id, a, b, (nodes[a], nodes[b])),
        EdgeRules(edge_id, access, **rules),
    )


def build(items, **options):
    edges, rules = zip(*items)
    options.setdefault("turn_data_complete", True)
    return RestrictedNetwork(edges, rules, graph_version="t/1", provenance="test", **options)


SQUARE = {"a": at(0, 0), "b": at(100, 0), "c": at(100, 100), "d": at(0, 100)}


def test_vehicle_rules_take_the_strictest_evidence():
    nodes = SQUARE
    network = build([
        line("wide", "a", "b", nodes, width_m=3.0),
        line("narrow", "b", "c", nodes, width_m=1.2),
        line("steps", "c", "d", nodes, surface="steps"),
        line("path", "d", "a", nodes, road_class="footpath"),
        line("tagless", "a", "c", nodes, {}),
        line("hidden", "b", "d", nodes, unsupported_restrictions=("maxweight",)),
    ])
    assert network.mapped_access("wide", CAR)[0] is YES
    assert network.mapped_access("narrow", CAR) == (NO, ReasonCode.WIDTH_TOO_NARROW)
    assert network.mapped_access("narrow", SCOOTER)[0] is YES
    assert network.mapped_access("steps", SCOOTER) == (NO, ReasonCode.SURFACE_UNSUITABLE)
    assert network.mapped_access("steps", PEDESTRIAN)[0] is YES
    # Even an explicit "allowed" never puts a scooter on a footpath.
    assert network.mapped_access("path", SCOOTER) == (NO, ReasonCode.FOOT_ONLY_PATH)
    assert network.mapped_access("tagless", SCOOTER) == (UNKNOWN, ReasonCode.ACCESS_NOT_RECORDED)
    assert network.mapped_access("hidden", SCOOTER)[1] is ReasonCode.UNSUPPORTED_RESTRICTION


def test_network_rejects_inconsistent_topology():
    nodes = SQUARE
    good = line("ab", "a", "b", nodes)
    with pytest.raises(ValueError, match="same place"):
        build([good, (RoadEdge("bc", "b", "c", (nodes["d"], nodes["c"])), EdgeRules("bc", OPEN))])
    with pytest.raises(ValueError, match="consecutive"):
        build([good, line("cd", "c", "d", nodes)],
              restrictions=[TurnRestriction("r", RestrictionKind.NO, ("ab", "cd"))])
    with pytest.raises(ValueError, match="unknown edge"):
        build([good], barriers=[Barrier("g", ("nope",))])
    with pytest.raises(ValueError, match="unknown node"):
        build([good], u_turn_nodes=["nope"])


def test_network_document_round_trip():
    network = build_network()
    document = network.to_dict()
    copy = RestrictedNetwork.from_dict(document)
    assert copy.to_dict() == document
    with pytest.raises(ValueError, match="contract"):
        RestrictedNetwork.from_dict({**document, "contract": "lastmile/v2"})
    with pytest.raises(ValueError, match="Malformed"):
        RestrictedNetwork.from_dict({**document, "edges": [{"edge_id": "x"}]})


def test_osm_tags_stay_unknown_unless_the_evidence_is_explicit():
    def scooter(tags, **options):
        return rules_from_osm_tags("e", tags, **options).access.get(M, UNKNOWN)

    assert scooter({"highway": "residential"}) is UNKNOWN
    assert scooter({"highway": "residential"}, assume_default_access=True) is YES
    assert scooter({"highway": "footway"}, assume_default_access=True) is NO
    assert scooter({"highway": "service", "access": "private"}, assume_default_access=True) \
        is UNKNOWN
    assert scooter({"motor_vehicle": "no", "motorcycle": "yes"}) is YES
    assert scooter({"motor_vehicle": "no", "access": "yes"}) is NO
    rules = rules_from_osm_tags("e", {"highway": "primary", "motor_vehicle:conditional": "no @ x",
                                      "bridge": "yes", "layer": "1", "width": "wide"})
    assert rules.unsupported_restrictions == ("motor_vehicle:conditional", "width")
    assert (rules.structure, rules.level) == ("bridge", 1)


def test_from_osmnx_keeps_plans_unconfirmed_without_turn_data():
    class Graph:
        """The four attributes ``from_osmnx`` reads, as in an OSMnx MultiDiGraph."""

        def __init__(self):
            self.graph = {"crs": "epsg:4326"}

        class _Nodes(dict):
            def __call__(self, data=False):
                return self.items() if data else self.keys()

        nodes = _Nodes({1: {"x": 73.2, "y": 22.3}, 2: {"x": 73.201, "y": 22.3}})

        def edges(self, keys=False, data=False):
            for u, v in ((1, 2), (2, 1)):
                yield u, v, 0, {"highway": "residential", "osmid": 5, "length": 103.0}

    network = RestrictedNetwork.from_osmnx(Graph(), graph_version="osm/1",
                                           assume_default_access=True)
    assert len(network.edges) == 2
    assert not network.turn_data_complete
    assert "ODbL" in network.provenance
    assert {network.way_id(e) for e in network.edges} == {"5"}


# --- Router --------------------------------------------------------------------------


def route(network, start, end, profile=SCOOTER, reports=(), depart=DEMO_NOW, **options):
    router = LastMileRouter(network, now=DEMO_NOW, reports=reports)
    return router.route([start], [end], profile, depart_at=depart, **options)


def test_multi_edge_restriction_applies_across_the_whole_path():
    nodes = {**SQUARE, "e": at(200, 100)}
    items = [line("ab", "a", "b", nodes), line("bc", "b", "c", nodes), line("ce", "c", "e", nodes),
             line("ac", "a", "c", nodes)]
    ban = TurnRestriction("r", RestrictionKind.NO, ("ab", "bc", "ce"))
    network = build(items, restrictions=[ban])
    # From a, the direct a-c road avoids the ban; from the middle of ab nothing does.
    assert route(network, NodePoint("a"), NodePoint("e")).path.edge_ids == ("ac", "ce")
    assert route(network, EdgePoint("ab", 10), NodePoint("e")).path is None
    assert route(network, EdgePoint("ab", 10), NodePoint("c")).path is not None
    # A stop on bc must not launder the restriction.
    assert route(network, EdgePoint("bc", 50, ("ab",)), NodePoint("e")).path is None
    assert route(network, EdgePoint("bc", 50), NodePoint("e")).path is not None


def test_only_restriction_and_u_turn_rules():
    nodes = SQUARE
    items = [line("ab", "a", "b", nodes), line("ba", "b", "a", nodes, way_id="ab"),
             line("bc", "b", "c", nodes), line("bd", "b", "d", nodes)]
    only = TurnRestriction("r", RestrictionKind.ONLY, ("ab", "bc"))
    network = build(items, restrictions=[only])
    search = route(network, EdgePoint("ab", 0), NodePoint("d"))
    assert search.path is None
    assert ("bd", ReasonCode.TURN_MANDATORY) in [(b.edge_id, b.reason) for b in search.blocked]
    edges, rules = zip(*items)
    rules = [EdgeRules(r.edge_id, r.access, way_id="ab") if r.edge_id in ("ab", "ba") else r
             for r in rules]
    options = {"graph_version": "t", "provenance": "test", "turn_data_complete": True}
    plain = RestrictedNetwork(edges, rules, **options)
    assert route(plain, EdgePoint("ab", 50), EdgePoint("ba", 50)).path is None
    legal = RestrictedNetwork(edges, rules, u_turn_nodes=["b"], **options)
    assert route(legal, EdgePoint("ab", 50), EdgePoint("ba", 50)).path.edge_ids == ("ab", "ba")


def test_closure_applies_to_one_direction_and_the_stated_vehicles():
    network = build_network()
    closure = gate_report("c", "west-lane-1-fwd", False, observed=DEMO_NOW)
    ends = NodePoint("west500"), NodePoint("west300")
    assert route(network, *ends).path.edge_ids == ("west-lane-1-fwd",)
    # The legal way round over the flyover is long, but it is the only one left.
    around = route(network, *ends, reports=[closure]).path
    assert around.edge_ids[-2:] == ("flyover-fwd", "west-lane-2-rev")
    assert around.distance_m == pytest.approx(1120, abs=2)
    assert route(network, *ends[::-1], reports=[closure]).path.edge_ids == ("west-lane-1-rev",)
    cars_only = AccessReport(
        "c", "west-lane-1-fwd", False, DEMO_NOW, DEMO_NOW + timedelta(hours=1),
        ReportSource.AUTHORITY, "desk", vehicles=frozenset({VehicleClass.CAR}),
    )
    assert route(network, *ends, reports=[cars_only]).path.edge_ids == ("west-lane-1-fwd",)
    assert "west-lane-1-fwd" not in route(
        network, *ends, profile=CAR, reports=[cars_only]
    ).path.edge_ids


def test_gate_is_checked_at_arrival_not_at_departure():
    network = build_network()
    ends = NodePoint("nb300"), NodePoint("east-inside")
    # The east gate closes at 23:00; the check covers arrival plus a margin.
    for clock, expected in (((22, 50), YES), ((22, 59), UNKNOWN), ((23, 0), NO)):
        when = DEMO_NOW.replace(hour=clock[0], minute=clock[1])
        search = route(network, *ends, profile=PEDESTRIAN, depart=when)
        relaxed = route(network, *ends, profile=PEDESTRIAN, depart=when, allow_unknown=True)
        state = YES if search.path else UNKNOWN if relaxed.path else NO
        assert state is expected, clock


def test_unknown_edges_are_used_only_on_request_and_always_disclosed():
    nodes = SQUARE
    network = build([line("ab", "a", "b", nodes, {}), line("bc", "b", "c", nodes)])
    ends = NodePoint("a"), NodePoint("c")
    assert route(network, *ends).path is None
    path = route(network, *ends, allow_unknown=True).path
    assert path.unknown_edge_ids == ("ab",) and not path.confirmed
    with pytest.raises(ValueError, match="confirmed"):
        rank_routes(network, [path], at=DEMO_NOW)


def test_u_turn_loop_when_the_goal_lies_behind_the_rider():
    network = build_network()
    path = route(network, EdgePoint("sb-4", 100), EdgePoint("nb-3", 40)).path
    assert path.edge_ids == ("sb-4", "u-turn-south", "nb-2", "nb-3")
    behind = route(network, EdgePoint("west-lane-1-fwd", 150), EdgePoint("west-lane-1-fwd", 50))
    assert behind.path is None  # no legal way to come round again


def _legal(network, walk):
    """Restriction semantics written independently of ``TurnTable``."""
    for a, b in pairwise(walk):
        one, two = network.edges[a], network.edges[b]
        if one.start_node == two.end_node and network.way_id(a) == network.way_id(b):
            return False
    for size in range(2, len(walk) + 1):
        for i in range(len(walk) - size + 1):
            window = walk[i:i + size]
            if any(r.kind is RestrictionKind.NO and r.path == window
                   for r in network.restrictions):
                return False
    for i in range(1, len(walk)):
        required = {
            r.path[-1] for r in network.restrictions
            if r.kind is RestrictionKind.ONLY and walk[max(0, i - len(r.path) + 1):i] == r.path[:-1]
        }
        if required and walk[i] not in required:
            return False
    return True


def _cheapest_legal(network, start, end, limit_m, max_edges):
    """Depth-first enumeration of every legal walk within the limits.

    Edges are straight, so a walk that cannot reach ``end`` within the limit even
    in a straight line is cut without losing exactness.
    """
    allowed = {
        e for e in network.edges
        if network.rules[e].access[M] is YES and not network.barriers_on(e)
    }
    best = None
    stack = [((e,), network.length_m(e)) for e in network.outgoing(start) if e in allowed]
    while stack:
        walk, cost = stack.pop()
        node = network.edges[walk[-1]].end_node
        if cost + distance_m(network.nodes[node], network.nodes[end]) > limit_m + 0.01:
            continue
        if not _legal(network, walk):
            continue
        if node == end:
            best = cost if best is None else min(best, cost)
            continue
        if len(walk) < max_edges:
            stack += [((*walk, e), cost + network.length_m(e))
                      for e in network.outgoing(node) if e in allowed]
    return best


def _random_network(rng):
    """Up to five nodes with one-ways, bans, mandatory turns and a closed gate."""
    names = "abcde"
    cells = rng.sample([(x, y) for x in range(3) for y in range(3)], len(names))
    nodes = {
        n: at(100 * x + rng.uniform(-20, 20), 100 * y + rng.uniform(-20, 20))
        for n, (x, y) in zip(names, cells)
    }
    items = []
    for a in names:
        for b in names:
            if a != b and a + b != "ab" and rng.random() < 0.6:
                access = {M: rng.choice([YES, YES, YES, NO])}
                items.append(line(f"{a}{b}", a, b, nodes, access, way_id="".join(sorted(a + b))))
    ids = {i[0].edge_id: i[0] for i in items}
    restrictions = []
    for _ in range(rng.randrange(1, 9)):
        network = build(items, restrictions=restrictions)
        if not {"a", "b"} <= network.nodes.keys():
            break
        # Put each rule on the route that would win without it.
        best = route(network, NodePoint("a"), NodePoint("b")).path
        size = rng.choice([2, 3, 3])
        if best is None or len(best.edge_ids) < size:
            break
        start = rng.randrange(len(best.edge_ids) - size + 1)
        rule = best.edge_ids[start:start + size]
        kind = RestrictionKind.NO
        others = [e for e in network.outgoing(ids[rule[-2]].end_node) if e != rule[-1]]
        if others and rng.random() < 0.3:
            kind, rule = RestrictionKind.ONLY, (*rule[:-1], rng.choice(others))
        restrictions.append(TurnRestriction(f"r{len(restrictions)}", kind, rule))
    barriers = [Barrier("g", (rng.choice(sorted(ids)),), standing=NO)] if rng.random() < 0.3 else []
    return items, restrictions, barriers


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 10**9))
def test_router_equals_exhaustive_search_on_small_networks(seed):
    rng = random.Random(seed)
    items, restrictions, barriers = _random_network(rng)
    network = build(items, restrictions=restrictions, barriers=barriers)
    if not {"a", "b"} <= network.nodes.keys():
        return
    path = route(network, NodePoint("a"), NodePoint("b")).path
    if path is None:
        assert _cheapest_legal(network, "a", "b", 1e9, 7) is None
    else:
        assert _legal(network, path.edge_ids)
        assert path.distance_m == pytest.approx(
            _cheapest_legal(network, "a", "b", path.distance_m, 99), abs=1e-6
        )
        router = LastMileRouter(network, now=DEMO_NOW)
        assert router.check_path(path.portions, SCOOTER, depart_at=DEMO_NOW) == ()

    # Order of the input never matters, even between equally long routes.
    rng.shuffle(items)
    again = build(items, restrictions=restrictions[::-1], barriers=barriers)
    assert route(again, NodePoint("a"), NodePoint("b")).path == path


def test_random_networks_make_every_rule_matter():
    """The comparison above proves nothing unless rules change its answers."""
    changed = {kind: 0 for kind in RestrictionKind}
    long_rules = 0
    for seed in range(400):
        items, restrictions, _ = _random_network(random.Random(seed))
        everything = build(items, restrictions=restrictions)
        if not {"a", "b"} <= everything.nodes.keys():
            continue
        ends = NodePoint("a"), NodePoint("b")
        answer = route(everything, *ends).path
        for kind in RestrictionKind:
            others = [r for r in restrictions if r.kind is not kind]
            changed[kind] += route(build(items, restrictions=others), *ends).path != answer
        short = [r for r in restrictions if len(r.path) == 2]
        long_rules += route(build(items, restrictions=short), *ends).path != answer
    assert min(changed.values()) >= 10 and long_rules >= 10, (changed, long_rules)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10**9))
def test_no_prohibited_traversal_on_random_street_grids(seed):
    rng = random.Random(seed)
    network = simulate_grid(5, rng)
    router = LastMileRouter(network, now=DEMO_NOW)
    start, end = rng.sample(sorted(network.nodes), 2)
    for path in router.alternatives([NodePoint(start)], [NodePoint(end)], SCOOTER,
                                    depart_at=DEMO_NOW):
        assert router.check_path(path.portions, SCOOTER, depart_at=DEMO_NOW) == ()
        assert _legal(network, path.edge_ids)
        assert sum(p.length_m for p in path.portions) == pytest.approx(path.distance_m)


def test_equal_length_routes_have_a_deterministic_winner():
    nodes = {"a": at(0, 0), "b": at(100, 0), "c": at(0, 100), "d": at(100, 100)}
    items = [line("ab", "a", "b", nodes), line("bd", "b", "d", nodes),
             line("ac", "a", "c", nodes), line("cd", "c", "d", nodes)]
    # Give both ways round exactly the same length.
    items = [(e, EdgeRules(r.edge_id, OPEN, length_override_m=100.0)) for e, r in items]
    winners = set()
    for seed in range(8):
        random.Random(seed).shuffle(items)
        winners.add(route(build(items), NodePoint("a"), NodePoint("d")).path.edge_ids)
    assert winners == {("ab", "bd")}


# --- Attaching positions -------------------------------------------------------------


def fix(x, y, accuracy=5.0, **options):
    return LocationObservation(*at(x, y), accuracy, DEMO_NOW, ObservationSource.DEVICE_GPS,
                               **options)


def test_origin_respects_heading_and_reports_ambiguous_carriageways():
    network = build_network()
    south = attach_origin(network, fix(6, 180, heading_deg=180, speed_m_s=6), SCOOTER)
    assert [o.edge_id for o in south.origins] == ["sb-4"]
    assert south.reasons == ()
    middle = attach_origin(network, fix(1, 180, accuracy=15), SCOOTER)
    assert ReasonCode.ORIGIN_ROAD_AMBIGUOUS in middle.reasons
    away = attach_origin(network, fix(600, 600), SCOOTER)
    assert away.origins == () and away.reasons == (ReasonCode.ORIGIN_OFF_NETWORK,)
    # Under the flyover, a scooter heading south is on the arterial.
    under = attach_origin(network, fix(6, 201, heading_deg=180, speed_m_s=6), SCOOTER)
    assert [o.edge_id for o in under.origins] == ["sb-4"]


def test_a_stop_across_the_divider_is_not_an_approach():
    network = build_network()
    east_gate = approach_points(network, *at(-16, 280), SCOOTER, drives_on_left=True)
    assert {p.edge_id for p in east_gate} == {"nb-2", "nb-3", "nb-4"}


# --- Regression: candidate search at the fixture's latitude --------------------------


@settings(max_examples=60, deadline=None)
@given(st.floats(-250, 200), st.floats(-150, 700), st.floats(5, 120))
def test_candidate_lookup_equals_brute_force_in_vadodara(x, y, radius):
    """Pins the shared index at this latitude while PR 31 changes it near the date line."""
    network = build_network().road_network
    point = GeoPoint(*at(x, y), 0.0)
    found = {c.edge.edge_id for c in network.candidates(point, radius, len(network.edges))}

    def gap(edge):
        (a, b), steps = edge.coordinates, 400
        return min(
            haversine_distance_m(
                point, GeoPoint(a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps, 0)
            )
            for i in range(steps + 1)
        )

    for edge in network.edges:
        distance = gap(edge)
        if abs(distance - radius) > 2.0:
            assert (edge.edge_id in found) is (distance < radius), edge.edge_id


# --- Ranking and replanning ----------------------------------------------------------


def two_routes():
    network = build_network()
    router = LastMileRouter(network, now=DEMO_NOW)
    paths = router.alternatives([NodePoint("mill-east")], [NodePoint("sb350")], SCOOTER,
                                depart_at=DEMO_NOW)
    assert sorted(p.edge_ids for p in paths) == [
        ("mill-2-rev", "mill-1-rev", "sb-2"),
        ("tamarind-1", "kite-galli-east-fwd", "kite-galli-west-fwd"),
    ]
    return network, router, paths


def test_hazards_reorder_only_permitted_paths():
    network, _, paths = two_routes()
    assert abs(paths[0].distance_m - paths[1].distance_m) < 1
    first = paths[0]
    middle = network.edges[first.edge_ids[1]]
    lat = sum(c[0] for c in middle.coordinates) / 2
    lon = sum(c[1] for c in middle.coordinates) / 2
    hazards = [RoadHazard("D40", lat, lon, 3, 3, 0.9, 0.8, 0.0, 9.0)] * 3
    ranked = rank_routes(network, paths, at=DEMO_NOW, hazards=hazards)
    assert ranked[0].path.edge_ids == paths[1].edge_ids


def test_traffic_counts_only_with_complete_applicable_forecasts():
    _, _, paths = two_routes()
    path = paths[0]
    hour = timedelta(hours=1)

    def forecasts(domain="vadodara", cadence=900.0, skip=0):
        return [SegmentForecast(e, 0.5, DEMO_NOW - hour, DEMO_NOW + hour, cadence, domain)
                for e in path.edge_ids[skip:]]

    def ratio(items):
        return usable_traffic_ratio(path, items, at=DEMO_NOW, required_domain="vadodara")

    assert ratio(forecasts()) == pytest.approx(0.5)
    assert ratio(forecasts(skip=1)) is None
    assert ratio(forecasts(domain="minneapolis-i94")) is None
    assert ratio(forecasts(cadence=86_400.0)) is None
    evidence = [TravelTimeEvidence(e, "scooter", 20, 50, False, "x", DEMO_NOW + hour)
                for e in path.edge_ids]
    network = build_network()
    assert rank_routes(network, [path], at=DEMO_NOW, travel_times=evidence)[0].travel_time_s is None


def test_replanning_has_hysteresis_but_always_leaves_a_closed_route():
    _, router, paths = two_routes()
    path = paths[0]
    longer = router.route([NodePoint("mill-east")], [NodePoint("sb100")], SCOOTER,
                          depart_at=DEMO_NOW).path

    def decide_on(remaining, candidate, using=router, **options):
        return decide_replan(using, remaining, candidate, SCOOTER, depart_at=DEMO_NOW, **options)

    assert not decide_on(path, paths[1]).switch
    assert decide_on(longer, path).switch
    recent = decide_on(longer, path, last_switch_at=DEMO_NOW - timedelta(seconds=20))
    assert (recent.switch, recent.reason) == (False, "switched_recently")
    closure = gate_report("c", path.edge_ids[0], False, observed=DEMO_NOW)
    closed = LastMileRouter(router.network, now=DEMO_NOW, reports=[closure])
    forced = decide_on(path, None, closed, last_switch_at=DEMO_NOW - timedelta(seconds=1))
    assert (forced.switch, forced.reason) == (True, "current_route_not_permitted")
