"""Reading map data: OSM XML, conditional rules, gates, coordinate systems, layers."""

from __future__ import annotations

import gzip
import math
import random
import struct
from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml.fieldkit import conditional
from opentrace_ml.fieldkit.builder import (
    AccessRule,
    Attribute,
    RoadRecord,
    build_network,
    find_compounds,
)
from opentrace_ml.fieldkit.crs import from_wgs84, to_wgs84
from opentrace_ml.fieldkit.google_buildings import (
    DetectedBuilding,
    load_detections,
    parse_wkt_polygons,
    s2_token,
    save_detections,
)
from opentrace_ml.fieldkit.layers import Building, BuildingLayer, Gate, PointIndex
from opentrace_ml.fieldkit.osm import gate_access, read_osm, to_layers, way_rules
from opentrace_ml.fieldkit.overture_layers import access_rule, read_wkb
from opentrace_ml.fieldkit.prepare import from_osm, merge_buildings
from opentrace_ml.fieldkit.regions import REGIONS, GeoBox, region
from opentrace_ml.fieldkit.routing import FastRouter, both_directions
from opentrace_ml.lastmile import CAR, PEDESTRIAN, SCOOTER, Access, EdgePoint, VehicleClass
from opentrace_ml.lastmile._geometry import distance_m, from_xy, point_in_polygon

NOON = datetime(2027, 1, 13, 6, 30, tzinfo=timezone.utc)  # Wednesday 12:00 in India
ORIGIN = (22.3, 73.2)

# 1 --a-- 2 --b-- 3      way c leaves node 2 to the south, way d continues from 3 south.
# Node 6 is a gate on way e; way f crosses b on a bridge without a shared node.
_NODES = {
    1: (0, 0), 2: (100, 0), 3: (200, 0), 4: (100, -100), 5: (200, -100), 6: (0, 50), 7: (0, 100),
    8: (150, -40), 9: (150, 40), 10: (20, 60), 11: (40, 60), 12: (40, 80), 13: (20, 80),
}


def _osm(ways: str, relations: str = "", nodes: str = "") -> bytes:
    points = "".join(
        f'<node id="{i}" lat="{from_xy(*p, ORIGIN)[0]}" lon="{from_xy(*p, ORIGIN)[1]}"/>'
        for i, p in _NODES.items() if f'id="{i}"' not in nodes
    )
    return f'<osm version="0.6">{points}{nodes}{ways}{relations}</osm>'.encode()


def _way(number: int, refs: str, **tags: str) -> str:
    inner = "".join(f'<nd ref="{r}"/>' for r in refs.split())
    inner += "".join(f'<tag k="{k.replace("__", ":")}" v="{v}"/>' for k, v in tags.items())
    return f'<way id="{number}">{inner}</way>'


def _relation(number: int, members: str, **tags: str) -> str:
    inner = ""
    for member in members.split():
        role, kind, ref = member.split(":")
        inner += f'<member type="{kind}" ref="{ref}" role="{role}"/>'
    inner += "".join(
        f'<tag k="{k.replace("__", ":")}" v="{v}"/>' for k, v in {"type": "restriction", **tags}.items()
    )
    return f'<relation id="{number}">{inner}</relation>'


ROADS = (
    _way(1, "1 2", highway="residential") + _way(2, "2 3", highway="residential")
    + _way(3, "2 4", highway="residential") + _way(4, "3 5", highway="residential")
    + _way(5, "4 5", highway="residential")
)


def _network(tmp_path, ways: str = ROADS, relations: str = "", nodes: str = ""):
    path = tmp_path / "map.osm"
    path.write_bytes(_osm(ways, relations, nodes))
    layers = to_layers(read_osm(path))
    built = build_network(
        layers.roads, gates=layers.gates, turns=layers.turns, graph_version="t", provenance="test",
        country="IN", timezone="Asia/Kolkata",
    )
    return layers, built


def _ways(path) -> list[str]:
    """OSM way numbers along a path, without repeats."""
    names = [e.partition("#")[0] for e in path.edge_ids]
    return [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]


def _go(built, start: str, end: str, profile=SCOOTER, now=NOON, allow_unknown=False):
    """Ride from one road to a place on another, which may be reached from either end."""
    router = FastRouter(built.network, now=now)
    return router.route(
        [EdgePoint(start, 1.0)], both_directions(router.index, EdgePoint(end, 1.0)), profile,
        depart_at=now,
        allow_unknown=allow_unknown,
    ).path


def test_no_turn_relation_forces_the_detour(tmp_path):
    _, free = _network(tmp_path)
    assert _ways(_go(free, "w1#0+", "w3#0+")) == ["w1", "w3"]
    banned = _relation(1, "from:way:1 via:node:2 to:way:3", restriction="no_right_turn")
    _, built = _network(tmp_path, relations=banned)
    assert built.report.counts["turn_rules_placed"] == 1
    assert _go(built, "w1#0+", "w3#0+") is None or _ways(_go(built, "w1#0+", "w3#0+")) != ["w1", "w3"]
    assert _ways(_go(built, "w1#0+", "w3#0+", PEDESTRIAN)) == ["w1", "w3"]


def test_only_relation_and_exceptions(tmp_path):
    only = _relation(1, "from:way:1 via:node:2 to:way:3", restriction="only_right_turn")
    _, built = _network(tmp_path, relations=only)
    assert _ways(_go(built, "w1#0+", "w2#0+")) != ["w1", "w2"]
    exempt = _relation(
        1, "from:way:1 via:node:2 to:way:3", restriction="only_right_turn",
        **{"except": "motorcycle"},
    )
    _, built = _network(tmp_path, relations=exempt)
    assert _ways(_go(built, "w1#0+", "w2#0+")) == ["w1", "w2"]
    assert _ways(_go(built, "w1#0+", "w2#0+", CAR)) != ["w1", "w2"]


def test_via_way_relation_bans_only_the_whole_sequence(tmp_path):
    banned = _relation(1, "from:way:1 via:way:2 to:way:4", restriction="no_u_turn")
    _, built = _network(tmp_path, relations=banned)
    assert _ways(_go(built, "w1#0+", "w4#0+")) == ["w1", "w3", "w5", "w4"]
    assert _ways(_go(built, "w1#0+", "w2#0+")) == ["w1", "w2"]


def test_unreadable_relations_are_counted_not_guessed(tmp_path):
    relations = (
        _relation(1, "from:way:1 to:way:3", restriction="no_right_turn")
        + _relation(2, "from:way:1 via:node:2 to:way:3", restriction__conditional="no_right_turn @ x")
        + _relation(3, "from:way:1 via:node:2 to:way:99", restriction="no_right_turn")
    )
    layers, built = _network(tmp_path, relations=relations)
    assert layers.report["restrictions_not_read"] == 3
    assert not built.network.restrictions
    assert not built.network.turn_data_complete


def test_bridge_does_not_join_the_road_below(tmp_path):
    ways = ROADS + _way(9, "8 9", highway="residential", bridge="yes", layer="1")
    _, built = _network(tmp_path, ways)
    rule = built.network.rules["w9#0+"]
    assert (rule.level, rule.structure) == (1, "bridge")
    assert _go(built, "w1#0+", "w9#0+") is None


def test_one_way_binds_vehicles_but_not_walkers(tmp_path):
    ways = _way(1, "1 2", highway="residential", oneway="yes") + _way(3, "2 4", highway="residential")
    _, built = _network(tmp_path, ways)
    assert built.network.rules["w1#0-"].access[VehicleClass.MOTORCYCLE] is Access.PROHIBITED
    assert built.network.rules["w1#0-"].access[VehicleClass.PEDESTRIAN] is Access.ALLOWED
    assert _go(built, "w3#0-", "w1#0-") is None
    assert _go(built, "w3#0-", "w1#0-", PEDESTRIAN) is not None


def test_gates_split_roads_and_keep_their_own_access(tmp_path):
    gate = (
        f'<node id="6" lat="{from_xy(0, 50, ORIGIN)[0]}" lon="{from_xy(0, 50, ORIGIN)[1]}">'
        '<tag k="barrier" v="gate"/><tag k="foot" v="yes"/><tag k="motor_vehicle" v="no"/></node>'
    )
    ways = ROADS + _way(6, "1 6 7", highway="service", access="private")
    layers, built = _network(tmp_path, ways, nodes=gate)
    assert [g.gate_id for g in layers.gates] == ["gate:n6"]
    ends = sorted(e for e in built.network.edges if e.startswith("w6"))
    beyond = next(e for e in ends if built.network.edges[e].start_node == "gate:n6|b")
    assert _go(built, "w1#0-", beyond, allow_unknown=True) is None
    walk = _go(built, "w1#0-", beyond, PEDESTRIAN, allow_unknown=True)
    assert walk is not None and not walk.confirmed  # The road beyond is private.
    ring = tuple(from_xy(*_NODES[i], ORIGIN) for i in (10, 11, 12, 13))
    compounds, gates = find_compounds(
        built.network, built.gates, [Building("house", ring, "test")]
    )
    assert [c.building_ids for c in compounds] == [("house",)]
    assert gates[0].compound_id == compounds[0].compound_id


def test_untagged_gate_is_unknown_not_open():
    assert set(gate_access({"barrier": "gate"}).values()) == {Access.UNKNOWN}
    private = gate_access({"barrier": "gate", "access": "private", "foot": "yes"})
    assert private[VehicleClass.PEDESTRIAN] is Access.ALLOWED
    assert private[VehicleClass.CAR] is Access.UNKNOWN


def test_timed_ban_follows_the_clock_in_india(tmp_path):
    ways = ROADS.replace(
        '<way id="3">',
        '<way id="3"><tag k="motor_vehicle:conditional" v="no @ (Mo-Sa 08:00-20:00)"/>',
    )
    _, built = _network(tmp_path, ways)
    assert built.network.barriers
    night = datetime(2027, 1, 13, 17, 0, tzinfo=timezone.utc)  # 22:30 in India
    assert _ways(_go(built, "w1#0+", "w5#0+"))[1] == "w2"
    assert _ways(_go(built, "w1#0+", "w5#0+", now=night))[1] == "w3"
    assert _ways(_go(built, "w1#0+", "w5#0+", PEDESTRIAN))[1] == "w3"


@pytest.mark.parametrize(
    "tag", ["no @ (PH)", "no @ (Mo-Fr sunrise-sunset)", "delivery @ (10:00-12:00)", "no @ (Jan-Mar)",
            "no @ (weight>5)", "garbage"],
)
def test_unreadable_conditions_make_a_road_unknown(tag):
    rules = way_rules({"highway": "residential", "motor_vehicle:conditional": tag})
    assert all(r.unsupported and r.access is Access.UNKNOWN for r in rules)


def test_condition_windows_cross_midnight():
    windows = conditional.parse_windows("Fr 22:00-02:00")
    assert windows == [(4 * 1440 + 1320, 4 * 1440 + 1560)]
    schedule = conditional.open_outside(windows, "Asia/Kolkata")
    friday_night = datetime(2027, 1, 15, 18, 0, tzinfo=timezone.utc)  # Friday 23:30
    saturday = datetime(2027, 1, 15, 21, 0, tzinfo=timezone.utc)  # Saturday 02:30
    assert not schedule.is_open(friday_night)
    assert schedule.is_open(saturday)
    with pytest.raises(ValueError):
        conditional.open_outside(conditional.parse_windows("24/7"), "UTC")


@given(
    day=st.integers(0, 6), start=st.integers(0, 1439), length=st.integers(1, 1439),
    minute=st.integers(0, 7 * 1440 - 1),
)
def test_open_outside_is_the_exact_opposite(day, start, length, minute):
    closed = [(day * 1440 + start, day * 1440 + start + length)]
    schedule = conditional.open_outside(closed, "Asia/Kolkata")
    # 2027-01-11 is a Monday; India is 330 minutes ahead of UTC.
    when = datetime.fromtimestamp(
        datetime(2027, 1, 10, 18, 30, tzinfo=timezone.utc).timestamp() + minute * 60, timezone.utc
    )
    inside = any(a <= m < b for a, b in closed for m in (minute, minute + 7 * 1440))
    assert schedule.is_open(when) is not inside


def test_overture_access_rules():
    private = access_rule({"access_type": "allowed", "when": {"recognized": ["as_private"]}})
    assert private.access is Access.UNKNOWN
    one_way = access_rule({"access_type": "denied", "when": {"heading": "backward"}})
    assert (one_way.forward, one_way.backward) == (False, True)
    assert access_rule({"access_type": "denied", "when": {"mode": ["bus"]}}) is None
    tall = access_rule({"access_type": "denied", "when": {"vehicle": [{"dimension": "height"}]}})
    assert tall.unsupported and tall.access is Access.UNKNOWN
    part = access_rule({"access_type": "denied", "when": None, "between": [0.25, None]})
    assert (part.start, part.stop) == (0.25, 1.0)


def test_rules_on_part_of_a_road_split_it():
    record = RoadRecord(
        "r", (from_xy(0, 0, ORIGIN), from_xy(100, 0, ORIGIN)), (("a", 0.0), ("b", 1.0)),
        "residential", "w", "test",
        rules=(AccessRule(Access.PROHIBITED, frozenset({VehicleClass.CAR}), start=0.4, stop=0.6),),
        levels=(Attribute(1, 0.4, 0.6),),
    )
    network = build_network([record], graph_version="t", provenance="test").network
    middle = [e for e, r in network.rules.items() if r.level == 1]
    assert len(middle) == 2
    assert sum(network.edges[e].length_m for e in middle) == pytest.approx(40, abs=0.5)
    assert all(network.rules[e].access[VehicleClass.CAR] is Access.PROHIBITED for e in middle)


def test_osm_dataset_keeps_doors_numbers_and_box(tmp_path):
    door = (
        f'<node id="11" lat="{from_xy(40, 60, ORIGIN)[0]}" lon="{from_xy(40, 60, ORIGIN)[1]}">'
        '<tag k="entrance" v="main"/></node>'
    )
    ways = ROADS + _way(20, "10 11 12 13 10", building="house", addr__housenumber="B-12")
    path = tmp_path / "map.osm.gz"
    path.write_bytes(gzip.compress(_osm(ways, nodes=door)))
    corner, far = from_xy(-50, -150, ORIGIN), from_xy(250, 150, ORIGIN)
    box = GeoBox(corner[1], corner[0], far[1], far[0])
    data = from_osm(path, "tiny", box, version="2027-01-01", retrieved_at=NOON)
    assert data.house_numbers == {"w20": "B-12"}
    assert [d.building_id for d in data.doors] == ["w20"]
    assert "OpenStreetMap contributors" in data.manifest.attribution


def test_entities_in_osm_files_are_refused(tmp_path):
    path = tmp_path / "evil.osm"
    path.write_text('<!DOCTYPE x [<!ENTITY a "b">]><osm><node id="1" lat="1" lon="1"/></osm>')
    with pytest.raises(Exception, match="(?i)entit|dtd|forbidden"):
        read_osm(path)


@given(st.floats(8, 35), st.floats(69, 89))
def test_utm_round_trip_and_scale(latitude, longitude):
    epsg = 32600 + int((longitude + 180) // 6) + 1
    x, y = from_wgs84(latitude, longitude, epsg)
    back = to_wgs84(x, y, epsg)
    assert distance_m(back, (latitude, longitude)) < 0.01
    x2, y2 = from_wgs84(latitude + 0.001, longitude, epsg)
    assert math.dist((x, y), (x2, y2)) == pytest.approx(110.8, rel=0.005)


def test_utm_known_point():
    # Checked against PROJ 9 (pyproj) to a tenth of a millimetre.
    assert from_wgs84(22.3, 73.18, 32643) == pytest.approx((312513.1519, 2467163.5511), abs=1e-3)
    assert all(32642 <= r.utm_epsg <= 32644 for r in REGIONS.values() if r.country == "IN")
    assert set(REGIONS) >= {"vadodara", "ahmedabad", "bengaluru", "mumbai", "hyderabad", "pune",
                            "delhi"}
    with pytest.raises(ValueError):
        from_wgs84(22.3, 73.18, 24378)
    with pytest.raises(ValueError):
        region("atlantis")


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10**6))
def test_building_layer_equals_a_full_scan(seed):
    rng = random.Random(seed)
    items = []
    for i in range(60):
        x, y, w, h = rng.uniform(0, 600), rng.uniform(0, 600), rng.uniform(5, 200), rng.uniform(5, 40)
        ring = tuple(from_xy(x + a, y + b, ORIGIN) for a, b in ((0, 0), (w, 0), (w, h), (0, h)))
        items.append(Building(f"b{i:02d}", ring, "test", None if i % 2 else 0.8))
    layer = BuildingLayer.build(items)
    here = from_xy(rng.uniform(-50, 850), rng.uniform(-50, 700), ORIGIN)
    radius = rng.uniform(1, 150)
    exact = {b.building_id for b in items if b.distance_m(*here) <= radius}
    near = {b.building_id for b in items if abs(b.distance_m(*here) - radius) < 0.05}
    found = {b.building_id for b, _ in layer.within(*here, radius)}
    assert found - near == exact - near
    assert {b.building_id for b in layer.containing(*here)} - near <= {
        b.building_id for b in items if point_in_polygon(here, b.ring) or b.distance_m(*here) < 0.05
    }


def test_point_index_and_layer_validation():
    index = PointIndex([("a", 22.3, 73.2), ("b", 22.3005, 73.2)])
    assert [k for k, _ in index.within(22.3, 73.2, 60)] == ["a", "b"]
    assert [k for k, _ in index.within(22.3, 73.2, 50)] == ["a"]
    ring = tuple(from_xy(x, y, ORIGIN) for x, y in ((0, 0), (9, 0), (9, 9)))
    with pytest.raises(ValueError, match="unique"):
        BuildingLayer.build([Building("x", ring, "t"), Building("x", ring, "t")])
    with pytest.raises(ValueError):
        Gate("g", 91, 0)


def _square(x: float, y: float, size: float, name: str, confidence: float | None = None):
    corners = ((0, 0), (size, 0), (size, size), (0, size))
    return Building(name, tuple(from_xy(x + a, y + b, ORIGIN) for a, b in corners), "t", confidence)


def test_detected_buildings_never_replace_mapped_ones():
    mapped = [_square(0, 0, 20, "mapped")]
    merged = merge_buildings(mapped, [
        _square(2, 2, 18, "same", 0.9), _square(60, 0, 15, "new", 0.9),
        _square(90, 0, 15, "doubtful", 0.4),
    ])
    assert [b.building_id for b in merged] == ["mapped", "new"]


def test_google_tiles_and_outlines(tmp_path):
    # The level-6 cell that holds Vadodara, confirmed by reading that tile.
    assert s2_token(22.3, 73.2, 6) == "395f"
    rings = parse_wkt_polygons("POLYGON((73.1 22.3, 73.2 22.3, 73.2 22.4, 73.1 22.3))")
    assert rings[0][0][0] == (73.1, 22.3)
    items = [DetectedBuilding("b", 0.7, 10.0, rings[0]), DetectedBuilding("a", 0.8, 9.0, rings[0])]
    path = tmp_path / "g.jsonl.gz"
    assert save_detections(items, path) == 2
    first = path.read_bytes()
    save_detections(items[::-1], path)
    assert path.read_bytes() == first
    assert list(load_detections(path)) == [items[1], items[0]]


def test_wkb_is_read_as_latitude_longitude_and_checked():
    line = struct.pack("<BII4d", 1, 2, 2, 73.1, 22.1, 73.2, 22.2)
    assert read_wkb(line) == ("LineString", [(22.1, 73.1), (22.2, 73.2)])
    big_endian = struct.pack(">BI2d", 0, 1, 73.1, 22.1)
    assert read_wkb(big_endian) == ("Point", [(22.1, 73.1)])
    for broken in (b"", b"\x01", line[:-3], struct.pack("<BI", 1, 77)):
        with pytest.raises(ValueError):
            read_wkb(broken)
