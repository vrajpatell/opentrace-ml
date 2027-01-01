"""Pins, doors, addresses, traces, field trips and the evaluation itself."""

from __future__ import annotations

import os
import random
import stat
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml.fieldkit import (
    ConsentError,
    FieldTrip,
    PinFinding,
    PinModel,
    TripStore,
    check_pin,
    load_dataset,
    new_trip_id,
    smooth,
)
from opentrace_ml.fieldkit import evaluation as ev
from opentrace_ml.fieldkit.addresses import (
    LOCALITY_ALIASES,
    AddressBook,
    find_locality,
    house_number_key,
    sound_key,
)
from opentrace_ml.fieldkit.arrivals import METHODS, estimate_door, trip_positions
from opentrace_ml.fieldkit.doors import destination_entrances, find_destination, street_sides
from opentrace_ml.fieldkit.pins import wrong_place_probability
from opentrace_ml.fieldkit.traces import match_to_roads, path_length
from opentrace_ml.lastmile import PEDESTRIAN, SCOOTER, ProcessingConsent
from opentrace_ml.lastmile._geometry import distance_m, from_xy
from opentrace_ml.lastmile.contracts import LocationObservation, ObservationSource
from opentrace_ml.lastmile.entrances import ArrivalObservation
from opentrace_ml.lastmile.pins import PinStatus
from opentrace_ml.lastmile.synthetic import synthetic_fixes

NOW = datetime(2027, 1, 15, 7, 30, tzinfo=timezone.utc)
TOWER = "sunrise-tower-b"
TRACE = ProcessingConsent(frozenset({"trace_processing"}), True)
DOORS = ProcessingConsent(frozenset({"entrance_inference"}), True)


def at(x, y):
    return from_xy(x, y, (22.3, 73.2))


def fix(x, y, accuracy=8.0, when=NOW, source=ObservationSource.DEVICE_GPS):
    return LocationObservation(*at(x, y), accuracy, when, source)


@pytest.fixture(scope="module")
def town():
    return load_dataset("synthetic_town")


# --- Pins ---


@settings(max_examples=60, deadline=None)
@given(accuracy=st.floats(3, 90), angle=st.floats(0, 360), a=st.floats(0, 2000),
       b=st.floats(0, 2000))
def test_probability_is_bounded_and_grows_with_distance(accuracy, angle, a, b):
    import math

    ring = tuple(at(x, y) for x, y in ((-20, -20), (20, -20), (20, 20), (-20, 20)))
    near, far = sorted((a, b))
    direction = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    p = [
        wrong_place_probability(at(d * direction[0], d * direction[1]), accuracy, (ring,))[0]
        for d in (near, far)
    ]
    assert 0 <= p[0] <= 1 and p[1] >= p[0] - 0.02


def test_poor_accuracy_weakens_the_evidence(town):
    target = find_destination(town, TOWER)
    good = check_pin(town, fix(160, 100, 6), target)
    poor = check_pin(town, fix(160, 100, 60), target)
    assert good.status is PinStatus.LIKELY_MISMATCH
    assert poor.wrong_probability < good.wrong_probability
    hopeless = check_pin(town, fix(160, 100, 300), target)
    assert hopeless.status is PinStatus.INSUFFICIENT_EVIDENCE
    assert PinFinding.ACCURACY_TOO_LOW in hopeless.findings


def test_the_customer_pin_is_kept_and_alternatives_are_offers(town):
    pin = fix(162, -30, 9)
    report = check_pin(town, pin, find_destination(town, TOWER))
    assert report.original_pin is pin
    assert report.requires_confirmation
    assert {PinFinding.ACROSS_DIVIDED_ROAD, PinFinding.BEHIND_WALL} <= set(report.findings)
    assert report.alternatives
    assert all(distance_m((a.latitude, a.longitude), at(162, -30)) > 1 for a in report.alternatives)
    for secret in (str(pin.latitude)[:6], TOWER):
        assert secret not in repr(report) + repr(report.alternatives)


def test_an_address_conflict_is_never_consistent(town):
    target = find_destination(town, TOWER)
    assert check_pin(town, fix(158, 172), target).status is PinStatus.CONSISTENT
    asked = check_pin(town, fix(158, 172), target, address_conflict=True)
    assert asked.status is PinStatus.AMBIGUOUS


def test_wrong_side_of_a_divided_road_and_other_building(town):
    kitchen = find_destination(town, "annapurna-kitchen")
    report = check_pin(town, fix(712, -20, 5), kitchen)
    assert PinFinding.ACROSS_DIVIDED_ROAD in report.findings
    inside = check_pin(town, fix(80, 175, 5), find_destination(town, TOWER))
    assert PinFinding.INSIDE_OTHER_BUILDING in inside.findings


def test_without_a_footprint_only_past_arrivals_can_judge(town):
    from dataclasses import replace

    bare = replace(find_destination(town, TOWER), rings=())
    assert check_pin(town, fix(0, 0), bare).status is PinStatus.INSUFFICIENT_EVIDENCE
    door = estimate_door([(at(160, 36), 8.0)] * 4)
    assert check_pin(town, fix(162, 38), bare, door=door).status is PinStatus.CONSISTENT
    assert check_pin(town, fix(400, 36), bare, door=door).status is PinStatus.LIKELY_MISMATCH


def test_pin_model_rejects_impossible_settings():
    for bad in ({"prior_wrong": 0}, {"prior_wrong": 1}, {"placement_m": -1},
                {"nearest_wrong_m": 50, "farthest_wrong_m": 40}):
        with pytest.raises(ValueError):
            PinModel(**bad)


# --- Doors ---


@pytest.mark.parametrize("method", [m for m in METHODS if m != "mean"])
def test_door_estimate_ignores_a_far_group(method):
    rng = random.Random(3)
    good = [(at(rng.gauss(0, 3), rng.gauss(0, 3)), 6.0) for _ in range(8)]
    bad = [(at(200 + rng.gauss(0, 2), 0), 6.0) for _ in range(3)]
    door = estimate_door(good + bad, method=method)
    assert distance_m((door.latitude, door.longitude), at(0, 0)) < 6
    assert door.uncertainty_m >= 3
    assert estimate_door(good[:2], method=method) is None


def test_arrivals_need_consent_and_confirmation():
    def arrival(trip, confirmed=True, when=NOW):
        return ArrivalObservation(
            trip, TOWER, "delivery", *at(160, 36), 8.0, when, 60.0, confirmed
        )

    items = [arrival("a"), arrival("a"), arrival("b", False),
             arrival("d", when=NOW + timedelta(days=1))]
    assert len(trip_positions(items, consent=DOORS, now=NOW)[TOWER]) == 1
    with pytest.raises(PermissionError):
        trip_positions(items, consent=TRACE, now=NOW)


def test_gates_are_offered_only_to_whom_they_admit(town):
    target = find_destination(town, TOWER)
    entrances = destination_entrances(town, target, SCOOTER)
    assert {e.entrance_id for e in entrances} == {"gate:sunrise-main", "gate:sunrise-side"}


def test_street_sides_accepts_every_place_in_the_demo():
    demo, rng = load_dataset("vadodara_demo"), random.Random(1)
    buildings = list(demo.buildings)
    for building in rng.sample(buildings, 150):
        target = find_destination(demo, building.building_id)
        for entrance in street_sides(demo, target, SCOOTER):
            here = (entrance.latitude, entrance.longitude)
            assert building.distance_m(*here) < 0.5


# --- Addresses ---


def test_every_spelling_of_a_locality_is_found():
    for name, variants in LOCALITY_ALIASES.items():
        for spelling in (name, *variants):
            assert find_locality(f"12, some lane, {spelling}, Vadodara", LOCALITY_ALIASES) == name


@pytest.mark.parametrize(
    ("a", "b"), [("Manjalpur", "Manjhalpur"), ("Akota", "अकोटा"), ("Gotri", "ગોત્રી")]
)
def test_sound_key_joins_scripts_and_spellings(a, b):
    assert sound_key(a) == sound_key(b)


def test_house_numbers():
    assert house_number_key("B 12/a") == house_number_key("b-12-A") == "B12A"
    assert house_number_key("Plot 45") == "45"
    assert house_number_key("Plot45, No. 7") == "45"
    assert house_number_key("No. 7") == "7"
    assert house_number_key("no number") is None


@given(st.text(max_size=60))
def test_address_functions_accept_any_text(text):
    sound_key(text)
    house_number_key(text)
    find_locality(text, LOCALITY_ALIASES)


def test_address_book_resolves_clear_names_and_leaves_ties(town):
    book = AddressBook(town)
    assert book.match("B-404, Sunrise Residency, Station Road").destination_id is not None
    assert book.match("Sunrize Residancy").destination_id is not None
    assert book.match("Flat 3, Unknown Heights").destination_id is None
    assert book.match("").destination_id is None


# --- Traces ---


def _ride(noise=5.0, seed=1, jump=False):
    rng = random.Random(seed)
    line = [at(0, 280), at(0, 14), at(0, 0), at(600, 0), at(900, 0)]
    clean = synthetic_fixes(line, start=NOW, speed_m_s=7, interval_s=3)
    fixes = []
    for i, f in enumerate(clean):
        extra = 120 if jump and i in (30, 31) else 0
        p = from_xy(rng.gauss(extra, noise), rng.gauss(0, noise), (f.latitude, f.longitude))
        fixes.append(LocationObservation(*p, noise * 1.51, f.observed_at, f.source))
    return clean, fixes


def _error(clean, points):
    gaps = sorted(
        distance_m((p.latitude, p.longitude), (clean[p.index].latitude, clean[p.index].longitude))
        for p in points
    )
    return gaps[len(gaps) // 2], gaps[-1]


def test_smoothing_helps_and_resists_jumps():
    clean, fixes = _ride(8)
    assert _error(clean, smooth(fixes))[0] < _error(clean, smooth(fixes, method="raw"))[0]
    clean, fixes = _ride(4, jump=True)
    adaptive, kalman = smooth(fixes), smooth(fixes, method="kalman")
    assert _error(clean, adaptive)[1] < _error(clean, kalman)[1] < 120
    assert min(p.weight for p in adaptive) < 0.5


def test_gaps_split_a_trace_and_are_not_measured():
    _, fixes = _ride()
    points = smooth(fixes[:20] + fixes[50:])
    assert {p.segment for p in points} == {0, 1}
    assert len(points) == len(fixes) - 30
    assert path_length(points) < 0.8 * path_length(smooth(fixes))


def test_smoothing_is_independent_of_upload_order():
    _, fixes = _ride()
    shuffled = fixes[:]
    random.Random(5).shuffle(shuffled)
    a = [(p.latitude, p.longitude) for p in smooth(fixes)]
    b = [(p.latitude, p.longitude) for p in smooth(shuffled)]
    assert a == b
    assert smooth([]) == []
    with pytest.raises(ValueError):
        smooth(fixes, method="magic")


def test_matching_needs_consent_and_finds_the_road(town):
    _, fixes = _ride()
    points = smooth(fixes)
    with pytest.raises(PermissionError):
        match_to_roads(town.network, fixes, points, SCOOTER, consent=DOORS)
    found = match_to_roads(town.network, fixes, points, SCOOTER, consent=TRACE)
    roads = {m.edge_id.partition("#")[0] for m in found}
    assert {"mill-lane", "station-road-east"} <= roads


def test_matching_continues_after_a_gap(town):
    _, fixes = _ride()
    fixes = fixes[:25] + fixes[55:]
    points = smooth(fixes)
    assert {p.segment for p in points} == {0, 1}
    found = {m.index for m in match_to_roads(town.network, fixes, points, SCOOTER, consent=TRACE)}
    for segment in (0, 1):
        own = {p.index for p in points if p.segment == segment}
        assert len(found & own) > len(own) / 2


# --- Field trips ---


def _trip(purposes=("field_evaluation", "trace_processing"), days=30, labels=()):
    _, fixes = _ride()
    return FieldTrip(new_trip_id(), frozenset(purposes), fixes[0].observed_at,
                     fixes[-1].observed_at, NOW + timedelta(days=days), tuple(fixes), labels)


def test_trip_store_honours_purpose_expiry_and_deletion(tmp_path):
    store = TripStore(tmp_path / "trips")
    trip = _trip()
    store.save(trip)
    path = tmp_path / "trips" / f"{trip.trip_id}.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert store.load(trip.trip_id, "field_evaluation", NOW) == trip
    with pytest.raises(ConsentError):
        store.load(trip.trip_id, "distance_audit", NOW)
    with pytest.raises(ConsentError):
        store.load(trip.trip_id, "field_evaluation", NOW + timedelta(days=31))
    assert store.purge(NOW) == 0
    assert store.purge(NOW + timedelta(days=30)) == 1
    assert store.ids() == []
    store.save(trip)
    assert store.delete(trip.trip_id) == 1 and store.delete(trip.trip_id) == 0
    for bad in ("../../etc/passwd", "trip-1", ""):
        with pytest.raises(ValueError):
            store.load(bad, "field_evaluation", NOW)


def test_trips_stay_out_of_repositories_and_reprs(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(ConsentError):
        TripStore(tmp_path / "data" / "trips")
    trip = _trip()
    assert "22.3" not in repr(trip) and trip.trip_id not in repr(trip)


@pytest.mark.parametrize("change", [{"purposes": ()}, {"purposes": ("marketing",)}, {"days": 4000}])
def test_trips_without_proper_consent_cannot_exist(change):
    with pytest.raises(ConsentError):
        _trip(**change)


def test_only_independent_labels_count(tmp_path):
    label = {"kind": "entrance", "value": "gate:sunrise-main", "labelled_at": NOW.isoformat()}
    trip = _trip(labels=({**label, "source": "independent_observer"},
                         {**label, "source": "model_suggestion"}))
    assert [x["source"] for x in trip.independent_labels()] == ["independent_observer"]


# --- Evaluation ---


def test_simulated_pins_repeat_and_split_without_leaks():
    demo = load_dataset("vadodara_demo")
    a, b = ev.simulate_pins(demo, 60, 5), ev.simulate_pins(demo, 60, 5)
    assert [(c.pin, c.wrong) for c in a] == [(c.pin, c.wrong) for c in b]
    assert [c.pin for c in a] != [c.pin for c in ev.simulate_pins(demo, 60, 6)]


def test_new_pin_check_beats_the_old_one_where_it_was_weak():
    demo = load_dataset("vadodara_demo")
    scores = ev.run_suite(demo, "pins", cases=500, seed=11)
    old = scores["baseline_core_fixed_margin"]["firm_mismatch"]
    new = scores["likelihood"]["firm_mismatch"]
    assert new["recall_30_100_m"]["value"] > old["recall_30_100_m"]["value"] + 0.3
    assert new["recall_100_300_m"]["value"] > 0.9
    assert new["false_positive_rate"]["value"] < 0.06


def test_routing_suite_finds_no_violation():
    result = ev.run_suite(load_dataset("synthetic_town"), "routing", cases=40, seed=3)
    assert result["different_from_dijkstra"] == {"astar": 0, "bidirectional": 0}
    assert all(result[a]["prohibited_traversals"] == 0 for a in ("astar", "dijkstra"))


def test_shares_carry_uncertainty_and_empty_ones_stay_unknown():
    assert ev.share(0, 0)["value"] is None
    known = ev.share(9, 10)
    assert known["low"] < 0.9 < known["high"] and known["cases"] == 10


def test_field_evidence_is_unavailable_without_trips(tmp_path):
    report = ev.field_report(None, NOW)
    assert report["status"] == "unavailable" and report["metrics"] is None
    store = TripStore(tmp_path / "t")
    store.save(_trip(purposes=("trace_processing",)))
    assert ev.field_report(store, NOW)["trips"] == 0


def test_walkers_may_reach_gates_that_riders_may_not(town):
    names = {e.entrance_id for e in destination_entrances(
        town, find_destination(town, TOWER), PEDESTRIAN)}
    assert "gate:sunrise-side" in names
