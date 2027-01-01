"""Addresses, geocoding, pins, buildings and entrance choice."""

import threading
from dataclasses import replace
from datetime import timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml.lastmile import (
    Access,
    AddressParts,
    ArrivalObservation,
    BuildingDirectory,
    BuildingRecord,
    DecisionStatus,
    EdgePoint,
    EntrancePolicy,
    EntranceSource,
    GeocodeQuery,
    GeocodeStatus,
    GuardedGeocoder,
    HandoffRule,
    LandmarkRelation,
    LastMileRouter,
    LocationObservation,
    NodePoint,
    ObservationSource,
    OpenWindow,
    PinStatus,
    ProcessingConsent,
    Purpose,
    ReasonCode,
    ResolutionLevel,
    WeeklySchedule,
    entrances_from_arrivals,
    parse_address,
    rank_entrances,
    resolve_pickup,
    validate_pin,
)
from opentrace_ml.lastmile.address import name_similarity
from opentrace_ml.lastmile.entrances import FEATURES, baseline_score, entrance_features
from opentrace_ml.lastmile.synthetic import (
    ADDRESS,
    DEMO_NOW,
    MERCHANT,
    at,
    build_directory,
    build_gates,
    build_gazetteer,
    build_network,
    build_pickup_entrances,
    gate_report,
)

INDIA = "Asia/Kolkata"

# --- Addresses -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected", "relation"),
    [
        ("Flat No. B-402, Tower B, Neelkamal Residency, Opp. Kite Temple, Vadodara 390099",
         {"flat": "B-402", "tower": "B", "society": "Neelkamal Residency",
          "city": "Vadodara", "postal_code": "390099"},
         LandmarkRelation.OPPOSITE),
        ("मकान नंबर ०१२/अ, नीलकमल सोसायटी, हनुमान मंदिर के सामने, वडोदरा, गुजरात ३९००९९",
         {"house": "012/अ", "society": "नीलकमल सोसायटी", "city": "वडोदरा",
          "state": "गुजरात", "postal_code": "390099"},
         LandmarkRelation.OPPOSITE),
        ("ફ્લેટ નં ૪૦૨, ટાવર B, નીલકમલ સોસાયટી, હનુમાન મંદિરની સામે, વડોદરા ૩૯૦૦૯૯",
         {"flat": "402", "tower": "B", "society": "નીલકમલ સોસાયટી", "city": "વડોદરા",
          "postal_code": "390099"},
         LandmarkRelation.OPPOSITE),
        ("makan no 007/A, kite galli, hanuman mandir ke piche, Vadodara",
         {"house": "007/A", "street": "kite galli", "city": "Vadodara"},
         LandmarkRelation.BEHIND),
    ],
    ids=["english", "hindi", "gujarati", "romanized"],
)
def test_addresses_in_four_writing_styles(text, expected, relation):
    address = parse_address(text, country="IN")
    assert {name: getattr(address, name) for name in expected} == expected
    assert [mark.relation for mark in address.landmarks] == [relation]
    assert address.original == text
    assert text not in repr(address)


def test_unit_numbers_keep_leading_zeros_and_separators():
    assert parse_address("H.No. 0012/3-A, Kite Galli", country="IN").house == "0012/3-A"
    assert parse_address("Flat 007, Maple Park", country="IN").flat == "007"


def test_problems_in_the_text_are_reported_not_repaired():
    assert parse_address("Maple Park, Vadodara 090099", country="IN").invalid_postal_code
    two = parse_address("A/12 Maple Park, 390001, 390002", country="IN")
    assert "postal_code" in two.conflicts
    assert parse_address("near lake", country="IN").society is None
    empty = parse_address("", country="IN")
    assert empty.society is None and empty.landmarks == ()


@settings(max_examples=300, deadline=None)
@given(st.text(max_size=120))
def test_any_text_parses_without_loss_of_the_original(text):
    address = parse_address(text, country="IN")
    assert address.original == text
    assert address.postal_code is None or (
        len(address.postal_code) == 6 and address.postal_code.isascii() and address.postal_code[0] != "0"
    )


def test_names_match_across_scripts_but_numbers_must_agree():
    assert name_similarity("Neelkamal Soc", "Neelkamal Society") == 1
    assert name_similarity("Neelkamal Residency", "Nilkamal Residency") > 0.86
    assert name_similarity("Tower 1", "Tower 2") == 0
    # One letter apart as text, opposite sides of a society in practice.
    assert name_similarity("East Gate", "West Gate") == 0
    assert name_similarity("पूर्व गेट", "East Gate") == 1


# --- Geocoding -----------------------------------------------------------------------


def test_queries_never_contain_unit_numbers_or_raw_text():
    query = GeocodeQuery.from_address(parse_address(ADDRESS, country="IN"))
    values = " ".join(str(getattr(query, name)) for name in GeocodeQuery.__dataclass_fields__)
    assert "402" not in values and "Tower" not in values
    assert not {"house", "flat", "floor", "original"} & set(GeocodeQuery.__dataclass_fields__)


def test_hindi_name_resolves_to_the_same_place():
    gazetteer = build_gazetteer()
    parts = parse_address("नीलकमल रेजीडेंसी, काइट नगर, वडोदरा 390099",
                          localities=gazetteer.localities, country="IN")
    found = gazetteer.geocode(GeocodeQuery.from_address(parts))
    societies = [c for c in found if c.level is ResolutionLevel.SOCIETY]
    assert societies[0].place_id == "neelkamal-east"
    assert societies[0].match_score > societies[1].match_score + 0.12


class Provider:
    attribution = "test provider"

    def __init__(self, action=lambda query: []):
        self.action, self.calls = action, 0

    def geocode(self, query):
        self.calls += 1
        return self.action(query)


def test_external_geocoding_is_opt_in_rate_limited_and_cached_only_if_allowed():
    query = GeocodeQuery(society="X")
    provider = Provider()
    assert GuardedGeocoder(provider).lookup(query).status is GeocodeStatus.DISABLED
    assert provider.calls == 0

    clock = iter([0.0, 0.5, 2.0, 20.0]).__next__
    guarded = GuardedGeocoder(provider, enabled=True, clock=clock)
    statuses = [guarded.lookup(query).status for _ in range(3)]
    assert statuses == [GeocodeStatus.OK, GeocodeStatus.RATE_LIMITED, GeocodeStatus.OK]
    assert provider.calls == 2

    clock = iter([0.0, 0.1, 99.0]).__next__
    cached = GuardedGeocoder(provider, enabled=True, cache_ttl_s=10, clock=clock)
    assert [cached.lookup(query).from_cache for _ in range(3)] == [False, True, False]


def test_provider_failures_and_timeouts_do_not_leak_or_block():
    def fail(query):
        raise RuntimeError(f"no result for {query.society}")

    outcome = GuardedGeocoder(Provider(fail), enabled=True).lookup(GeocodeQuery(society="Secret"))
    assert outcome.status is GeocodeStatus.FAILED
    assert outcome.reasons == (ReasonCode.GEOCODER_UNAVAILABLE,)
    assert "Secret" not in repr(outcome)

    release = threading.Event()
    slow = Provider(lambda query: release.wait(5) and [])
    outcome = GuardedGeocoder(slow, enabled=True, timeout_s=0.05).lookup(GeocodeQuery(society="X"))
    release.set()
    assert outcome.status is GeocodeStatus.TIMED_OUT


# --- Pins ----------------------------------------------------------------------------

GAZETTEER = build_gazetteer()


def pin(x, y, accuracy=10.0, source=ObservationSource.CUSTOMER_PIN, age_s=60.0):
    return LocationObservation(*at(x, y), accuracy, DEMO_NOW - timedelta(seconds=age_s), source)


def check(position, text=ADDRESS, **options):
    address = parse_address(text, localities=GAZETTEER.localities, country="IN")
    candidates = GAZETTEER.geocode(GeocodeQuery.from_address(address))
    return validate_pin(position, address, candidates, now=DEMO_NOW, network=build_network(),
                        **options)


def test_pin_outcomes_and_reasons():
    inside = check(pin(-100, 320))
    assert (inside.status, inside.requires_confirmation) == (PinStatus.CONSISTENT, False)
    assert inside.distance_m == 0

    far = check(pin(500, 320))
    assert far.status is PinStatus.LIKELY_MISMATCH
    assert far.distance_m == pytest.approx(520, abs=1)
    assert far.requires_confirmation

    between = check(pin(40, 320))
    assert between.status is PinStatus.AMBIGUOUS
    assert ReasonCode.PIN_DISTANCE_INCONCLUSIVE in between.reasons
    assert ReasonCode.OPPOSITE_ROAD_SIDE in between.reasons

    # The same displacement is inconclusive evidence when the pin itself is vague.
    assert check(pin(40, 320, accuracy=60)).status is PinStatus.CONSISTENT


def test_pins_that_cannot_be_judged():
    assert ReasonCode.PIN_INACCURATE in check(pin(-100, 320, accuracy=500)).reasons
    stale = check(pin(-100, 320, source=ObservationSource.DEVICE_GPS, age_s=3600))
    assert (stale.status, ReasonCode.PIN_STALE in stale.reasons) == (
        PinStatus.INSUFFICIENT_EVIDENCE, True)
    # A customer's saved pin does not expire like a live fix.
    assert check(pin(-100, 320, age_s=3600)).status is PinStatus.CONSISTENT
    coarse = check(pin(500, 320), "Kite Nagar, Vadodara 390099")
    assert coarse.status is PinStatus.INSUFFICIENT_EVIDENCE
    assert coarse.reasons == (ReasonCode.COARSE_RESOLUTION,)
    unknown = check(pin(0, 0), "Maple Heights, Harbour Road")
    assert unknown.status is PinStatus.INSUFFICIENT_EVIDENCE


def test_same_name_societies_and_wrong_postal_codes():
    no_locality = check(pin(-100, 320), "Neelkamal Residency, Vadodara")
    assert no_locality.status is PinStatus.AMBIGUOUS
    assert no_locality.competing_place_ids == ("neelkamal-east", "neelkamal-south")
    wrong = check(pin(-100, 320), "Neelkamal Residency, Banyan Road, Kite Nagar, Vadodara 390098")
    assert wrong.status is PinStatus.AMBIGUOUS
    assert wrong.requires_confirmation
    invalid = check(pin(-100, 320), "Neelkamal Residency, Banyan Road, Kite Nagar, 090099")
    assert ReasonCode.POSTAL_CODE_INVALID in invalid.reasons


def test_right_society_other_gate_is_not_a_wrong_building():
    gates = [(e.name, e.latitude, e.longitude) for e in build_gates()]
    result = check(pin(-190, 300), "East Gate, Neelkamal Residency, Banyan Road, Kite Nagar 390099",
                   entrances=gates)
    assert result.status is PinStatus.CONSISTENT
    assert ReasonCode.CORRECT_PLACE_DIFFERENT_GATE in result.reasons


@settings(max_examples=60, deadline=None)
@given(st.floats(-20, 600), st.floats(5, 90))
def test_pin_check_never_changes_the_pin_and_grows_stricter_with_distance(x, accuracy):
    original = pin(x, 320, accuracy)
    result = check(original)
    assert result.original_pin is original
    order = [PinStatus.CONSISTENT, PinStatus.AMBIGUOUS, PinStatus.LIKELY_MISMATCH]
    further = check(pin(x + 50, 320, accuracy))
    assert order.index(further.status) >= order.index(result.status)


# --- Buildings -----------------------------------------------------------------------


def test_building_rules_never_invent_a_way_to_a_flat():
    directory = build_directory()

    def stop(text):
        return directory.final_stop("neelkamal-east", parse_address(text, country="IN"))

    assert stop("Flat 402, Tower B").target_nodes == ("tower-b-4", "tower-b")
    assert stop("B-402, Neelkamal Residency").target_nodes == ("tower-b-4", "tower-b")
    unmapped = stop("Flat 502, Tower B")
    assert (unmapped.target_nodes, unmapped.complete) == (("tower-b",), False)
    assert stop("Flat 402, Tower A").target_nodes == ("tower-a",)
    assert stop("Flat 101, Tower C").reasons == (ReasonCode.INTERIOR_NOT_AUTHORIZED,)
    assert stop("Flat 101, Tower D").reasons == (ReasonCode.INTERIOR_NOT_MAPPED,)
    # Several towers and none named: asking is better than guessing.
    assert stop("Flat 402").target_nodes == ()
    gate_only = BuildingDirectory([BuildingRecord("b", "p", "A", HandoffRule.GATE_ONLY, True, "t",
                                                  "lobby")])
    assert gate_only.final_stop("p", AddressParts("", tower="A")).target_nodes == ()


# --- Entrances -----------------------------------------------------------------------

NETWORK = build_network()


def router(reports=(), now=DEMO_NOW):
    return LastMileRouter(NETWORK, now=now, reports=reports)


def gates_decision(entrances, reports=(), origin="mill-east", **options):
    return rank_entrances(
        router(reports), entrances, destination_id="neelkamal-east", purpose=Purpose.DELIVERY,
        origins=[NodePoint(origin)], depart_at=DEMO_NOW, **options,
    )


WEST_OPEN = gate_report("w", "west-gate", True, observed=DEMO_NOW)


def test_competing_gates_need_a_clear_lead():
    both = gates_decision(build_gates(), [WEST_OPEN])
    assert len(both.ranked) == 2
    forced = gates_decision(build_gates(), [WEST_OPEN], policy=EntrancePolicy(min_margin=0.99))
    assert forced.status is DecisionStatus.NEEDS_CONFIRMATION
    assert ReasonCode.COMPETING_ENTRANCES in forced.reasons
    named = gates_decision(build_gates(), [WEST_OPEN], pin=pin(-196, 306),
                           address=AddressParts("", gate="West Gate"))
    assert named.selected.entrance_id == "west-gate"
    agreement = {a.entrance_id: a.features["address_agreement"] for a in named.ranked}
    assert agreement == {"west-gate": 1.0, "east-gate": 0.0}
    assert ReasonCode.ADDRESS_NAMES_ENTRANCE in named.reasons


def test_unverified_stopping_and_historical_entrances_stay_unconfirmed():
    west, east = build_gates()
    quiet = replace(east, stopping=Access.UNKNOWN)
    result = gates_decision([west, quiet])
    assert result.selected is None
    assert result.status is DecisionStatus.NEEDS_CONFIRMATION
    reasons = {a.entrance_id: a.reasons for a in result.unconfirmed}
    assert ReasonCode.STOPPING_NOT_VERIFIED in reasons["east-gate"]
    past = replace(east, source=EntranceSource.HISTORICAL, distinct_trips=500)
    result = gates_decision([past])
    assert result.selected is None
    assert ReasonCode.ENTRANCE_NOT_VERIFIED in result.unconfirmed[0].reasons
    forbidden = replace(east, stopping=Access.PROHIBITED)
    assert gates_decision([forbidden]).status is DecisionStatus.NO_PERMITTED_OPTION


def test_expired_stale_closed_and_missing_entrances():
    east = build_gates()[1]

    def only(entrance):
        result = gates_decision([entrance])
        group = result.eliminated or result.unconfirmed
        return group[0].reasons

    day = timedelta(days=1)
    assert only(replace(east, valid_until=DEMO_NOW)) == (ReasonCode.ENTRANCE_EXPIRED,)
    assert ReasonCode.ENTRANCE_STALE in only(replace(east, observed_at=DEMO_NOW - 400 * day))
    evening = WeeklySchedule((OpenWindow(frozenset(range(7)), "18:00", "22:00"),), INDIA)
    assert only(replace(east, hours=evening)) == (ReasonCode.COUNTER_CLOSED,)
    nothing = gates_decision([])
    assert nothing.status is DecisionStatus.INSUFFICIENT_EVIDENCE
    assert nothing.reasons == (ReasonCode.NO_KNOWN_ENTRANCE,)


def test_moved_merchant_and_rear_wall_pin():
    def pickup(entrances, position):
        return resolve_pickup(router(), entrances, merchant_id=MERCHANT, pin=position,
                              origins=[EdgePoint("mill-2-fwd", 20.0)], depart_at=DEMO_NOW)

    doors = build_pickup_entrances()
    # Pins on the old premises and on the rear wall lead to the same open counter.
    for position in (pin(-120, 503), pin(96, 430)):
        assert pickup(doors, position).selected.entrance_id == "tawa-service-door"
    # An unverified newer record does not displace the confirmed premises.
    rumour = replace(doors[0], entrance_id="rumour", site_id="2027-premises",
                     observed_at=DEMO_NOW, source=EntranceSource.MAPPED)
    assert pickup([*doors, rumour], None).selected.entrance_id == "tawa-service-door"


def test_features_use_no_future_evidence():
    east = build_gates()[1]
    later = replace(east, observed_at=DEMO_NOW + timedelta(days=1))
    result = gates_decision([later])
    assert result.status is DecisionStatus.INSUFFICIENT_EVIDENCE
    ranked = gates_decision(build_gates(), [WEST_OPEN]).ranked
    with pytest.raises(ValueError, match="newer than the decision"):
        entrance_features([later, later], ranked, now=DEMO_NOW)
    for assessment in ranked:
        assert set(assessment.features) == set(FEATURES)
        assert all(0 <= v <= 1 for v in assessment.features.values())
        assert 0 <= baseline_score(assessment.features) <= 1


def arrivals(count, x, y, prefix="t", **changes):
    values = {
        "destination_id": "neelkamal-east", "purpose": Purpose.DELIVERY, "accuracy_m": 8.0,
        "observed_at": DEMO_NOW - timedelta(days=2), "dwell_s": 120.0, "handover_confirmed": True,
        **changes,
    }
    return [
        ArrivalObservation(f"{prefix}{n}", latitude=at(x + n % 3, y)[0],
                           longitude=at(x + n % 3, y)[1], **values)
        for n in range(count)
    ]


def test_historical_entrances_need_consent_and_distinct_confirmed_trips():
    consent = ProcessingConsent(frozenset({"entrance_inference"}), True)

    def infer(items, given=consent):
        return entrances_from_arrivals(NETWORK, items, consent=given, now=DEMO_NOW,
                                      drives_on_left=True)

    for refused in (ProcessingConsent(frozenset({"entrance_inference"})),
                    ProcessingConsent(frozenset({"distance_audit"}), True)):
        with pytest.raises(PermissionError):
            infer(arrivals(5, -16, 290), refused)
    found = infer(arrivals(5, -16, 290))
    assert [(e.source, e.distinct_trips) for e in found] == [(EntranceSource.HISTORICAL, 5)]
    assert {p.edge_id for p in found[0].approaches} <= {"nb-2", "nb-3", "nb-4"}
    # One trip repeated, brief pauses, unconfirmed handovers and vague fixes add nothing.
    assert infer(arrivals(2, -16, 290) * 10) == []
    assert infer(arrivals(9, -16, 290, dwell_s=10.0)) == []
    assert infer(arrivals(9, -16, 290, handover_confirmed=False)) == []
    assert infer(arrivals(9, -16, 290, accuracy_m=80.0)) == []
    # Both kerbs of the divided road are close together but stay separate.
    assert len(infer([*arrivals(4, -14, 290), *arrivals(4, 11, 290, "s")])) == 2
