"""Distance audits and payout arithmetic."""

import random
from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml import RoadEdge
from opentrace_ml.lastmile import (
    AuditConfig,
    DistanceBasis,
    DistanceSlab,
    EdgeRules,
    Incentive,
    LegKind,
    LocationObservation,
    ObservationSource,
    PayoutPolicy,
    PayoutStatus,
    ProcessingConsent,
    ReasonCode,
    RestrictedNetwork,
    Rounding,
    TripLeg,
    WaitingCharge,
    audit_distance,
    calculate_payout,
    reconcile_payout,
)
from opentrace_ml.lastmile.demo import FICTIONAL_POLICY
from opentrace_ml.lastmile.synthetic import DEMO_NOW, IST, at, synthetic_fixes

CONSENT = ProcessingConsent(frozenset({"distance_audit"}), True)


def when(seconds):
    return DEMO_NOW + timedelta(seconds=seconds)


def fix(seconds, x, y=0.0, accuracy=4.0):
    return LocationObservation(*at(x, y), accuracy, when(seconds), ObservationSource.DEVICE_GPS)


def ride(start, stop, speed=6.0, step=2):
    return [fix(s, speed * s) for s in range(start, stop + 1, step)]


def audit(fixes, seconds, **options):
    options.setdefault("consent", CONSENT)
    return audit_distance(fixes, trip_start=when(0), trip_end=when(seconds), **options)


def test_clean_straight_ride():
    result = audit(ride(0, 100), 100, displayed_m=590, planned_m=605, rerouted_m=[620])
    assert result.raw_gps_m == pytest.approx(600, abs=0.1)
    assert result.cleaned_m == pytest.approx(600, abs=3)
    assert abs(result.cleaned_m - 600) <= 2 * result.uncertainty_m
    # A pessimistic accuracy figure must not shorten a smooth recording.
    vague = [fix(s, 6 * s, accuracy=20.0) for s in range(0, 101, 2)]
    assert audit(vague, 100).cleaned_m == pytest.approx(600, abs=25)
    # Supplied figures pass through untouched.
    assert (result.displayed_m, result.planned_m, result.rerouted_m) == (590, 605, (620,))
    assert result.matched_m is None
    assert result.coverage == 1 and result.missing == ()


def test_a_gap_is_reported_and_never_filled():
    fixes = [*ride(0, 40), *ride(100, 140)]
    result = audit(fixes, 140)
    assert result.cleaned_m == pytest.approx(480, abs=5)
    assert result.observed_s == 80
    assert [m.duration_s for m in result.missing] == [60]
    assert result.missing[0].displacement_m == pytest.approx(360, abs=1)
    assert ReasonCode.MISSING_INTERVALS in result.reasons


def test_late_start_early_end_and_no_data():
    result = audit(ride(50, 80), 140)
    assert [(m.duration_s, m.displacement_m) for m in result.missing] == [(50, None), (60, None)]
    empty = audit([], 100)
    assert (empty.cleaned_m, empty.coverage) == (0, 0)
    assert ReasonCode.NO_OBSERVATIONS in empty.reasons
    single = audit([fix(5, 0)], 100)
    assert single.cleaned_m == 0 and single.coverage == 0


def test_noisy_stop_adds_almost_nothing():
    rng = random.Random(1)
    fixes = [fix(s, rng.gauss(0, 5), rng.gauss(0, 5), 7.5) for s in range(0, 601, 2)]
    result = audit(fixes, 600)
    assert result.raw_gps_m > 1500
    assert result.cleaned_m < 50


def test_duplicates_conflicts_jumps_and_vague_fixes_are_counted():
    fixes = ride(0, 60)
    messy = [*fixes, fixes[3], fix(20, 400, accuracy=30.0), fix(31, 5000), fix(33, 198, 0, 300.0)]
    result = audit(messy, 60)
    assert result.duplicates_removed == 1
    assert result.conflicting_removed == 1
    assert result.implausible_removed == 1
    assert result.inaccurate_removed == 1
    assert result.cleaned_m == pytest.approx(360, abs=5)


@settings(max_examples=40, deadline=None)
@given(st.randoms(use_true_random=False), st.integers(0, 40), st.integers(1, 30))
def test_order_never_matters_and_removing_fixes_never_adds_distance(rng, first, count):
    fixes = [fix(s, 6 * s) for s in range(0, 121, 3)]
    full = audit(fixes, 120)
    shuffled = fixes[:]
    rng.shuffle(shuffled)
    assert audit(shuffled, 120) == full
    thinner = audit(fixes[:first] + fixes[first + count:], 120)
    assert thinner.cleaned_m <= full.cleaned_m + 3
    assert thinner.observed_s <= full.observed_s
    missing = sum(m.duration_s for m in thinner.missing)
    assert thinner.observed_s + missing <= thinner.duration_s + 1e-6


def test_legs_split_the_total_and_must_not_overlap():
    legs = [TripLeg(LegKind.TO_PICKUP, when(0), when(40)),
            TripLeg(LegKind.DELIVERY, when(40), when(80))]
    result = audit(ride(0, 100), 100, legs=legs)
    kinds = {leg.kind: leg.cleaned_m for leg in result.legs}
    assert kinds[LegKind.TO_PICKUP] == pytest.approx(240, abs=15)
    assert kinds[LegKind.DELIVERY] == pytest.approx(240, abs=15)
    assert result.unclassified_s == 20
    assert ReasonCode.LEG_UNCLASSIFIED in result.reasons
    with pytest.raises(ValueError, match="overlap"):
        audit(ride(0, 100), 100, legs=[legs[0], TripLeg(LegKind.DETOUR, when(30), when(60))])


def test_audit_requires_consent_for_this_purpose():
    for consent in (ProcessingConsent(frozenset({"distance_audit"})),
                    ProcessingConsent(frozenset({"entrance_inference"}), True)):
        with pytest.raises(PermissionError):
            audit(ride(0, 10), 10, consent=consent)


def loop_network():
    """A 100 m square driven one way round, so every lap uses the same edges."""
    corners = [at(0, 0), at(100, 0), at(100, 100), at(0, 100)]
    return RestrictedNetwork(
        [RoadEdge(f"side{i}", f"n{i}", f"n{(i + 1) % 4}", (corners[i], corners[(i + 1) % 4]))
         for i in range(4)],
        [], graph_version="loop/1", provenance="test",
    ), [*corners, *corners, corners[0]]


def test_repeated_laps_count_again_on_the_network():
    network, line = loop_network()
    fixes = synthetic_fixes(line, start=DEMO_NOW, speed_m_s=5.0, interval_s=2.0)
    result = audit(fixes, 160, network=network)
    assert result.matched_m == pytest.approx(800, abs=8)
    assert [p.edge_id for p in result.portions][:5] == ["side0", "side1", "side2", "side3", "side0"]


def test_noise_around_a_junction_does_not_create_back_and_forth_edges():
    """Regression: a short step must not be bridged by riding whole edges and back."""
    network, _ = loop_network()
    rng = random.Random(5)
    corner = [fix(s, 100 + rng.gauss(0, 3), rng.gauss(0, 3), 4.5) for s in range(0, 300, 2)]
    result = audit(corner, 300, network=network)
    assert result.matched_m < 30
    assert result.cleaned_m < 30


def straight_road(length=600, **access):
    return RestrictedNetwork(
        [RoadEdge("road", "a", "b", (at(-50, 0), at(length, 0)))],
        [EdgeRules("road", access=access)] if access else [],
        graph_version="road/1", provenance="test",
    )


def delivery_audit(fixes, seconds, network, legs=None):
    legs = legs or [TripLeg(LegKind.DELIVERY, when(0), when(seconds))]
    return audit(fixes, seconds, network=network, legs=legs)


def check(result, reported):
    return reconcile_payout(
        FICTIONAL_POLICY, completed_at=when(200), reported_minor=reported, audit=result
    )


def test_a_ride_off_the_map_is_unknown_not_zero_distance():
    """Regression: 500 m outside the network used to match a zero-distance payout."""
    fixes = [fix(s, 5 * s, 400) for s in range(0, 101, 2)]
    result = delivery_audit(fixes, 100, straight_road())
    assert result.cleaned_m == pytest.approx(500, abs=5)
    assert result.matched_m is None and result.legs[0].matched_m is None
    assert result.matched_s == 0
    assert ReasonCode.MATCHING_INCOMPLETE in result.reasons
    payout = check(result, 3000)
    assert payout.status is PayoutStatus.INDETERMINATE
    assert ReasonCode.MATCHING_INCOMPLETE in payout.reasons


def test_a_partly_mapped_ride_reports_how_much_was_matched():
    fixes = ride(0, 200)
    result = delivery_audit(fixes, 200, straight_road(600))
    assert result.coverage == 1
    assert result.matched_m == pytest.approx(600, abs=30)
    assert result.legs[0].matched_s == result.matched_s == pytest.approx(105, abs=8)
    assert check(result, 3000).status is PayoutStatus.INDETERMINATE
    whole = delivery_audit(fixes, 200, straight_road(1300))
    assert whole.matched_s == pytest.approx(200, abs=1)
    assert ReasonCode.MATCHING_INCOMPLETE not in whole.reasons
    assert check(whole, 3000).status is PayoutStatus.MATCHES


def test_movement_across_a_leg_boundary_is_shared_and_uncertain():
    """Regression: the leg holding the later fix used to receive the whole step."""
    legs = [TripLeg(LegKind.TO_PICKUP, when(0), when(10)),
            TripLeg(LegKind.DELIVERY, when(10), when(20))]
    result = delivery_audit([fix(0, 0), fix(20, 200)], 20, straight_road(), legs)
    for leg in result.legs:
        assert leg.cleaned_m == pytest.approx(100, abs=1)
        assert leg.matched_m == pytest.approx(100, abs=1)
        assert leg.uncertainty_m > 50  # where in those 20 s the rider moved is unknown
    assert result.cleaned_m == pytest.approx(200, abs=1)
    assert result.uncertainty_m < 50  # the total does not depend on the split


def test_a_wait_before_leaving_does_not_absorb_the_ride():
    """The share follows where the rider was at the boundary, not elapsed time."""
    legs = [TripLeg(LegKind.WAITING, when(0), when(300)),
            TripLeg(LegKind.DELIVERY, when(300), when(400))]
    fixes = [*(fix(s, 0) for s in range(0, 300, 2)),
             *(fix(s, 6 * (s - 300)) for s in range(300, 401, 2))]
    result = delivery_audit(fixes, 400, straight_road(700), legs)
    waiting, delivery = result.legs
    assert waiting.cleaned_m < 1 and waiting.matched_m < 1
    assert delivery.cleaned_m == pytest.approx(600, abs=5)
    assert delivery.matched_m == pytest.approx(600, abs=5)


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(1, 119), min_size=1, max_size=4, unique=True), st.integers(2, 15))
def test_splitting_into_legs_never_changes_the_total(cuts, step):
    fixes = [fix(s, 6 * s) for s in range(0, 121, step)]
    kinds = [LegKind.TO_PICKUP, LegKind.DELIVERY, LegKind.DETOUR, LegKind.WAITING,
             LegKind.DELIVERY]
    times = [0, *sorted(cuts), 120]
    legs = [TripLeg(k, when(a), when(b)) for k, a, b in zip(kinds, times, times[1:])]
    network = straight_road(800)
    plain, split = audit(fixes, 120, network=network), audit(fixes, 120, network=network, legs=legs)
    assert split.cleaned_m == pytest.approx(plain.cleaned_m, abs=1e-6)
    assert split.matched_m == pytest.approx(plain.matched_m, abs=1e-6)
    for leg in split.legs:
        assert leg.cleaned_m == pytest.approx(6 * leg.observed_s, abs=8)


@pytest.mark.parametrize("banned, kind", [("pedestrian", LegKind.DELIVERY),
                                          ("motorcycle", LegKind.WALKING)])
def test_a_network_without_paths_for_an_unused_mode_is_fine(banned, kind):
    """Regression: both matchers were built even when only one was needed."""
    network = straight_road(**{banned: "prohibited"})
    other = LegKind.WALKING if kind is LegKind.DELIVERY else LegKind.DELIVERY
    fixes = [fix(s, 1.5 * s) for s in range(0, 201, 4)]
    legs = [TripLeg(kind, when(0), when(200))]
    assert audit(fixes, 200, network=network, legs=legs).matched_m == pytest.approx(300, abs=8)
    # The other mode has nothing to match against: unknown, not an error.
    nothing = audit(fixes, 200, network=network, legs=[TripLeg(other, when(0), when(200))])
    assert nothing.matched_m is None
    assert ReasonCode.MATCHING_INCOMPLETE in nothing.reasons


def test_audit_config_is_validated():
    with pytest.raises(ValueError):
        AuditConfig(max_gap_s=0)
    with pytest.raises(ValueError, match="after"):
        audit_distance([], trip_start=when(5), trip_end=when(5), consent=CONSENT)


# --- Payout --------------------------------------------------------------------------


def policy(**changes):
    values = {
        "policy_id": "test", "version": "1", "effective_from": date(2026, 1, 1),
        "base_fee_minor": 3000, "included_distance_m": 2000,
        "slabs": (DistanceSlab(None, 800),), "eligible_legs": frozenset({LegKind.DELIVERY}),
        "distance_basis": DistanceBasis.CLEANED_GPS, "currency": "INR",
        "timezone": "Asia/Kolkata", **changes,
    }
    return PayoutPolicy(**values)


def total(card, metres, waiting=0):
    items = calculate_payout(card, eligible_distance_m=metres, waiting_s=waiting)
    return sum(item.amount_minor for item in items)


@pytest.mark.parametrize(
    ("metres", "paise"),
    # ₹8/km is 0.8 paise per metre: 2,001 m adds 0.8 and rounds to 1 paisa.
    [(0, 3000), (1999, 3000), (2000, 3000), (2001, 3001), (2010, 3008), (3250, 4000)],
)
def test_exact_amounts_around_the_included_distance(metres, paise):
    assert total(FICTIONAL_POLICY, metres) == paise


def test_the_worked_example_to_the_paisa():
    result = reconcile_payout(policy(), completed_at=DEMO_NOW, eligible_distance_m=3250,
                              reported_minor=3600)
    assert result.status is PayoutStatus.DIFFERS
    assert (result.expected_minor, result.difference_minor) == (4000, 400)
    assert [(i.item, i.amount_minor, i.quantity) for i in result.items] == [
        ("base_fee", 3000, 2000), ("distance", 1000, 1250),
    ]


def test_slabs_caps_waiting_incentives_and_rounding():
    card = policy(
        slabs=(DistanceSlab(5000, 800), DistanceSlab(None, 1000)), distance_cap_minor=6000,
        waiting=WaitingCharge(300, 100, cap_minor=500), incentives=(Incentive("long", 1500, 8000),),
    )
    # 3 km at 8 + 2 km at 10 = 4400 paise.
    assert total(card, 7000) == 3000 + 4400
    # 3 km at 8 + 5 km at 10 = 7400, capped at 6000; the 8 km incentive applies.
    assert total(card, 10_000) == 3000 + 6000 + 1500
    assert total(card, 1000, waiting=300) == 3000
    assert total(card, 1000, waiting=390) == 3150
    assert total(card, 1000, waiting=9000) == 3500
    # 2,125 m adds exactly 100 paise at ₹8/km; to a whole rupee that is unchanged.
    for mode, expected in ((Rounding.DOWN, 0), (Rounding.UP, 100), (Rounding.HALF_UP, 100),
                           (Rounding.HALF_EVEN, 0)):
        rupee = policy(slabs=(DistanceSlab(None, 500),), rounding=mode, rounding_unit_minor=100)
        assert total(rupee, 2100) == 3000 + expected, mode  # 50 paise, exactly half


@settings(max_examples=200, deadline=None)
@given(
    st.integers(0, 60_000), st.integers(0, 60_000), st.integers(0, 5000), st.integers(1, 20_000),
    st.integers(0, 5000), st.integers(0, 5000), st.sampled_from(list(Rounding)),
    st.sampled_from([1, 5, 50, 100]),
)
def test_payout_is_exact_monotone_and_itemized(a, b, included, limit, r1, r2, mode, unit):
    card = policy(included_distance_m=included, rounding=mode, rounding_unit_minor=unit,
                  slabs=(DistanceSlab(limit, r1), DistanceSlab(None, r2)))
    low, high = sorted((a, b))
    assert total(card, low) <= total(card, high)
    exact = Fraction(0)
    for lower, upper, rate in ((included, limit, r1), (max(included, limit), None, r2)):
        end = high if upper is None else min(high, upper)
        exact += Fraction(max(0, end - lower) * rate, 1000)
    assert abs(total(card, high) - 3000 - exact) <= 2 * unit
    assert PayoutPolicy.from_dict(card.to_dict()) == card


def reconcile(card, **options):
    options.setdefault("completed_at", DEMO_NOW)
    options.setdefault("reported_minor", 3000)
    return reconcile_payout(card, **options)


def test_missing_evidence_is_indeterminate_with_a_reason():
    cases = [
        (reconcile(None, eligible_distance_m=100), ReasonCode.POLICY_MISSING),
        (reconcile(policy()), ReasonCode.DISTANCE_MISSING),
        (reconcile(policy(), eligible_distance_m=1, reported_minor=None),
         ReasonCode.REPORTED_PAYOUT_MISSING),
        (reconcile(policy(waiting=WaitingCharge(0, 1)), eligible_distance_m=1),
         ReasonCode.WAITING_TIME_MISSING),
        (reconcile(policy(effective_to=date(2026, 3, 1)), eligible_distance_m=1),
         ReasonCode.POLICY_NOT_EFFECTIVE),
    ]
    for result, reason in cases:
        assert result.status is PayoutStatus.INDETERMINATE
        assert result.reasons == (reason,)
        assert result.expected_minor is None and result.difference_minor is None


def test_effective_dates_use_the_policy_time_zone():
    card = policy(effective_from=date(2026, 3, 3))
    midnight = DEMO_NOW.replace(day=3, hour=0, minute=0)
    assert midnight.tzinfo is IST
    assert reconcile(card, completed_at=midnight, eligible_distance_m=1).status == "matches"
    before = midnight - timedelta(seconds=1)
    assert reconcile(card, completed_at=before, eligible_distance_m=1).status == "indeterminate"


def test_audited_distance_needs_coverage_and_carries_uncertainty():
    legs = [TripLeg(LegKind.DELIVERY, when(0), when(500))]
    card = policy(included_distance_m=1000)
    complete = audit(ride(0, 500), 500, legs=legs)
    result = reconcile(card, audit=complete, reported_minor=4598)
    assert result.eligible_distance_m == pytest.approx(3000, abs=10)
    low, high = result.expected_range_minor
    assert low < result.expected_minor < high
    assert result.status is PayoutStatus.WITHIN_UNCERTAINTY
    assert reconcile(card, audit=complete, reported_minor=3000).status is PayoutStatus.DIFFERS

    broken = audit([*ride(0, 200), *ride(260, 500)], 500, legs=legs)
    result = reconcile(card, audit=broken, reported_minor=4595)
    assert result.status is PayoutStatus.INDETERMINATE
    assert result.reasons == (ReasonCode.COVERAGE_INSUFFICIENT,)
    assert result.expected_minor is None

    unlabelled = reconcile(card, audit=audit(ride(0, 500), 500))
    assert ReasonCode.LEG_UNCLASSIFIED in unlabelled.reasons
    matched = policy(distance_basis=DistanceBasis.MATCHED_NETWORK)
    assert reconcile(matched, audit=complete).reasons == (ReasonCode.DISTANCE_MISSING,)
    shown = policy(distance_basis=DistanceBasis.DISPLAYED)
    assert reconcile(shown, audit=audit(ride(0, 500), 500, displayed_m=1000.0)).status == "matches"


def test_policies_reject_floats_unknown_currency_and_versions():
    with pytest.raises(TypeError):
        policy(base_fee_minor=30.0)
    for wrong in ("ABC", "usd", "XAU", ""):
        with pytest.raises(ValueError, match="ISO 4217"):
            policy(currency=wrong)
    incomplete = policy().to_dict()
    for name in ("currency", "timezone"):
        with pytest.raises(ValueError, match="Malformed"):
            PayoutPolicy.from_dict({k: v for k, v in incomplete.items() if k != name})
    with pytest.raises(ValueError, match="open-ended"):
        policy(slabs=(DistanceSlab(1000, 1),))
    with pytest.raises(ValueError, match="contract"):
        PayoutPolicy.from_dict({**policy().to_dict(), "contract": "lastmile/v9"})
    with pytest.raises(ValueError, match="Malformed"):
        PayoutPolicy.from_dict({**policy().to_dict(), "surge": 2})
