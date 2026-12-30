"""End-to-end plans on the fictional neighbourhood, checked against answers worked out by hand.

Distances come from the layout in ``opentrace_ml.lastmile.synthetic``:

* pickup 140 m: 70 m left on Mill Road (rider at x=80, lane at x=150), 70 m down the lane;
* delivery 686 m: 80 (lane) + 90 + 54 (Kite Galli) + 90 + 160 (southbound) + 12 (U-turn)
  + 160 + 40 (northbound to the east gate);
* walk 129 m: 19 (gate) + 65 + 40 (to Tower B) + 5 (lift), or 40 for the stairs.
"""

import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from opentrace_ml.cli import _LASTMILE_SCENARIOS, main
from opentrace_ml.lastmile import (
    SCOOTER,
    DecisionStatus,
    LastMileRouter,
    PinStatus,
    Question,
    ReasonCode,
    plan_last_mile,
)
from opentrace_ml.lastmile.demo import format_demo, run_demo
from opentrace_ml.lastmile.entrances import FEATURE_VERSION
from opentrace_ml.lastmile.synthetic import (
    ADDRESS,
    CONFLICTING_ADDRESS,
    DEMO_NOW,
    SCENARIOS,
    build_network,
    build_scenario,
)

PICKUP = ("mill-2-fwd", "tamarind-1")
DELIVERY = (
    "tamarind-1", "kite-galli-east-fwd", "kite-galli-west-fwd", "sb-3", "sb-4",
    "u-turn-south", "nb-2", "nb-3",
)
WALK = ("east-gate-walk-fwd", "walk-garden-east-rev", "walk-tower-b-fwd", "lift-b-fwd")


def plan(name):
    return plan_last_mile(**build_scenario(name).arguments)


def states(decision):
    return {
        a.entrance_id: (group, tuple(a.reasons))
        for group in ("ranked", "unconfirmed", "eliminated")
        for a in getattr(decision, group)
    }


def test_base_scenario_matches_the_hand_worked_answer():
    result = plan("base")
    assert result.status is DecisionStatus.CONFIRMED
    assert result.questions == ()

    assert result.pickup.selected.entrance_id == "tawa-service-door"
    assert states(result.pickup) == {
        "tawa-service-door": ("ranked", ()),
        "tawa-dining-door": ("eliminated", (ReasonCode.PURPOSE_MISMATCH,)),
        "tawa-old-kitchen": ("eliminated", (ReasonCode.SUPERSEDED_SITE,)),
    }
    assert result.dropoff.selected.entrance_id == "east-gate"
    assert states(result.dropoff) == {
        "east-gate": ("ranked", ()),
        "west-gate": ("eliminated", (ReasonCode.REPORTED_CLOSED,)),
    }
    # The pin is beside the west gate, so the plan must say why it was not used.
    assert result.dropoff.reasons == (
        ReasonCode.ONLY_REACHABLE_ENTRANCE, ReasonCode.NEAREST_ENTRANCE_BLOCKED,
    )

    assert result.pickup_path.edge_ids == PICKUP
    assert result.pickup_path.distance_m == pytest.approx(140, abs=1)
    assert result.delivery_path.edge_ids == DELIVERY
    assert result.delivery_path.distance_m == pytest.approx(686, abs=1)
    assert result.walking_path.edge_ids == WALK
    assert result.walking_path.distance_m == pytest.approx(129, abs=1)
    assert ReasonCode.WALKING_HANDOFF in result.reasons
    assert result.pin_check.status is PinStatus.CONSISTENT
    assert ReasonCode.PIN_NOT_ON_PERMITTED_ROAD in result.pin_check.reasons


def test_blocking_the_u_turn_leaves_no_permitted_ride_and_no_invented_one():
    result = plan("u_turn_blocked")
    assert result.status is DecisionStatus.NO_PERMITTED_OPTION
    assert result.delivery_path is None and result.walking_path is None
    assert result.dropoff.selected is None
    assert states(result.dropoff) == {
        "east-gate": ("eliminated", (ReasonCode.NO_VEHICLE_ROUTE,)),
        "west-gate": ("eliminated", (ReasonCode.REPORTED_CLOSED,)),
    }
    assert result.questions == (Question.NO_ROUTE_CONTACT_SUPPORT,)
    assert result.pickup_path.edge_ids == PICKUP


def test_conflicting_address_asks_instead_of_choosing_a_society():
    result = plan("conflicting_address")
    assert result.status is DecisionStatus.NEEDS_CONFIRMATION
    assert result.pin_check.status is PinStatus.AMBIGUOUS
    assert result.pin_check.reasons == (
        ReasonCode.COMPETING_PLACES, ReasonCode.ADDRESS_FIELD_CONFLICT,
    )
    assert result.pin_check.competing_place_ids == ("neelkamal-east", "neelkamal-south")
    assert result.pin_check.place_id is None
    assert result.dropoff is None and result.delivery_path is None
    assert result.questions == (Question.CONFIRM_ADDRESS,)


def test_expired_closure_does_not_reopen_the_gate():
    result = plan("expired_gate_report")
    assert result.status is DecisionStatus.CONFIRMED
    assert result.dropoff.selected.entrance_id == "east-gate"
    group, reasons = states(result.dropoff)["west-gate"]
    assert group == "unconfirmed"
    assert ReasonCode.CLOSURE_REPORT_EXPIRED in reasons

    blocked = plan("u_turn_blocked_expired_report")
    assert blocked.status is DecisionStatus.NEEDS_CONFIRMATION
    assert blocked.dropoff.selected is None and blocked.delivery_path is None
    assert blocked.questions == (Question.CONFIRM_ENTRANCE_ACCESS,)


def test_lift_outage_uses_the_stairs_and_unmapped_tower_stops_at_the_gate():
    outage = plan("lift_outage")
    assert outage.status is DecisionStatus.CONFIRMED
    assert outage.walking_path.edge_ids == (*WALK[:3], "stairs-b-fwd")
    assert outage.walking_path.distance_m == pytest.approx(164, abs=1)

    tower_c = plan("tower_c")
    assert tower_c.status is DecisionStatus.CONFIRMED
    assert tower_c.walking_path is None
    assert ReasonCode.INTERIOR_NOT_AUTHORIZED in tower_c.reasons
    assert tower_c.questions == (Question.ASK_INTERNAL_DIRECTIONS,)


@pytest.mark.parametrize("name", SCENARIOS)
def test_no_plan_breaks_a_rule_or_depends_on_input_order(name):
    arguments = build_scenario(name).arguments
    result = plan_last_mile(**arguments)
    network = arguments["network"]
    router = LastMileRouter(network, now=DEMO_NOW, reports=arguments["reports"])
    for path in (result.pickup_path, result.delivery_path):
        if path is not None:
            assert path.confirmed
            assert router.check_path(path.portions, SCOOTER, depart_at=DEMO_NOW) == ()
            assert not {"footpath-fwd", "footpath-rev", "broken-divider"} & set(path.edge_ids)
    pickup, dropoff = arguments["pickup"], arguments["dropoff"]
    shuffled = {
        **arguments,
        "reports": arguments["reports"][::-1],
        "pickup": type(pickup)(pickup.pin, pickup.entrances[::-1], pickup.destination_id),
        "dropoff": type(dropoff)(dropoff.pin, dropoff.entrances[::-1], address=dropoff.address),
    }
    assert plan_last_mile(**shuffled).as_dict() == result.as_dict()


def test_a_ranker_cannot_bring_back_an_eliminated_gate():
    class LovesTheWestGate:
        feature_version = FEATURE_VERSION
        auto_threshold = 0.0

        def scores(self, features):
            return [1e9 * row["is_nearest_to_pin"] for row in features]

        def probabilities(self, features):
            return [1.0] * len(features)

    result = plan_last_mile(**build_scenario("base").arguments, ranker=LovesTheWestGate())
    assert result.dropoff.ranker == "learned"
    assert result.dropoff.selected.entrance_id == "east-gate"


def test_stale_rider_position_needs_confirmation():
    arguments = build_scenario("base").arguments
    rider = arguments["rider"]
    old = type(rider)(
        rider.latitude, rider.longitude, rider.accuracy_m,
        DEMO_NOW.replace(hour=12), rider.source, rider.heading_deg, rider.speed_m_s,
    )
    result = plan_last_mile(**{**arguments, "rider": old})
    assert result.status is DecisionStatus.NEEDS_CONFIRMATION
    assert ReasonCode.ORIGIN_STALE in result.reasons


def test_only_the_flyover_crosses_without_a_junction():
    crossings = build_network().crossings_without_junction()
    assert crossings == [
        ("flyover-fwd", "nb-2"), ("flyover-fwd", "sb-4"),
        ("flyover-rev", "nb-2"), ("flyover-rev", "sb-4"),
    ]


# --- Demo and command line -----------------------------------------------------------


def test_demo_runs_offline_and_reports_each_question(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The demo attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    report = run_demo()
    tracking = report["tracking"]
    left = tracking["pickup_left_at_s"]
    gps = [(s["at_s"] - left, s["gps"]) for s in tracking["phone_changes"] if s["at_s"] > left + 20]
    # Fixes stop 30 s after leaving; the last one is trusted for 6 s, projected for 15 s.
    assert gps[:4] == [(38, "degraded"), (46, "stale"), (70, "recovering"), (74, "fresh")]
    shown = {s["gps"]: s["position_shown"] for s in tracking["phone_changes"]}
    assert shown["stale"] == "none"
    # Network lost at +85 s: the dispatcher goes stale while the phone stays fresh.
    offline = [s for s in tracking["dispatcher_changes"] if s["at_s"] - left > 85]
    assert [s["gps"] for s in offline] == ["degraded", "stale", "stale", "fresh"]
    assert "network_stale" in offline[2]["reasons"]
    assert tracking["replay"] == {
        "replayed": 21, "duplicates_ignored": 1, "lost": 0, "final_disagreement_m": 0.0,
    }

    complete = report["distance_audits"]["complete_recording"]
    assert complete["coverage"] == 1
    assert complete["distance"]["matched_m"] == pytest.approx(140 + 686, abs=15)
    assert complete["payout"]["status"] == "matches"
    gap = report["distance_audits"]["with_gps_gap"]
    assert gap["coverage"] == pytest.approx(1 - 40 / 466, abs=0.01)
    assert [
        (m["displacement_m"] is not None) for m in gap["distance"]["missing"]
    ] == [True]
    # The 40 s gap hides about 200 m; none of it may appear in a distance.
    assert gap["distance"]["matched_m"] == pytest.approx(826 - 200, abs=20)
    assert gap["distance"]["cleaned_m"] < 826 - 180
    assert gap["payout"]["status"] == "indeterminate"
    assert gap["payout"]["expected_paise"] is None
    assert gap["payout"]["reasons"] == ["coverage_insufficient"]

    agreed = report["payout_example_with_agreed_distance"]
    assert (agreed["expected_paise"], agreed["difference_paise"]) == (4000, 400)


@pytest.mark.parametrize("name", SCENARIOS)
def test_demo_text_and_json_work_for_every_scenario(name, capsys, tmp_path):
    main(["lastmile-demo", "--scenario", name])
    text = capsys.readouterr().out
    assert "Fictional" in text and f"Scenario: {name}" in text
    main(["lastmile-demo", "--scenario", name, "--output", str(tmp_path / "report.json")])
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["plan"]["contract"] == "lastmile/v1"
    assert format_demo(report) == text.rstrip("\n")


def test_cli_scenarios_match_the_package():
    assert _LASTMILE_SCENARIOS == SCENARIOS


# --- Privacy -------------------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIOS)
def test_plan_output_and_reprs_hide_addresses_and_coordinates(name):
    arguments = build_scenario(name).arguments
    result = plan_last_mile(**arguments)
    objects = [result, *arguments.values(), result.pin_check, result.pickup, result.dropoff]
    objects += [*arguments["pickup"].entrances, arguments["dropoff"].address, *arguments["reports"]]
    text = json.dumps(result.as_dict()) + " ".join(map(repr, objects))
    text += json.dumps(run_demo(name))
    for secret in ("B-402", "C-101", '"402"', "Hanuman", "Kite Nagar", "390099"):
        assert secret not in text
    # Any latitude or longitude of the neighbourhood, to 100 m or better.
    assert not re.search(r"\b(22\.(2[6-9]|3)|73\.(19|20))\d", text)
    for line in (ADDRESS, CONFLICTING_ADDRESS):
        assert line not in text


def test_the_guide_example_runs_as_written():
    guide = (Path(__file__).parents[1] / "docs/LAST_MILE.md").read_text(encoding="utf-8")
    code = guide.split("```python\n")[1].split("```")[0]
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert f"# {result.stdout.strip()}\n" in code


def test_the_quick_benchmark_runs(tmp_path):
    root, report = Path(__file__).parents[1], tmp_path / "report.json"
    subprocess.run(
        [sys.executable, root / "examples/benchmark_last_mile.py", "--quick", "--output", report],
        check=True, capture_output=True, timeout=300,
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["routing"]["prohibited_traversals"] == 0
    assert "Synthetic data only" in result["statement"]
