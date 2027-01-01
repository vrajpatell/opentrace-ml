"""Fixtures and schemas that Python and Go must both satisfy."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from opentrace_ml import GeoPoint
from opentrace_ml.lastmile import (
    AccessReport,
    LocationObservation,
    PayoutPolicy,
    calculate_payout,
    measure_observed_distance,
    reconcile_payout,
    resolve_access,
)
from opentrace_ml.lastmile.contracts import timestamp
from opentrace_ml.lastmile.network import schedule_from_dict
from opentrace_ml.lastmile.synthetic import build_network

ROOT = Path(__file__).parents[1]
FIXTURE = json.loads(
    (ROOT / "go/testdata/conformance/v1/lastmile.json").read_text(encoding="utf-8")
)
SCHEMA = json.loads((ROOT / "spec/v1/lastmile.schema.json").read_text(encoding="utf-8"))


def named(section):
    return pytest.mark.parametrize("case", FIXTURE[section], ids=lambda c: c["name"])


def validator(name):
    return Draft202012Validator({**SCHEMA, "$ref": f"#/$defs/{name}"})


def test_observations():
    for document in FIXTURE["valid_observations"]:
        observation = LocationObservation.from_dict(document)
        assert LocationObservation.from_dict(observation.to_dict()) == observation
        assert observation.latitude == document["position"][1]
        validator("location_observation").validate(document)
        validator("location_observation").validate(observation.to_dict())
    for document in FIXTURE["invalid_observations"]:
        with pytest.raises((TypeError, ValueError)) as caught:
            LocationObservation.from_dict(document)
        assert "73.2" not in str(caught.value)
        assert not validator("location_observation").is_valid(document), document


@named("access")
def test_access(case):
    request = case["request"]
    for report in request["reports"]:
        assert AccessReport.from_dict(report).to_dict() == report
        validator("access_report").validate(report)
    result = resolve_access(
        request["target_id"], at=timestamp(request["at"], "at"), now=timestamp(request["now"], "now"),
        vehicle=request["vehicle"], schedule=schedule_from_dict(request["schedule"]),
        standing=request["standing"],
        reports=[AccessReport.from_dict(r) for r in request["reports"]],
    )
    assert {
        "access": result.access, "reasons": list(result.reasons),
        "report_ids": list(result.report_ids),
    } == case["expected"]


@named("observed_distance")
def test_observed_distance(case):
    result = measure_observed_distance(
        [GeoPoint(**p) for p in case["points"]],
        duration_s=case["duration_s"], max_gap_s=case["max_gap_s"],
    )
    expected = case["expected"]
    for name in ("observed_m", "observed_s", "coverage"):
        assert getattr(result, name) == pytest.approx(expected[name], abs=1e-6)
    assert len(result.missing) == len(expected["missing"])
    for item, wanted in zip(result.missing, expected["missing"]):
        assert (item.start_s, item.end_s) == (wanted["start_s"], wanted["end_s"])
        assert item.displacement_m == (
            None if wanted["displacement_m"] is None
            else pytest.approx(wanted["displacement_m"], abs=1e-6)
        )


def test_policies():
    for document in FIXTURE["policies"].values():
        assert PayoutPolicy.from_dict(document).to_dict() == document
        validator("payout_policy").validate(document)
    for document in FIXTURE["invalid_policies"]:
        with pytest.raises((TypeError, ValueError)):
            PayoutPolicy.from_dict(document)


@named("payouts")
def test_payouts(case):
    policy = PayoutPolicy.from_dict(FIXTURE["policies"][case["policy"]])
    items = calculate_payout(
        policy, eligible_distance_m=case["eligible_distance_m"], waiting_s=case["waiting_s"]
    )
    assert [
        {"item": i.item, "amount_minor": i.amount_minor, "quantity": i.quantity} for i in items
    ] == case["expected_items"]


@named("reconciliations")
def test_reconciliations(case):
    policy = case["policy"] and PayoutPolicy.from_dict(FIXTURE["policies"][case["policy"]])
    trip = {**case["trip"], "completed_at": timestamp(case["trip"]["completed_at"], "completed_at")}
    result = reconcile_payout(policy, **trip)
    assert {
        "status": result.status, "expected_minor": result.expected_minor,
        "difference_minor": result.difference_minor, "reasons": list(result.reasons),
    } == case["expected"]


def test_schema_covers_the_network_document():
    Draft202012Validator.check_schema(SCHEMA)
    document = json.loads(json.dumps(build_network().to_dict()))
    validator("network").validate(document)
    broken = json.loads(json.dumps(document))
    broken["edges"][0]["access"]["bicycle"] = "allowed"
    assert not validator("network").is_valid(broken)
