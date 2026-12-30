"""The JSON contract: schemas, examples and the errors of ``run_case``."""

from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from opentrace_ml.fieldkit import run_case
from opentrace_ml.fieldkit.service import OPERATIONS

SPEC = Path(__file__).resolve().parents[2] / "spec" / "fieldkit" / "v1"
EXAMPLES = SPEC / "examples"
CASES = sorted(p.name[: -len(".request.json")] for p in EXAMPLES.glob("*.request.json"))


def _registry() -> Registry:
    resources = []
    for path in SPEC.glob("*.schema.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(document)
        resources.append((document["$id"], Resource.from_contents(document)))
    return Registry().with_resources(resources)


REGISTRY = _registry()


def validator(operation: str, part: str) -> Draft202012Validator:
    base = "https://github.com/vrajpatell/opentrace-ml/spec/fieldkit/v1/"
    return Draft202012Validator(
        {"$ref": f"{base}{operation}.schema.json#/$defs/{part}"}, registry=REGISTRY
    )


def load(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def test_every_operation_has_a_schema_and_examples():
    assert {p.name.split(".")[0] for p in SPEC.glob("*.schema.json")} == {*OPERATIONS, "common"}
    assert {load(f"{c}.request.json")["operation"] for c in CASES} == set(OPERATIONS)
    statuses = {load(f"{c}.response.json")["status"] for c in CASES}
    assert statuses == {"ok", "needs_confirmation", "unavailable", "error"}


@pytest.mark.parametrize("name", CASES)
def test_example_follows_its_schema(name):
    request, response = load(f"{name}.request.json"), load(f"{name}.response.json")
    operation = request["operation"]
    requests = validator(operation, "request")
    if response["status"] == "error":
        assert not requests.is_valid(request)
    elif name != "unavailable.dataset":
        requests.validate(request)
    validator(operation, "response").validate(response)
    validator(operation, "response").validate(run_case(request))


def test_examples_are_current():
    script = Path(__file__).resolve().parents[2] / "scripts" / "fieldkit" / "make_examples.py"
    done = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_request_is_not_changed_and_answers_repeat():
    request = load("plan_route.with_pickup.request.json")
    before = copy.deepcopy(request)
    first, second = run_case(request), run_case(request)
    assert request == before
    first["metrics"] = second["metrics"] = {}
    assert first == second


@pytest.mark.parametrize(
    "request_",
    [None, [], "x", {}, {"schema_version": "2.0"}, {"schema_version": "1.0", "operation": "drop"},
     {"schema_version": "1.0", "operation": ["plan_route"], "dataset_id": "synthetic_town"},
     {"schema_version": "1.0", "operation": "plan_route", "dataset_id": 3},
     {"schema_version": "1.0", "operation": "plan_route", "dataset_id": "synthetic_town",
      "inputs": []}],
)
def test_malformed_envelopes_are_errors(request_):
    response = run_case(request_)
    assert response["status"] == "error"
    validator("plan_route", "response").validate(response)


@pytest.mark.parametrize("dataset_id", ["../secrets", "/etc", "UPPER", "", "a" * 80, "a/b"])
def test_dataset_ids_cannot_name_paths(dataset_id):
    request = {**load("validate_pin.consistent.request.json"), "dataset_id": dataset_id}
    response = run_case(request)
    assert response["status"] == "unavailable"
    assert "etc" not in json.dumps(response) and "secrets" not in json.dumps(response)


def _changed(name: str, **inputs) -> dict:
    request = load(f"{name}.request.json")
    request["inputs"].update(inputs)
    return request


@pytest.mark.parametrize(
    ("name", "inputs"),
    [
        ("validate_pin.consistent", {"pin": {"position": [22.3, 200]}}),
        ("validate_pin.consistent", {"pin": {"position": [73.2, 22.3], "accuracy_m": -1}}),
        ("validate_pin.consistent", {"pin": {"position": [73.2, 22.3], "accuracy_m": True}}),
        ("validate_pin.consistent", {"pin": {"position": [73.2, float("nan")]}}),
        ("plan_route.banned_turn", {"depart_at": "2027-01-15T14:00:00"}),
        ("plan_route.banned_turn", {"depart_at": "2020-01-15T14:00:00Z"}),
        ("rank_entrances.gate_closed", {"closures": [{"target_id": "nowhere", "is_open": True}]}),
        ("audit_trip.underpaid", {"reported_paise": 19.5}),
        ("audit_trip.underpaid", {"payout_policy": {"contract": "lastmile/v1"}}),
        ("process_trace.with_gap", {"consent": {"granted": False,
                                                "purposes": ["trace_processing"]}}),
        ("process_trace.with_gap", {"consent": {"granted": True,
                                                "purposes": ["distance_audit"]}}),
        ("benchmark.pins", {"cases": 10**9}),
    ],
)
def test_bad_inputs_are_errors(name, inputs):
    response = run_case(_changed(name, **inputs))
    assert response["status"] == "error", response["data"]
    assert response["data"]["message"]


def test_error_messages_and_logs_repeat_nothing_private(caplog):
    caplog.set_level(logging.DEBUG)
    request = _changed(
        "rank_entrances.gate_closed", address="Flat 904, Secret Towers",
        closures=[{"target_id": "gate:sunrise-main", "is_open": True,
                   "observed_at": "2027-01-15T12:55:00Z", "expires_at": "2027-01-16T12:55:00Z",
                   "source": "private-source-name", "reporter_id": "someone"}],
    )
    response = run_case(request)
    assert response["status"] == "error"
    assert "private-source-name" not in json.dumps(response)
    run_case(load("validate_pin.mismatch.request.json"))
    text = caplog.text
    assert "operation=validate_pin" in text
    for secret in ("73.2", "22.3", "Sunrise", "sunrise", "example-"):
        assert secret not in text


def test_unknown_stays_null_not_zero():
    response = run_case(load("validate_pin.no_accuracy.request.json"))
    assert response["data"]["original_pin"]["accuracy_m"] is None
    assert response["data"]["learned_door"] is None
    audit = run_case(load("audit_trip.no_rate_card.request.json"))["data"]
    assert audit["audit"]["displayed_m"] is None
    assert audit["payout"]["expected_paise"] is None


JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-(10**6), 10**6) | st.floats() | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner,
                                                                max_size=3),
    max_leaves=8,
)
FIELDS = st.sampled_from(["pin", "origin", "destination", "destination_id", "address", "fixes",
                          "consent", "closures", "arrivals", "pickup", "trip_start", "legs"])


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    name=st.sampled_from([c for c in CASES if not c.startswith(("benchmark", "real_map"))]),
    field=FIELDS, value=JSON,
)
def test_no_input_makes_run_case_raise(name, field, value):
    response = run_case(_changed(name, **{field: value}))
    assert response["status"] in ("ok", "needs_confirmation", "unavailable", "error")
    validator(load(f"{name}.request.json")["operation"], "response").validate(response)
