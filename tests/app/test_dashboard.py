"""Optional app tests. The core package has no FastAPI dependency."""

import json
import secrets
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from apps.lastmile import adapter, server
from apps.lastmile.contract import CHOICES, REAL_MAP, Case, Result
from apps.lastmile.traces import parse_upload

client = TestClient(server.app)
BASE = {
    "schema_version": "1.0",
    "operation": "plan_route",
    "dataset_id": "neelkamal-fixture/1",
    "inputs": {},
    "options": {},
}
CSV = b"longitude,latitude,timestamp\n73.2,22.3,2026-03-01T01:00:00Z\n73.2001,22.3,2026-03-01T01:00:02Z\n"
GPX = b'<gpx><trk><trkseg><trkpt lat="22.3" lon="73.2"><time>2026-03-01T01:00:00Z</time></trkpt><trkpt lat="22.3" lon="73.2001"><time>2026-03-01T01:00:02Z</time></trkpt></trkseg></trk></gpx>'


def run(**inputs):
    return adapter.dashboard(Case(**{**BASE, "inputs": inputs}))


def test_public_api():
    assert client.get("/healthz").status_code == 200
    assert not client.get("/api/config").json()["private"]
    response = client.post("/api/case", json=BASE)
    assert response.status_code == 200, response.text
    r = Result.model_validate(response.json())
    assert r.status == "ok" and r.provenance["synthetic"]
    assert round(r.metrics["delivery_m"]) == 686
    assert (
        r.data["unrestricted_m"] < r.metrics["delivery_m"] < r.data["alternatives"][0]["distance_m"]
    )
    assert r.data["modes"]["walking"]["distance_m"] is None
    assert r.data["modes"]["car"]["distance_m"] > r.metrics["delivery_m"]
    assert r.data["pin"][0] > 70 and r.data["pin"][1] < 23
    assert response.headers["cache-control"] == "no-store"
    assert client.post("/api/upload/csv", content=CSV).status_code == 403
    assert client.post("/api/case", content=b"x" * 8193).status_code == 413


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": "2"},
        {"operation": "other"},
        {"dataset_id": "private"},
        {"inputs": {"position": [22, 73]}},
        {"inputs": {"card": {"base": 1.2}}},
        {"inputs": {"trace": "sensitive"}},
        {"options": {"address": "sensitive"}},
    ],
)
def test_reject_untrusted_input(update):
    r = client.post("/api/case", json={**BASE, **update})
    assert r.status_code == 422 and "sensitive" not in r.text


def test_scenarios():
    assert run(scenario="u_turn_blocked")["data"]["trace"] is None
    assert run(scenario="conflicting_address")["status"] == "needs_confirmation"
    assert run(scenario="tower_c")["data"]["plan"]["walking_path"] is None
    assert run(scenario="lift_outage")["data"]["plan"]["walking_path"]["portions"][-1][
        "edge_id"
    ].startswith("stairs")
    assert run(position=[73.204, 22.304])["data"]["plan"]["pin_check"]["requires_confirmation"]
    for code in ("en", "hi", "gu"):
        assert run(address_id=code)["data"]["plan"]["pin_check"]["status"] == "consistent"


def test_trace_evidence_and_price():
    trace = run(signal="gps_gap")["data"]["trace"]
    assert trace["audit"]["missing"] and trace["coverage"] < 0.95
    assert trace["payout"]["expected_minor"] is None
    assert trace["observed_m"] < trace["audit"]["raw_gps_m"]
    assert not any(30 < f["t"] < 70 for f in trace["frames"])
    frames = run(signal="jump")["data"]["trace"]["frames"]
    assert any(f["clean"] is None for f in frames)
    assert any(f["offline"] for f in run(signal="outage")["data"]["trace"]["frames"])
    base = run()["data"]["trace"]["payout"]
    assert (
        run(card={"incentive": 101})["data"]["trace"]["payout"]["expected_minor"]
        == base["expected_minor"] + 101
    )


def test_bench_matches_file():
    case = Case(**{**BASE, "operation": "benchmark", "dataset_id": "last_mile_synthetic"})
    assert adapter.dashboard(case)["data"] == json.loads(adapter.REPORT.read_text())


REAL = {**BASE, "dataset_id": "vadodara_demo"}


@pytest.fixture
def fieldkit(monkeypatch):
    monkeypatch.setenv("LASTMILE_BACKEND", "fieldkit")

    def ask(operation="plan_route", **inputs):
        return adapter.dashboard(Case(**{**REAL, "operation": operation, "inputs": inputs}))

    return ask


def test_each_map_needs_its_backend(monkeypatch):
    real = Case(**REAL)
    assert adapter.dashboard(real)["status"] == "unavailable"
    assert client.get("/api/config").json()["site"] is None
    assert client.get("/api/basemap").status_code == 404
    monkeypatch.setenv("LASTMILE_BACKEND", "fieldkit")
    assert run()["status"] == "unavailable"
    monkeypatch.setitem(sys.modules, "opentrace_ml.fieldkit", None)
    missing = adapter.dashboard(real)
    assert missing["status"] == "unavailable" and "not installed" in missing["warnings"][0]


@pytest.mark.parametrize(
    "inputs",
    [
        {"scenario": "tower_c"},
        {"destination": "east-gate"},
        {"address_id": "a"},
        {"position": [73.2, 22.3]},
    ],
)
def test_maps_do_not_share_options(inputs):
    assert client.post("/api/case", json={**REAL, "inputs": inputs}).status_code == 422


def test_real_map_settings_match_the_accepted_options(fieldkit):
    config = client.get("/api/config").json()
    site, allowed = config["site"], CHOICES[REAL_MAP]
    assert set(site["scenarios"]) == allowed["scenario"]
    assert set(site["pickups"]) == allowed["pickup"]
    assert set(site["destinations"]) == allowed["destination"]
    assert {"fixture", *config["addresses"]} == allowed["address_id"]


def test_basemap_is_real_and_credited(fieldkit):
    base = client.get("/api/basemap").json()
    assert "OpenStreetMap contributors" in base["attribution"]
    roles = {f["properties"]["role"] for f in base["features"]}
    assert roles == {"street", "building"}
    assert any("scooter" in f["properties"].get("barred", ()) for f in base["features"])


def test_real_map_requests_follow_the_contract(fieldkit, monkeypatch):
    """Every request sent for every page is accepted, and none is answered here."""
    from opentrace_ml import fieldkit as library

    sent, answer = [], library.run_case

    def record(request):
        sent.append(json.loads(json.dumps(request)))
        return answer(request)

    monkeypatch.setattr(library, "run_case", record)
    for operation in ("validate_pin", "rank_entrances", "plan_route", "process_trace"):
        fieldkit(operation)
    fieldkit("audit_trip")
    assert {r["operation"] for r in sent} == {
        "validate_pin",
        "rank_entrances",
        "plan_route",
        "process_trace",
        "audit_trip",
    }
    assert all(answer(r)["status"] != "error" for r in sent)


def test_real_map_delivery(fieldkit):
    r = fieldkit()
    plan = r["data"]["plan"]
    assert r["status"] == "needs_confirmation" and "check_turn_signs" in plan["questions"]
    assert plan["dropoff"]["selected"]["title"] == "South gate"
    assert plan["delivery_path"]["streets"][0] == plan["pickup"]["selected"]["title"]
    assert r["metrics"]["delivery_m"] == plan["delivery_path"]["distance_m"]
    assert set(r["data"]["modes"]) == {"scooter", "motorcycle", "car", "walking"}
    roles = {f["properties"]["role"] for f in r["geojson"]["features"]}
    assert {"to_pickup", "delivery", "walking", "footprint", "customer_pin"} <= roles
    assert r["provenance"]["attribution"]


def test_real_map_gates(fieldkit):
    closed = fieldkit(scenario="gate_closed")["data"]["plan"]
    assert closed["dropoff"]["selected"]["title"] == "North gate"
    assert closed["dropoff"]["eliminated"][0]["reasons"] == ["reported_closed"]
    shut = (
        {"scenario": "all_gates_closed"},
        {"scenario": "gate_closed", "destination": "south-gate"},
    )
    for inputs in shut:
        r = fieldkit(**inputs)
        assert r["status"] == "unavailable" and r["warnings"]
        assert r["data"]["trace"] is None and r["metrics"]["delivery_m"] is None
        assert r["data"]["plan"]["dropoff"]["selected"] is None
        roles = {f["properties"]["role"] for f in r["geojson"]["features"]}
        assert not roles & {"to_pickup", "delivery", "walking"}
        assert all(m["distance_m"] is None for m in r["data"]["modes"].values())


def test_real_map_pins_are_never_moved(fieldkit):
    assert fieldkit("validate_pin")["status"] == "ok"
    for inputs in ({"scenario": "wrong_pin"}, {"position": [73.1401, 22.3205]}):
        r = fieldkit("validate_pin", **inputs)
        assert r["data"]["plan"]["pin_check"]["requires_confirmation"]
        pin = next(f for f in r["geojson"]["features"] if f["properties"]["role"] == "customer_pin")
        assert pin["geometry"]["coordinates"] == r["data"]["pin"]
        if "position" in inputs:
            assert r["data"]["pin"] == inputs["position"]
    conflict = fieldkit("validate_pin", scenario="conflicting_address")["data"]["plan"]
    assert "address_names_other_place" in conflict["pin_check"]["reasons"]
    for code in ("en", "hi", "gu"):
        assert fieldkit("validate_pin", address_id=code)["data"]["address"]["locality"] == "Gotri"


def test_real_map_trace_and_price(fieldkit):
    trace = fieldkit("process_trace")["data"]["trace"]
    assert all(f["kalman"] and f["uncertainty"] and f["matched"] for f in trace["frames"][1:-1])
    assert trace["audit"]["planned_m"] == fieldkit()["metrics"]["delivery_m"]
    more = fieldkit("audit_trip", card={"incentive": 101})["data"]["trace"]["payout"]
    assert more["expected_minor"] == trace["payout"]["expected_minor"] + 101
    gap = fieldkit("process_trace", signal="gps_gap")
    frames = gap["data"]["trace"]["frames"]
    assert gap["status"] == "needs_confirmation"
    assert gap["data"]["trace"]["audit"]["missing"]
    assert gap["data"]["trace"]["payout"]["expected_minor"] is None
    assert not any(30 < f["t"] < 70 for f in frames)
    assert any(f["matched"] for f in frames if f["t"] >= 70)


def test_real_map_benchmark_is_labelled_simulated(fieldkit):
    r = fieldkit("benchmark")
    assert set(r["data"]["suites"]) == {"pins", "gates", "routing"}
    assert any("not field accuracy" in w for w in r["warnings"])


def test_a_rejected_request_is_a_defect(fieldkit, monkeypatch):
    from opentrace_ml import fieldkit as library

    bad = server.envelope({"message": "x"}, {}, status="error")
    monkeypatch.setattr(library, "run_case", lambda request: bad)
    with pytest.raises(RuntimeError):
        fieldkit()


def test_private_upload(monkeypatch):
    token = secrets.token_urlsafe(36)
    monkeypatch.setattr(server, "PRIVATE", True)
    monkeypatch.setattr(server, "TOKEN", token)
    url = "/api/upload/csv"
    headers = {"Authorization": "Bearer " + token}
    assert client.post(url, content=CSV).status_code == 401
    assert client.post(url, headers=headers, content=CSV).status_code == 400
    headers["x-trip-consent"] = "distance_audit"
    assert client.post(url, headers=headers, content=b"x" * (server.LIMIT + 1)).status_code == 413
    bad = client.post(url, headers=headers, content=b"private-name")
    assert bad.status_code == 422 and "private-name" not in bad.text
    r = client.post(url, headers=headers, content=CSV)
    assert r.status_code == 200, r.text
    assert r.json()["data"]["trace"]["audit"]["matched_m"] is None
    assert r.json()["data"]["trace"]["basis"] == "cleaned_gps"


def test_file_formats():
    geo = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[73.2, 22.3], [73.2001, 22.3]],
                    },
                    "properties": {"times": ["2026-03-01T01:00:00Z", "2026-03-01T01:00:02Z"]},
                }
            ],
        }
    ).encode()
    for raw, fmt in [(CSV, "csv"), (GPX, "gpx"), (geo, "geojson")]:
        assert len(parse_upload(raw, fmt)) == 2
        with pytest.raises((ValueError, TypeError)):
            parse_upload(raw.replace(b"Z", b""), fmt)
    with pytest.raises(ValueError):
        parse_upload(b'<!DOCTYPE gpx [<!ENTITY foo "x">]>' + GPX, "gpx")


def test_hard_timeout():
    assert server.execute(Case(**BASE), timeout=0).status_code == 504
