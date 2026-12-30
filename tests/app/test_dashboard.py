"""Optional app tests. The core package has no FastAPI dependency."""

import json
import secrets
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from apps.lastmile import adapter, server
from apps.lastmile.contract import Case, Result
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
    assert trace["payout"]["expected_paise"] is None
    assert trace["observed_m"] < trace["audit"]["raw_gps_m"]
    assert not any(30 < f["t"] < 70 for f in trace["frames"])
    frames = run(signal="jump")["data"]["trace"]["frames"]
    assert any(f["clean"] is None for f in frames)
    assert any(f["offline"] for f in run(signal="outage")["data"]["trace"]["frames"])
    base = run()["data"]["trace"]["payout"]
    assert (
        run(card={"incentive": 101})["data"]["trace"]["payout"]["expected_paise"]
        == base["expected_paise"] + 101
    )


def test_bench_matches_file():
    case = Case(**{**BASE, "operation": "benchmark", "dataset_id": "last_mile_synthetic"})
    assert adapter.dashboard(case)["data"] == json.loads(adapter.REPORT.read_text())


def test_backend_boundary(monkeypatch):
    monkeypatch.setenv("LASTMILE_BACKEND", "fieldkit")
    monkeypatch.setitem(sys.modules, "opentrace_ml.fieldkit", None)
    assert run()["status"] == "unavailable"
    calls = []

    def capture(request):
        calls.append(request)
        return server.envelope({}, {"source": "test"})

    monkeypatch.setitem(sys.modules, "opentrace_ml.fieldkit", SimpleNamespace(run_case=capture))
    assert run()["provenance"]["source"] == "test"
    assert calls == [BASE]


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
