"""Write the example requests and responses in ``spec/fieldkit/v1/examples``.

    python scripts/fieldkit/make_examples.py            # rewrite them
    python scripts/fieldkit/make_examples.py --check    # fail if they are out of date

Every request fixes ``options.now``, and timings are removed from the responses, so
the files are the same on every run. All people, pins, trips and rates are invented.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

from opentrace_ml.fieldkit import run_case
from opentrace_ml.lastmile._geometry import from_xy
from opentrace_ml.lastmile.synthetic import synthetic_fixes

FOLDER = Path(__file__).resolve().parents[2] / "spec" / "fieldkit" / "v1" / "examples"
NOW = "2027-01-15T13:00:00+05:30"
RATE_CARD = {
    "contract": "lastmile/v1", "policy_id": "invented-rate-card", "version": "1",
    "currency": "INR", "effective_from": "2026-01-01", "effective_to": None,
    "timezone": "Asia/Kolkata", "base_fee_paise": 2000, "included_distance_m": 1000,
    "slabs": [{"up_to_m": 5000, "paise_per_km": 600}, {"up_to_m": None, "paise_per_km": 800}],
    "eligible_legs": ["to_pickup", "delivery"], "distance_basis": "cleaned_gps",
    "distance_cap_paise": None, "waiting": None, "incentives": [], "rounding": "half_up",
    "rounding_unit_paise": 1, "minimum_coverage": 0.9,
}


def at(x: float, y: float) -> list[float]:
    """Metres east and north of the synthetic town's origin, as longitude, latitude."""
    lat, lon = from_xy(x, y, (22.3, 73.2))
    return [round(lon, 7), round(lat, 7)]


def ride(points: list[tuple[float, float]], seed: int, skip: range = range(0)) -> list[dict]:
    rng = random.Random(seed)
    line = [from_xy(x, y, (22.3, 73.2)) for x, y in points]
    fixes = synthetic_fixes(line, start=datetime.fromisoformat(NOW) - timedelta(minutes=20),
                            speed_m_s=6.0, interval_s=5.0)
    found = []
    for i, fix in enumerate(fixes):
        if i in skip:
            continue
        lat, lon = from_xy(rng.gauss(0, 4), rng.gauss(0, 4), (fix.latitude, fix.longitude))
        found.append({"position": [round(lon, 7), round(lat, 7)], "accuracy_m": 6.0,
                      "observed_at": fix.observed_at.isoformat()})
    return found


def requests() -> dict[str, dict]:
    def case(operation: str, inputs: dict, dataset: str = "synthetic_town", **options) -> dict:
        return {"schema_version": "1.0", "operation": operation, "dataset_id": dataset,
                "inputs": inputs, "options": {"now": NOW, **options}}

    tower = "sunrise-tower-b"
    arrivals = [
        {"trip_id": f"example-{i}", "position": at(160 + dx, 36 + dy), "accuracy_m": 8.0,
         "observed_at": f"2027-01-{i + 1:02d}T19:30:00+05:30", "dwell_s": 90,
         "handover_confirmed": True}
        for i, (dx, dy) in enumerate(((1, 2), (-3, 0), (2, -2), (0, 3)))
    ]
    loop = [(0, 280), (0, 14), (0, 0), (300, 0), (600, 0), (900, 0), (900, -240)]
    trip = ride(loop, 3)
    start, end = trip[0]["observed_at"], trip[-1]["observed_at"]
    demo_pin, demo_id, demo_from = DEMO
    return {
        "validate_pin.consistent": case("validate_pin", {
            "pin": {"position": at(158, 172), "accuracy_m": 8.0}, "destination_id": tower}),
        "validate_pin.mismatch": case("validate_pin", {
            "pin": {"position": at(162, -30), "accuracy_m": 9.0}, "destination_id": tower,
            "address": "Tower B, Sunrise Residency, near Hanuman Temple",
            "arrivals": arrivals,
            "consent": {"granted": True, "purposes": ["entrance_inference"]}}),
        "validate_pin.no_accuracy": case("validate_pin", {
            "pin": {"position": at(205, 178), "accuracy_m": None}, "destination_id": tower}),
        "validate_pin.address_not_resolved": case("validate_pin", {
            "pin": {"position": at(205, 178), "accuracy_m": 10.0}, "address": "Near the big tree"}),
        "rank_entrances.one_open": case("rank_entrances", {
            "origin": {"position": at(700, 15), "accuracy_m": 6.0}, "destination_id": tower}),
        "rank_entrances.gate_closed": case("rank_entrances", {
            "origin": {"position": at(700, 15), "accuracy_m": 6.0}, "destination_id": tower,
            "closures": [{
                "target_id": "gate:sunrise-main", "is_open": False,
                "observed_at": "2027-01-15T12:55:00+05:30",
                "expires_at": "2027-01-15T15:00:00+05:30", "source": "society",
                "reporter_id": "example-guard"}]}),
        "plan_route.banned_turn": case("plan_route", {
            "origin": {"position": at(20, 0), "accuracy_m": 5.0, "heading_deg": 90},
            "destination": {"position": at(303, -100)}}),
        "plan_route.with_pickup": case("plan_route", {
            "origin": {"position": at(2, 250), "accuracy_m": 5.0},
            "pickup": {"destination_id": "place:annapurna"},
            "destination": {"destination_id": tower}}, alternatives=1),
        "plan_route.ride_then_walk": case("plan_route", {
            "origin": {"position": at(20, 0), "accuracy_m": 5.0},
            "destination": {"position": at(752, 110)}}),
        "plan_route.closed_at_night": {
            **case("plan_route", {
                "origin": {"position": at(20, 0), "accuracy_m": 5.0},
                "destination": {"position": at(450, -190)}}),
            "options": {"now": "2027-01-15T23:30:00+05:30"}},
        "plan_route.outside_dataset": case("plan_route", {
            "origin": {"position": at(20, 0), "accuracy_m": 5.0},
            "destination": {"position": [72.8777, 19.076]}}),
        "process_trace.with_gap": case("process_trace", {
            "fixes": ride(loop, 5, range(20, 32)),
            "consent": {"granted": True, "purposes": ["trace_processing"]}}),
        "process_trace.no_consent": case("process_trace", {"fixes": trip[:3]}),
        "audit_trip.underpaid": case("audit_trip", {
            "fixes": trip, "trip_start": start, "trip_end": end,
            "legs": [{"kind": "delivery", "start": start, "end": end}],
            "displayed_m": 1300, "planned_m": 1420, "payout_policy": RATE_CARD,
            "reported_paise": 1900, "waiting_s": 0,
            "consent": {"granted": True, "purposes": ["distance_audit"]}}),
        "audit_trip.no_rate_card": case("audit_trip", {
            "fixes": trip, "trip_start": start, "trip_end": end, "reported_paise": 1900,
            "consent": {"granted": True, "purposes": ["distance_audit"]}}),
        "benchmark.pins": case("benchmark", {"suite": "pins", "cases": 100, "seed": 1}),
        "real_map.validate_pin": case("validate_pin", {
            "pin": {"position": demo_pin, "accuracy_m": 8.0}, "destination_id": demo_id},
            "vadodara_demo"),
        "real_map.rank_entrances": case("rank_entrances", {
            "origin": {"position": demo_from, "accuracy_m": 8.0}, "destination_id": demo_id},
            "vadodara_demo"),
        "real_map.plan_route": case("plan_route", {
            "origin": {"position": demo_from, "accuracy_m": 8.0},
            "destination": {"destination_id": demo_id}}, "vadodara_demo", alternatives=1),
        "error.unknown_field": {**case("plan_route", {}), "inputs": {"orgin": {}}},
        "unavailable.dataset": case("validate_pin", {}, "ahmedabad_city"),
    }


def _pick_demo() -> tuple[list[float], str, list[float]]:
    """A compound in the demo area with two gates, chosen by a fixed rule."""
    from opentrace_ml.fieldkit import load_dataset
    from opentrace_ml.fieldkit.doors import find_destination
    from opentrace_ml.lastmile import SCOOTER

    data = load_dataset("vadodara_demo")
    compound = max(data.compounds, key=lambda c: (len(c.gate_ids), len(c.building_ids),
                                                  c.compound_id))
    building = min(compound.building_ids)
    destination = find_destination(data, building)
    assert destination is not None
    lat, lon = from_xy(60, 20, destination.centre)
    tables = data.routing.tables(SCOOTER)
    roads = [
        e for e in data.network.edges.values()
        if tables.access[data.routing.number[e.edge_id]] == 2 and e.length_m > 60
        and data.box.contains(*e.coordinates[0])
        and data.network.rules[e.edge_id].road_class == "residential"
    ]
    far = max(roads, key=lambda e: (abs(e.coordinates[0][0] - destination.centre[0]), e.edge_id))
    start = far.coordinates[0]
    return ([round(lon, 7), round(lat, 7)], building, [round(start[1], 7), round(start[0], 7)])


def stable(response: dict) -> dict:
    """The response without the values that depend on the machine."""
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in ("elapsed_ms", "latency_ms")}
        return [clean(v) for v in value] if isinstance(value, list) else value

    return clean(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    files = {"rate_card.json": RATE_CARD}
    for name, request in requests().items():
        files[f"{name}.request.json"] = request
        files[f"{name}.response.json"] = stable(run_case(json.loads(json.dumps(request))))
    stale = []
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, document in files.items():
        text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
        path = FOLDER / name
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    extra = {p.name for p in FOLDER.glob("*.json")} - set(files)
    if check and (stale or extra):
        print("Out of date:", ", ".join(sorted([*stale, *extra])))
        return 1
    for name in () if check else extra:
        (FOLDER / name).unlink()
    print(f"{len(files)} example files {'match' if check else 'written'}")
    return 0


DEMO = _pick_demo()

if __name__ == "__main__":
    sys.exit(main())
