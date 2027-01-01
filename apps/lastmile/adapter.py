"""Translate approved synthetic inputs to existing offline library calls."""

import json
import os
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from opentrace_ml import lastmile as lm
from opentrace_ml.lastmile import synthetic as s
from opentrace_ml.lastmile.contracts import jsonable
from opentrace_ml.lastmile.entrances import assess_by_road

from .contract import REAL_MAP, Case, envelope
from .traces import analyze, simulated_fixes

REPORT = Path(__file__).resolve().parents[2] / "benchmarks/last_mile_synthetic.json"
ADDRESSES = {
    "en": s.ADDRESS,
    "hi": "नीलकमल रेजीडेंसी, काइट नगर, Vadodara 390099",
    "gu": "નીલકમલ રેસિડેન્સી, કાઇટ નગર, Vadodara 390099",
    "conflict": s.CONFLICTING_ADDRESS,
    "unknown": "Unknown society",
    "c": s.ADDRESS.replace("B-402, Tower B", "C-101, Tower C"),
    "a": "Tower A, Neelkamal Residency, Kite Nagar, Vadodara 390099",
}
MODES = {"scooter": lm.SCOOTER, "motorcycle": lm.SCOOTER, "car": lm.CAR, "walking": lm.PEDESTRIAN}


def feature(geometry_kind, coords, **props):
    return {
        "type": "Feature",
        "geometry": {"type": geometry_kind, "coordinates": coords},
        "properties": props,
    }


def line(points, **props):
    return feature("LineString", [[lon, lat] for lat, lon in points], **props)


def selected(stop, key):
    if key == "auto":
        return stop
    return replace(stop, entrances=tuple(e for e in stop.entrances if e.entrance_id == key))


def alternatives(plan, args, profile):
    """Unrestricted graph lengths are comparisons only, never navigation."""
    net = args["network"]
    result = {"alternatives": [], "blocked": []}
    if not plan.pickup_path or not plan.pickup_path.portions:
        return result
    router = lm.LastMileRouter(net, now=s.DEMO_NOW, reports=args["reports"])
    last = plan.pickup_path.portions[-1]
    start = lm.EdgePoint(last.edge_id, last.end_m, plan.pickup_path.edge_ids[:-1])
    edge = net.edges[last.edge_id]
    distances = net.road_network.node_distances(edge.end_node, 5000)
    depart = s.DEMO_NOW + timedelta(seconds=300 + plan.pickup_path.assumed_duration_s)
    gate = plan.dropoff.selected if plan.dropoff else None
    for door in args["dropoff"].entrances:
        if gate and gate.entrance_id != door.entrance_id:
            continue
        search = router.route([start], door.approaches, profile, depart_at=depart)
        result["blocked"].extend(jsonable(search.blocked))
        if not gate or not plan.delivery_path:
            continue
        if door.walk_node in distances:
            result["unrestricted_m"] = edge.length_m - last.end_m + distances[door.walk_node]
        result["gate_check_at"] = (
            depart + timedelta(seconds=plan.delivery_path.assumed_duration_s)
        ).isoformat()
        for path in router.alternatives([start], door.approaches, profile, depart_at=depart):
            if path.edge_ids == plan.delivery_path.edge_ids:
                continue
            if assess_by_road(
                router,
                door,
                gate,
                path,
                walk_targets=plan.final_stop.target_nodes,
                profile=profile,
                depart_at=depart,
            ):
                result["alternatives"].append(
                    {
                        "distance_m": path.distance_m,
                        "edges": path.edge_ids,
                        "geometry": line(router.geometry(path), role="alternate"),
                    }
                )
    return result


def recording(plan, inputs, network, profile):
    fixes = simulated_fixes(
        plan.geometry["delivery"],
        s.DEMO_NOW + timedelta(seconds=300 + plan.pickup_path.assumed_duration_s),
        profile.assumed_speed_m_s,
        inputs.signal,
    )
    return analyze(
        fixes,
        inputs.card,
        network=network,
        profile=profile,
        planned=plan.delivery_path.distance_m,
        offline=inputs.signal == "outage",
    )


def fieldkit_enabled():
    return os.getenv("LASTMILE_BACKEND") == "fieldkit"


def missing_backend():
    return envelope(
        {}, {"source": "fieldkit"}, status="unavailable", warnings=["Fieldkit is not installed."]
    )


def dashboard(case: Case):
    if fieldkit_enabled():
        try:
            from opentrace_ml.fieldkit import run_case
        except ImportError:
            return missing_backend()
        from . import real_map

        return real_map.dashboard(case, run_case)
    if case.dataset_id == REAL_MAP:
        return envelope(
            {},
            {"source": "dashboard"},
            status="unavailable",
            warnings=["The real map needs the fieldkit backend."],
        )
    source = {
        "dataset": case.dataset_id,
        "synthetic": True,
        "source": s.PROVENANCE,
        "engine": "opentrace_ml.lastmile",
    }
    if case.operation == "benchmark":
        if not REPORT.exists():
            return envelope({}, source, status="unavailable", warnings=["Benchmark file missing."])
        return envelope(json.loads(REPORT.read_text()), source)
    i = case.inputs
    args = s.build_scenario(i.scenario).arguments
    net = args["network"]
    profile = MODES[i.mode]
    drop = args["dropoff"]
    pin = replace(drop.pin, accuracy_m=i.accuracy_m)
    if i.position:
        pin = replace(pin, longitude=i.position[0], latitude=i.position[1])
    address = (
        drop.address
        if i.address_id == "fixture"
        else lm.parse_address(
            ADDRESSES[i.address_id], country="IN", localities=args["geocoder"].localities
        )
    )
    args["dropoff"] = selected(replace(drop, address=address, pin=pin), i.destination)
    args["pickup"] = selected(args["pickup"], i.pickup)
    plan = lm.plan_last_mile(**args, profile=profile)
    data = {
        "plan": plan.as_dict(),
        "pin": [pin.longitude, pin.latitude],
        "accuracy_m": pin.accuracy_m,
        "trace": None,
        **alternatives(plan, args, profile),
    }
    features = []
    for key, e in net.edges.items():
        if key.endswith("-rev"):
            continue
        rule = net.rules[key]
        access, reason = net.mapped_access(key, profile)
        features.append(
            line(
                e.coordinates,
                role="street",
                id=key,
                name=rule.name,
                kind=rule.road_class,
                access=access.value,
                reason=reason.value,
                level=rule.level,
            )
        )
    for name, coords in plan.geometry.items():
        if len(coords) > 1:
            features.append(line(coords, role=name))
    for e in (*s.build_pickup_entrances(), *s.build_gates()):
        features.append(
            feature("Point", [e.longitude, e.latitude], role="entrance", id=e.entrance_id)
        )
    features.append(feature("Point", data["pin"], role="customer_pin", accuracy_m=pin.accuracy_m))
    candidates = args["geocoder"].geocode(lm.GeocodeQuery.from_address(address))
    for c in candidates:
        if c.footprint and c.place_id == "neelkamal-east":
            features.append(
                feature(
                    "Polygon",
                    [[[lon, lat] for lat, lon in [*c.footprint, c.footprint[0]]]],
                    role="footprint",
                )
            )
    warnings = []
    status = {"confirmed": "ok", "no_permitted_option": "unavailable"}.get(
        plan.status.value, "needs_confirmation"
    )
    if plan.questions and status == "ok":
        status = "needs_confirmation"
    if i.mode == "motorcycle":
        warnings.append("Motorcycle uses the scooter profile. No separate vehicle calibration.")
    if (
        plan.delivery_path
        and plan.status.value == "confirmed"
        and case.operation in ("process_trace", "audit_trip", "plan_route")
    ):
        data["trace"] = recording(plan, i, net, profile)
    if case.operation == "validate_pin":
        status = (
            "ok"
            if plan.pin_check and not plan.pin_check.requires_confirmation
            else "needs_confirmation"
        )
    if case.operation == "plan_route":
        data["modes"] = {}
        for mode, p in MODES.items():
            other = plan if profile == p else lm.plan_last_mile(**args, profile=p)
            data["modes"][mode] = {
                "status": other.status.value,
                "distance_m": other.delivery_path.distance_m if other.delivery_path else None,
            }
    return envelope(
        data,
        source,
        status=status,
        features=features,
        warnings=warnings,
        metrics={"delivery_m": plan.delivery_path.distance_m if plan.delivery_path else None},
    )


if fieldkit_enabled():
    # The server preloads this module, so request workers start with the map in memory.
    with suppress(ImportError):
        from . import real_map

        real_map.warm()
