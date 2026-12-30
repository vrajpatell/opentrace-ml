"""Ask ``opentrace_ml.fieldkit.run_case`` about the packaged Vadodara map.

The streets, buildings and gates are real open map data. Orders, pins, closures, GPS and
rates are invented here. Answers come only from ``run_case``; this module writes its
requests and arranges its responses into the fields the screens read.
"""

from datetime import datetime, timedelta
from functools import lru_cache

from opentrace_ml import lastmile as lm
from opentrace_ml.fieldkit import load_dataset
from opentrace_ml.fieldkit.service import PROFILES
from opentrace_ml.models import GeoPoint

from .contract import BOUNDS, REAL_MAP, Result, envelope
from .traces import payout_policy, simulated_fixes

# A fixed clock keeps the demo reproducible.
NOW = datetime.fromisoformat("2027-01-15T13:00:00+05:30")
ORIGIN = [73.130247, 22.3130165]
BUILDING = "0596ae04-f4ed-4001-8cc9-35cb8e8c83e0"
CUSTOMER = [73.1392352, 22.3218805]
GATES = {
    "south-gate": ("gate:n11820485091", "South gate", [73.1386575, 22.3211437]),
    "north-gate": ("gate:n11820485092", "North gate", [73.1397645, 22.3221782]),
}
TITLES = {gate_id: title for gate_id, title, _ in GATES.values()}
# Points on public streets, not businesses.
PICKUPS = {
    "auto": ("Gotri Road", [73.13507, 22.31533]),
    "vuda-road": ("Vuda Road", [73.13662, 22.31995]),
    "signet-plaza": ("Signet Plaza Road", [73.14094, 22.32308]),
}
ADDRESSES = {
    "en": "Gotri, Vadodara 390021",
    "hi": "गोत्री, वडोदरा 390021",
    "gu": "ગોત્રી, વડોદરા 390021",
    "conflict": "Osia Mall, Gotri Road, Vadodara 390021",
    "unknown": "Near the big tree",
}
VEHICLES = {"scooter": "scooter", "motorcycle": "motorcycle", "car": "car", "walking": "pedestrian"}
SUITES = {"pins": 200, "gates": 200, "routing": 60}
SITE = {
    "dataset_id": REAL_MAP,
    "bounds": BOUNDS[REAL_MAP],
    "place": "Gotri, Vadodara · Real map, simulated deliveries",
    "badge": "Real map · simulated trips",
    "graph": "Vadodara open map",
    "scenarios": {
        "base": "Standard delivery",
        "wrong_pin": "Pin on a neighbour",
        "conflicting_address": "Conflicting address",
        "gate_closed": "South gate closed",
        "all_gates_closed": "All gates closed",
    },
    "pickups": {
        "auto": "Gotri Road · street point",
        "vuda-road": "Vuda Road · street point",
        "signet-plaza": "Signet Plaza Road · street point",
    },
    "destinations": {
        "auto": "Housing society · best gate",
        "south-gate": "South gate",
        "north-gate": "North gate",
    },
    "scenario_address": {"conflicting_address": "conflict"},
}


def warm():
    data = load_dataset(REAL_MAP)
    for profile in PROFILES.values():
        data.routing.tables(profile)
    return data


@lru_cache(maxsize=1)
def basemap():
    """Streets and outlines drawn under every answer, sent to a browser once."""
    data = warm()
    network, features, seen = data.network, [], set()
    for key, edge in network.edges.items():
        # Both directions share one drawn line. A mode is barred only if both are.
        name = key.rstrip("+-")
        if name in seen:
            continue
        seen.add(name)
        ways = [k for k in (name + "+", name + "-") if k in network.edges]
        rule = network.rules[key]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": lonlat(edge.coordinates)},
                "properties": {
                    "role": "street",
                    "name": rule.name,
                    "kind": rule.road_class,
                    "barred": [
                        mode
                        for mode, vehicle in VEHICLES.items()
                        if all(
                            network.mapped_access(k, PROFILES[vehicle])[0] is lm.Access.PROHIBITED
                            for k in ways
                        )
                    ],
                },
            }
        )
    for building_id in data.buildings.ids:
        ring = data.buildings.get(building_id).ring
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [lonlat([*ring, ring[0]])]},
                "properties": {"role": "building"},
            }
        )
    return {
        "type": "FeatureCollection",
        "features": features,
        "attribution": data.manifest.provenance()["attribution"],
    }


def lonlat(points):
    return [[round(lon, 6), round(lat, 6)] for lat, lon in points]


def closure(gate_id):
    return {
        "target_id": gate_id,
        "is_open": False,
        "observed_at": (NOW - timedelta(minutes=5)).isoformat(),
        "expires_at": (NOW + timedelta(hours=2)).isoformat(),
        "source": "society",
        "reporter_id": "demo-guard",
    }


def title(entrance_id):
    return TITLES.get(entrance_id, "Street side" if entrance_id.startswith("side:") else "Gate")


def with_role(feature, role):
    return {**feature, "properties": {**feature["properties"], "role": role}}


def dashboard(case, run_case):
    def ask(operation, inputs, **options):
        request = {
            "schema_version": "1.0",
            "operation": operation,
            "dataset_id": REAL_MAP,
            "inputs": inputs,
            "options": {"now": NOW.isoformat(), **options},
        }
        answer = Result.model_validate(run_case(request)).model_dump()
        if answer["status"] == "error":
            # Requests are built here, so this is a defect and not the visitor's mistake.
            raise RuntimeError("fieldkit rejected a dashboard request")
        return answer

    if case.dataset_id != REAL_MAP:
        return envelope(
            {},
            {"source": "dashboard"},
            status="unavailable",
            warnings=["This server shows the real map only. Reload the page."],
        )
    if case.operation == "benchmark":
        return benchmark(ask)

    i = case.inputs
    vehicle = VEHICLES[i.mode]
    closures = {
        "gate_closed": [closure(GATES["south-gate"][0])],
        "all_gates_closed": [closure(g[0]) for g in GATES.values()],
    }.get(i.scenario, [])
    pin = i.position or ([73.1398185, 22.3220604] if i.scenario == "wrong_pin" else CUSTOMER)
    written = ADDRESSES.get(i.address_id)
    if i.address_id == "fixture" and i.scenario == "conflicting_address":
        written = ADDRESSES["conflict"]
    place = {"destination_id": BUILDING, **({"address": written} if written else {})}
    pickup_name, pickup_at = PICKUPS[i.pickup]
    chosen = GATES.get(i.destination)
    trip = {
        "origin": {"position": ORIGIN, "accuracy_m": 8.0},
        "pickup": {"position": pickup_at},
        "destination": {"position": chosen[2]} if chosen else place,
        "closures": closures,
    }

    answers = {
        "validate_pin": ask(
            "validate_pin",
            {"pin": {"position": list(pin), "accuracy_m": i.accuracy_m}, **place},
            vehicle=vehicle,
        ),
        "rank_entrances": ask(
            "rank_entrances",
            {"origin": {"position": pickup_at, "accuracy_m": 8.0}, "closures": closures, **place},
            vehicle=vehicle,
        ),
    }
    if chosen and any(c["target_id"] == chosen[0] for c in closures):
        # A bare position would only reach the street outside a gate that is reported shut.
        answers["plan_route"] = envelope(
            {"message": f"{chosen[1]} is reported closed"},
            answers["rank_entrances"]["provenance"],
            status="unavailable",
        )
    else:
        answers["plan_route"] = ask("plan_route", trip, vehicle=vehicle, alternatives=1)
    check, gates, route = (answers[k] for k in ("validate_pin", "rank_entrances", "plan_route"))
    lines = {
        (f["properties"]["role"], f["properties"]["mode"]): f
        for f in route["geojson"]["features"]
        if f["geometry"]["type"] == "LineString"
    }
    plan = plan_view(check, gates, route, pickup_name, chosen)
    data = {
        "mode": i.mode,
        "plan": plan,
        "pin": list(pin),
        "accuracy_m": i.accuracy_m,
        "address": check["data"]["address"],
        "wrong_probability": check["data"]["wrong_probability"],
        "alternatives": [
            {
                "distance_m": leg["distance_m"],
                "geometry": with_role(lines["alternative", "ride"], "alternate"),
            }
            for leg in route["data"].get("alternatives", [])
            if ("alternative", "ride") in lines
        ][:1],
        "blocked": [],
        "trace": None,
    }
    ride = drawn_ride(route)
    if ride and case.operation in ("plan_route", "process_trace", "audit_trip"):
        data["trace"], answers["process_trace"], answers["audit_trip"] = recording(
            ask, i, ride, plan["delivery_path"]["distance_m"], vehicle
        )
    if case.operation == "plan_route":
        data["modes"] = {}
        for mode, other in VEHICLES.items():
            found = (
                route
                if other == vehicle or route["data"].get("message", "").endswith("closed")
                else ask("plan_route", trip, vehicle=other)
            )
            leg = delivery_legs(found)[0]
            data["modes"][mode] = {
                "status": found["status"],
                "distance_m": leg and leg["distance_m"],
            }
    main = answers.get(case.operation, route)
    # A trip that cannot be made stays unavailable on the pages that replay it.
    warnings = list(main["warnings"])
    if route["status"] == "unavailable":
        warnings.insert(0, route["data"]["message"])
    return envelope(
        data,
        {**main["provenance"], "source": "fieldkit.run_case"},
        status=main["status"],
        features=drawing(pin, i.accuracy_m, check, gates, route),
        warnings=warnings,
        metrics={"delivery_m": plan["delivery_path"] and plan["delivery_path"]["distance_m"]},
    )


def delivery_legs(route):
    """The ride from the pickup and the walk after it. A pedestrian walks both."""
    legs = [leg for leg in route["data"].get("legs", []) if leg["role"] == "to_destination"]
    return (*legs, None, None)[:2]


def drawn_ride(route):
    """The line of the first delivery leg, as latitude and longitude."""
    for f in route["geojson"]["features"]:
        if f["properties"].get("role") == "to_destination":
            return [(lat, lon) for lon, lat in f["geometry"]["coordinates"]]
    return None


def path_view(leg):
    return leg and {
        "distance_m": leg["distance_m"],
        "streets": list(dict.fromkeys(leg["streets"])),
        "portions": [],
        "permission_basis_m": leg["permission_basis_m"],
        "stop_concerns": leg.get("stop_concerns", []),
        "unconfirmed": len(leg["unconfirmed_edge_ids"]),
    }


def plan_view(check, gates, route, pickup_name, chosen):
    rows = [
        {**row, "title": title(row["entrance_id"])} for row in gates["data"].get("entrances", [])
    ]
    gate_id = chosen[0] if chosen and delivery_legs(route)[0] else None
    for f in route["geojson"]["features"]:
        if f["properties"]["role"] == "destination_entrance":
            gate_id = f["properties"]["entrance_id"]
    ride, walk = delivery_legs(route)
    to_pickup = next((x for x in route["data"].get("legs", []) if x["role"] == "to_pickup"), None)
    pin = check["data"]
    questions = route["data"].get("questions", [])
    return {
        "status": gates["data"]["decision"],
        "pickup": {
            "status": "example_street_point",
            "selected": {"entrance_id": "pickup", "title": pickup_name},
            "ranked": [],
            "unconfirmed": [],
            "eliminated": [],
            "reasons": [],
        },
        "dropoff": {
            "status": "gate_you_chose" if chosen and gate_id else gates["data"]["decision"],
            "selected": gate_id and {"entrance_id": gate_id, "title": title(gate_id)},
            "ranked": [r for r in rows if r["state"] not in ("unconfirmed", "eliminated")],
            "unconfirmed": [r for r in rows if r["state"] == "unconfirmed"],
            "eliminated": [r for r in rows if r["state"] == "eliminated"],
            "reasons": gates["data"]["reasons"],
        },
        "pickup_path": path_view(to_pickup),
        "delivery_path": path_view(ride),
        "walking_path": path_view(walk),
        "final_stop": {"complete": walk is not None, "building_id": BUILDING},
        "questions": questions,
        "pin_check": {
            "status": pin["verdict"],
            "distance_m": pin["gap_m"],
            "reasons": pin["findings"],
            "requires_confirmation": check["status"] != "ok",
        },
    }


def drawing(pin, accuracy_m, check, gates, route):
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(pin)},
            "properties": {"role": "customer_pin", "accuracy_m": accuracy_m},
        }
    ]
    for f in check["geojson"]["features"]:
        role = {"destination": "footprint", "alternative_pin": "pin_offer"}.get(
            f["properties"]["role"]
        )
        if role:
            features.append(with_role(f, role))
    for f in gates["geojson"]["features"]:
        if f["properties"]["role"] == "entrance":
            entrance_id = f["properties"]["entrance_id"]
            features.append(
                {
                    **f,
                    "properties": {
                        "role": "entrance",
                        "id": entrance_id,
                        "title": title(entrance_id),
                    },
                }
            )
    first = True
    for f in route["geojson"]["features"]:
        role = f["properties"]["role"]
        if role == "to_pickup":
            features.append(with_role(f, "to_pickup"))
        elif role == "to_destination":
            features.append(with_role(f, "delivery" if first else "walking"))
            first = False
    return features


def recording(ask, inputs, ride, planned_m, vehicle):
    """Invented GPS along the ride, cleaned, matched and audited by ``run_case``."""
    start = NOW - timedelta(minutes=30)
    fixes = simulated_fixes(ride, start, PROFILES[vehicle].assumed_speed_m_s, inputs.signal)
    sent = [
        {
            "position": [f.longitude, f.latitude],
            "accuracy_m": f.accuracy_m,
            "observed_at": f.observed_at.isoformat(),
        }
        for f in fixes
    ]

    # These fixes were generated above. No rider exists whose consent would be needed.
    def consent(purpose):
        return {"granted": True, "purposes": [purpose]}

    trace = ask(
        "process_trace",
        {"fixes": sent, "consent": consent("trace_processing")},
        vehicle=vehicle,
    )
    first, last = fixes[0].observed_at, fixes[-1].observed_at
    card = inputs.card
    audit = ask(
        "audit_trip",
        {
            "fixes": sent,
            "trip_start": first.isoformat(),
            "trip_end": last.isoformat(),
            "legs": [{"kind": "delivery", "start": first.isoformat(), "end": last.isoformat()}],
            "planned_m": planned_m,
            "payout_policy": payout_policy(card, first.date()).to_dict(),
            "reported_paise": card.reported,
            "waiting_s": card.wait_s,
            "consent": consent("distance_audit"),
        },
        vehicle=vehicle,
    )
    frames = []
    for f in fixes:
        t = (f.observed_at - first).total_seconds()
        frames.append(
            {
                "t": round(t, 3),
                "at": f.observed_at.isoformat(),
                "raw": [f.longitude, f.latitude],
                "accuracy": f.accuracy_m,
                "clean": None,
                "kalman": None,
                "uncertainty": None,
                "matched": None,
                "offline": inputs.signal == "outage" and 30 <= t < 70,
            }
        )
    for f in trace["geojson"]["features"]:
        properties, places = f["properties"], f["geometry"]["coordinates"]
        if properties["role"] == "matched_point":
            frames[properties["fix"]]["matched"] = places
        elif properties["role"] == "smoothed_trace":
            for fix, place, radius in zip(
                properties["fixes"], places, properties["uncertainty_m"], strict=True
            ):
                frames[fix].update(kalman=place, uncertainty=radius)
    observed = lm.measure_observed_distance(
        [GeoPoint(f.latitude, f.longitude, x["t"]) for f, x in zip(fixes, frames, strict=True)],
        duration_s=frames[-1]["t"],
        max_gap_s=20,
    )
    view = {
        "frames": frames,
        "coverage": audit["data"]["audit"]["coverage"],
        "observed_m": observed.observed_m,
        "audit": audit["data"]["audit"],
        "payout": audit["data"]["payout"],
        "basis": card.basis,
    }
    return view, trace, audit


def benchmark(ask):
    suites, warnings, source = {}, [], {}
    for suite, cases in SUITES.items():
        answer = ask("benchmark", {"suite": suite, "cases": cases, "seed": 2026})
        suites[suite] = answer["metrics"]
        warnings += [w for w in answer["warnings"] if w not in warnings]
        source = answer["provenance"]
    return envelope(
        {"suites": suites},
        {**source, "source": "fieldkit.run_case"},
        warnings=warnings,
    )
