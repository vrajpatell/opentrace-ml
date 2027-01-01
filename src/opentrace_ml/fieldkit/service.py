"""One JSON entry point for applications: :func:`run_case`.

Requests and responses are plain dictionaries described by ``spec/fieldkit/v1``.
Positions are ``[longitude, latitude]`` in WGS84, distances metres, durations seconds,
times ISO 8601 with an offset, and money whole minor units of the rate card's currency.
``null`` means *not known*.

The function never uses the network, never stores a request, and logs only the
operation, dataset, status and duration.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise

from ..lastmile._geometry import LatLon, distance_m
from ..lastmile.access import AccessReport, ReportSource
from ..lastmile.contracts import (
    CAR,
    PEDESTRIAN,
    SCOOTER,
    DecisionStatus,
    LocationObservation,
    ObservationSource,
    ProcessingConsent,
    Purpose,
    ReasonCode,
    VehicleClass,
    VehicleProfile,
    coordinate,
    finite,
    identifier,
    jsonable,
    non_negative,
    positive,
    timestamp,
)
from ..lastmile.distance import LegKind, TripLeg, audit_distance
from ..lastmile.entrances import ArrivalObservation, Entrance, EntranceAssessment, rank_entrances
from ..lastmile.payout import PayoutPolicy, reconcile_payout
from ..lastmile.pins import PinStatus
from ..lastmile.router import EdgePoint, Endpoint, RoutePath
from .addresses import AddressBook, AddressMatch
from .arrivals import DoorEstimate, estimate_door, trip_positions
from .dataset import Dataset, load_dataset
from .doors import (
    Destination,
    DestinationLevel,
    destination_entrances,
    find_destination,
    serving_points,
    walk_targets,
)
from .manifest import DatasetError
from .pins import check_pin
from .routing import (
    ALGORITHMS,
    FastRouter,
    both_directions,
    ride_and_walk,
    rule_basis,
    snap,
    stop_concerns,
)
from .traces import METHODS, box_around, match_to_roads, neighbourhood, path_length, smooth

SCHEMA_VERSION = "1.0"
OPERATIONS = (
    "validate_pin", "rank_entrances", "plan_route", "process_trace", "audit_trip", "benchmark",
)
OK, CONFIRM, UNAVAILABLE, ERROR = "ok", "needs_confirmation", "unavailable", "error"
MOTORCYCLE = VehicleProfile(
    "motorcycle", VehicleClass.MOTORCYCLE, 0.85, 6.0, blocked_surfaces=frozenset({"steps", "sand"})
)
PROFILES = {"scooter": SCOOTER, "motorcycle": MOTORCYCLE, "car": CAR, "pedestrian": PEDESTRIAN}
MAX_FIXES, MAX_ARRIVALS, MAX_REPORTS = 20_000, 1_000, 200
_LOG = logging.getLogger("opentrace_ml.fieldkit")


class RequestError(ValueError):
    """The request does not follow the contract. Messages never repeat its values."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Unavailable(LookupError):
    """The request is valid but the dataset cannot answer it."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _Answer:
    status: str
    data: dict[str, object]
    features: list[dict[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, object] = field(default_factory=dict)
    notes: dict[str, object] = field(default_factory=dict)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


@dataclass(frozen=True)
class _Call:
    """A validated envelope."""

    dataset: Dataset
    inputs: Mapping[str, object]
    options: Mapping[str, object]
    now: datetime

    @property
    def profile(self) -> VehicleProfile:
        return PROFILES[_choice(self.options, "vehicle", tuple(PROFILES), "scooter")]


# --- Reading requests -----------------------------------------------------------------


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise RequestError("invalid_request", f"{name} must be an object")
    return value


def _only(value: Mapping[str, object], allowed: Iterable[str], name: str) -> None:
    """Reject unknown fields, so a misspelt one is not silently ignored."""
    unknown = set(value) - set(allowed)
    if unknown:
        raise RequestError(
            "unknown_field", f"{name} accepts only: {', '.join(sorted(allowed))}"
        )


def _items(value: object, name: str, limit: int) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise RequestError("invalid_request", f"{name} must be a list")
    if len(value) > limit:
        raise RequestError("too_large", f"{name} may hold at most {limit} items")
    return value


def _choice(source: Mapping[str, object], name: str, allowed: Sequence[str], default: str) -> str:
    value = source.get(name, default)
    if value not in allowed:
        raise RequestError("invalid_option", f"{name} must be one of: {', '.join(allowed)}")
    return str(value)


def _flag(source: Mapping[str, object], name: str, default: bool) -> bool:
    value = source.get(name, default)
    if not isinstance(value, bool):
        raise RequestError("invalid_option", f"{name} must be true or false")
    return value


def _whole(source: Mapping[str, object], name: str, default: int, low: int, high: int) -> int:
    value = source.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise RequestError("invalid_option", f"{name} must be a whole number from {low} to {high}")
    return value


def _position(value: object, name: str) -> LatLon:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise RequestError("invalid_position", f"{name} must be [longitude, latitude]")
    return coordinate(value[1], value[0])


def _text(value: object, name: str) -> str | None:
    return None if value is None else identifier(value, name)


def _observation(
    value: object, name: str, now: datetime, source: ObservationSource
) -> tuple[LocationObservation, bool]:
    """A position with its accuracy, and whether the client stated that accuracy."""
    item = _mapping(value, name)
    _only(item, ("position", "accuracy_m", "observed_at", "heading_deg", "speed_m_s"), name)
    lat, lon = _position(item.get("position"), f"{name}.position")
    accuracy, observed = item.get("accuracy_m"), item.get("observed_at")
    heading, speed = item.get("heading_deg"), item.get("speed_m_s")
    return (
        LocationObservation(
            lat, lon, 25.0 if accuracy is None else positive(accuracy, f"{name}.accuracy_m"),
            now if observed is None else timestamp(observed, f"{name}.observed_at"), source,
            None if heading is None else finite(heading, f"{name}.heading_deg"),
            None if speed is None else non_negative(speed, f"{name}.speed_m_s"),
        ),
        accuracy is not None,
    )


def _consent(inputs: Mapping[str, object], purpose: str) -> ProcessingConsent:
    """Consent stated in the request; without it, personal history is not read."""
    value = inputs.get("consent")
    if value is None:
        raise RequestError("consent_required", f"consent for '{purpose}' is required")
    item = _mapping(value, "consent")
    _only(item, ("granted", "purposes"), "consent")
    purposes = _items(item.get("purposes"), "consent.purposes", 20)
    if item.get("granted") is not True or purpose not in purposes:
        raise RequestError("consent_required", f"consent for '{purpose}' is required")
    return ProcessingConsent(frozenset(map(str, purposes)), True)


def _fixes(call: _Call) -> list[LocationObservation]:
    items = _items(call.inputs.get("fixes"), "fixes", MAX_FIXES)
    found = []
    for i, item in enumerate(items):
        entry = _mapping(item, f"fixes[{i}]")
        if entry.get("accuracy_m") is None or entry.get("observed_at") is None:
            raise RequestError("invalid_fix", "Every fix needs accuracy_m and observed_at")
        found.append(
            _observation(entry, f"fixes[{i}]", call.now, ObservationSource.DEVICE_GPS)[0]
        )
    return found


def _reports(call: _Call) -> list[AccessReport]:
    """Gate and road closures known now. Targets are gate, barrier or edge IDs."""
    network, found = call.dataset.network, []
    for i, item in enumerate(_items(call.inputs.get("closures", ()), "closures", MAX_REPORTS)):
        entry = _mapping(item, f"closures[{i}]")
        names = ("target_id", "is_open", "observed_at", "expires_at", "source", "reporter_id")
        _only(entry, names, f"closures[{i}]")
        target = identifier(entry.get("target_id"), "target_id")
        if not isinstance(entry.get("is_open"), bool):
            raise RequestError("invalid_request", "is_open must be true or false")
        targets = (
            [target] if target in network.edges or target in network.barriers
            else [b for v in VehicleClass if (b := f"{target}:{v.value}") in network.barriers]
        )
        if not targets:
            raise RequestError("unknown_target", f"closures[{i}] names no known gate or road")
        found += [
            AccessReport(
                f"request-{i}-{n}", name, entry["is_open"],  # type: ignore[arg-type]
                timestamp(entry.get("observed_at"), "observed_at"),
                timestamp(entry.get("expires_at"), "expires_at"),
                ReportSource(entry.get("source")),
                identifier(entry.get("reporter_id"), "reporter_id"),
            )
            for n, name in enumerate(targets)
        ]
    return found


def _inside(call: _Call, point: LatLon, name: str) -> None:
    if not call.dataset.box.contains(*point):
        raise Unavailable("outside_dataset", f"{name} lies outside this dataset")


def _address_book(dataset: Dataset) -> AddressBook:
    book = getattr(dataset, "_address_book", None)
    if book is None:
        book = AddressBook(dataset)
        object.__setattr__(dataset, "_address_book", book)
    return book


def _destination(call: _Call, source: Mapping[str, object]) -> tuple[
    Destination, AddressMatch | None, bool
]:
    """The destination by ID or address, plus whether the two disagree."""
    destination_id = _text(source.get("destination_id"), "destination_id")
    address = source.get("address")
    match = None
    if address is not None:
        if not isinstance(address, str) or not address.strip():
            raise RequestError("invalid_address", "address must be text")
        match = _address_book(call.dataset).match(address)
    if destination_id is None:
        if match is None:
            raise RequestError("destination_required", "Give a destination_id or an address")
        if match.destination_id is None:
            raise Unavailable("address_not_resolved", "The address matches no single known place")
        destination_id = match.destination_id
    destination = find_destination(call.dataset, destination_id)
    if destination is None:
        raise Unavailable("unknown_destination", "destination_id is not in this dataset")
    conflict = False
    if match is not None and match.destination_id not in (None, destination_id):
        other = find_destination(call.dataset, match.destination_id)
        # A tower inside the named society is the same place, not a contradiction.
        conflict = other is not None and not (
            other.compound_id is not None and other.compound_id == destination.compound_id
        ) and distance_m(other.centre, destination.centre) > 150
    return destination, match, conflict


def _door(call: _Call, destination: Destination) -> DoorEstimate | None:
    """A door learned from past arrivals, if the request carries any."""
    raw = call.inputs.get("arrivals")
    if raw is None:
        return None
    consent = _consent(call.inputs, "entrance_inference")
    arrivals = []
    for i, item in enumerate(_items(raw, "arrivals", MAX_ARRIVALS)):
        entry = _mapping(item, f"arrivals[{i}]")
        _only(entry, ("trip_id", "position", "accuracy_m", "observed_at", "dwell_s",
                      "handover_confirmed"), f"arrivals[{i}]")
        lat, lon = _position(entry.get("position"), f"arrivals[{i}].position")
        arrivals.append(
            ArrivalObservation(
                identifier(entry.get("trip_id"), "trip_id"), destination.destination_id,
                Purpose.DELIVERY, lat, lon, positive(entry.get("accuracy_m"), "accuracy_m"),
                timestamp(entry.get("observed_at"), "observed_at"),
                non_negative(entry.get("dwell_s"), "dwell_s"),
                entry.get("handover_confirmed") is True,
            )
        )
    positions = trip_positions(arrivals, consent=consent, now=call.now)
    return estimate_door(positions.get(destination.destination_id, []))


# --- Writing responses ----------------------------------------------------------------


def _lonlat(point: LatLon) -> list[float]:
    return [round(point[1], 7), round(point[0], 7)]


def _point(position: LatLon, **properties: object) -> dict[str, object]:
    return {
        "type": "Feature", "geometry": {"type": "Point", "coordinates": _lonlat(position)},
        "properties": properties,
    }


def _line(points: Sequence[LatLon], **properties: object) -> dict[str, object] | None:
    if len(points) < 2:
        return None
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [_lonlat(p) for p in points]},
        "properties": properties,
    }


def _outline(destination: Destination) -> list[dict[str, object]]:
    """The destination's buildings, closed as GeoJSON requires."""
    return [
        {
            "type": "Feature",
            "geometry": {
                "type": "Polygon", "coordinates": [[_lonlat(p) for p in (*ring, ring[0])]],
            },
            "properties": {"role": "destination", "destination_id": destination.destination_id},
        }
        for ring in destination.rings[:200]
    ]


def _place(destination: Destination) -> dict[str, object]:
    return {
        "destination_id": destination.destination_id, "level": destination.level.value,
        "name": destination.name, "compound_id": destination.compound_id,
    }


def _address(match: AddressMatch | None) -> dict[str, object] | None:
    """What was understood of an address, without repeating flat or house numbers."""
    if match is None:
        return None
    return {
        "resolved_id": match.destination_id, "locality": match.locality,
        "landmark_id": match.landmark_id, "postal_code": match.parts.postal_code,
        "postal_code_invalid": match.parts.invalid_postal_code,
        "conflicts": list(match.parts.conflicts),
        "candidates": [{"id": c.item_id, "score": c.score} for c in match.candidates],
    }


def _basis(call: _Call, path: RoutePath) -> dict[str, float]:
    return {k: round(v, 1) for k, v in sorted(rule_basis(call.dataset.network, path).items())}


def _leg(
    call: _Call, router: FastRouter, path: RoutePath, mode: str, role: str, depart_at: datetime
) -> dict:
    """A leg without its line, which is in ``geojson``."""
    network = call.dataset.network
    names = [network.rules[e].name for e in path.edge_ids]
    streets = [n for i, n in enumerate(names) if n and (i == 0 or n != names[i - 1])]
    violations = router.check_path(
        path.portions, PEDESTRIAN if mode == "walk" else call.profile, depart_at=depart_at,
        allow_unknown=True,
    )
    if violations:
        raise RuntimeError("A computed route failed its own rule check")
    return {
        "role": role, "mode": mode, "distance_m": round(path.distance_m, 1),
        "assumed_duration_s": round(path.assumed_duration_s, 1), "streets": streets[:60],
        "unconfirmed_edge_ids": list(path.unknown_edge_ids),
        "permission_basis_m": _basis(call, path),
    }


# --- Operations -----------------------------------------------------------------------


def _validate_pin(call: _Call) -> _Answer:
    _only(call.inputs, ("pin", "destination_id", "address", "arrivals", "consent"), "inputs")
    pin, stated = _observation(
        call.inputs.get("pin"), "pin", call.now, ObservationSource.CUSTOMER_PIN
    )
    here = (pin.latitude, pin.longitude)
    _inside(call, here, "pin")
    destination, match, conflict = _destination(call, call.inputs)
    door = _door(call, destination)
    landmark = None
    if match is not None and match.landmark_id is not None:
        found = find_destination(call.dataset, match.landmark_id)
        landmark = None if found is None else found.centre
    report = check_pin(
        call.dataset, pin, destination, accuracy_stated=stated, door=door, landmark=landmark,
        address_conflict=conflict, profile=call.profile,
        positions_disagree=match is not None and match.positions_disagree,
    )
    status = {
        PinStatus.CONSISTENT: OK, PinStatus.LIKELY_MISMATCH: CONFIRM, PinStatus.AMBIGUOUS: CONFIRM,
        PinStatus.INSUFFICIENT_EVIDENCE: CONFIRM,
    }[report.status]
    answer = _Answer(status, {
        "verdict": report.status.value,
        "wrong_probability": (
            None if report.wrong_probability is None else round(report.wrong_probability, 4)
        ),
        "gap_m": None if report.gap_m is None else round(report.gap_m, 1),
        "findings": [f.value for f in report.findings],
        "original_pin": {
            "position": _lonlat(here), "accuracy_m": pin.accuracy_m if stated else None,
        },
        "destination": _place(destination),
        "address": _address(match),
        "nearest_entrance_id": report.nearest_entrance_id,
        "accessible_entrance_id": report.accessible_entrance_id,
        "learned_door": None if door is None else {
            "position": _lonlat((door.latitude, door.longitude)),
            "uncertainty_m": round(door.uncertainty_m, 1), "trips": door.trips,
        },
        "alternatives": [
            {
                "position": _lonlat((a.latitude, a.longitude)), "source": a.source,
                "entrance_id": a.entrance_id,
                "uncertainty_m": None if a.uncertainty_m is None else round(a.uncertainty_m, 1),
            }
            for a in report.alternatives
        ],
    })
    answer.features = [
        _point(here, role="original_pin", accuracy_m=pin.accuracy_m if stated else None),
        *_outline(destination),
        *(
            _point((a.latitude, a.longitude), role="alternative_pin", source=a.source)
            for a in report.alternatives
        ),
    ]
    if not stated:
        answer.warn("The pin has no accuracy, so several were assumed")
    if destination.level is DestinationLevel.PLACE:
        answer.warn("The position of this place comes from business listings, not from a survey")
    answer.warn("The probability is tuned on simulated pins in Vadodara, India, not on field data")
    return answer


def _origins(call: _Call, name: str = "origin") -> tuple[LocationObservation, list[Endpoint]]:
    origin, _ = _observation(
        call.inputs.get(name), name, call.now, ObservationSource.DEVICE_GPS
    )
    here = (origin.latitude, origin.longitude)
    _inside(call, here, name)
    points = snap(
        call.dataset.routing, *here, call.profile, radius_m=max(60.0, origin.accuracy_m),
        heading_deg=origin.heading_deg,
    )
    if not points:
        raise Unavailable("no_road_nearby", f"No usable road is mapped near {name}")
    return origin, list(points)


def _candidates(
    call: _Call, destination: Destination, door: DoorEstimate | None = None
) -> list[Entrance]:
    """Entrances, dated no later than the decision they are used for."""
    return [
        replace(e, observed_at=min(e.observed_at, call.now))
        for e in destination_entrances(call.dataset, destination, call.profile, door=door)
    ]


def _entrance_row(entrance: Entrance, item: EntranceAssessment, rank: int | None) -> dict:
    ride, walk = item.vehicle_path, item.walk_path
    return {
        "entrance_id": entrance.entrance_id, "name": entrance.name,
        "source": entrance.source.value, "state": item.state.value, "rank": rank,
        "position": _lonlat((entrance.latitude, entrance.longitude)),
        "reasons": [r.value for r in item.reasons],
        "score": None if item.score is None else round(item.score, 4),
        "probability": None if item.probability is None else round(item.probability, 4),
        "ride_m": None if ride is None else round(ride.distance_m, 1),
        "walk_m": None if walk is None else round(walk.distance_m, 1),
    }


def _rank(
    call: _Call, router: FastRouter, origins: Sequence[Endpoint], destination: Destination,
    pin: LocationObservation | None, match: AddressMatch | None, door: DoorEstimate | None,
    depart_at: datetime,
):
    entrances = _candidates(call, destination, door)
    if not entrances:
        raise Unavailable("no_entrance_known", "No entrance or usable street is mapped there")
    decision = rank_entrances(
        router, entrances, destination_id=destination.destination_id, purpose=Purpose.DELIVERY,
        origins=origins, depart_at=depart_at, profile=call.profile, pin=pin,
        address=None if match is None else match.parts,
        walk_targets=walk_targets(call.dataset, destination),
    )
    return {e.entrance_id: e for e in entrances}, decision


def _rank_entrances(call: _Call) -> _Answer:
    _only(
        call.inputs,
        ("origin", "destination_id", "address", "pin", "arrivals", "closures", "consent"),
        "inputs",
    )
    _, origins = _origins(call)
    destination, match, conflict = _destination(call, call.inputs)
    pin = None
    if call.inputs.get("pin") is not None:
        pin, _ = _observation(
            call.inputs["pin"], "pin", call.now, ObservationSource.CUSTOMER_PIN
        )
    router = FastRouter(
        call.dataset.network, now=call.now, reports=_reports(call), index=call.dataset.routing
    )
    by_id, decision = _rank(
        call, router, origins, destination, pin, match, _door(call, destination), call.now
    )
    ordered = [*decision.ranked, *decision.unconfirmed]
    rows = [_entrance_row(by_id[a.entrance_id], a, i) for i, a in enumerate(ordered, 1)]
    rows += [_entrance_row(by_id[a.entrance_id], a, None) for a in decision.eliminated]
    status = {
        DecisionStatus.CONFIRMED: OK, DecisionStatus.NEEDS_CONFIRMATION: CONFIRM,
        DecisionStatus.INSUFFICIENT_EVIDENCE: CONFIRM,
        DecisionStatus.NO_PERMITTED_OPTION: UNAVAILABLE,
    }[decision.status]
    if conflict and status == OK:
        status = CONFIRM
    answer = _Answer(status, {
        "decision": decision.status.value,
        "selected_id": None if decision.selected is None else decision.selected.entrance_id,
        "suggested_id": ordered[0].entrance_id if ordered else None,
        "reasons": [r.value for r in decision.reasons],
        "ranker": decision.ranker,
        "destination": _place(destination),
        "address": _address(match),
        "entrances": rows,
    })
    answer.features = _outline(destination) + [
        _point((e.latitude, e.longitude), role="entrance", entrance_id=e.entrance_id)
        for e in by_id.values()
    ]
    if conflict:
        answer.warn("The address and destination_id disagree")
    if any(k.startswith("side:") for k in by_id):
        answer.warn("No gate or door is mapped; street sides are guesses")
    return answer


@dataclass
class _Plan:
    legs: list[dict]
    lines: list[dict[str, object]]
    questions: list[str]
    paths: list[RoutePath]
    ends: list[LatLon]


def _reach(
    call: _Call, router: FastRouter, origins: Sequence[Endpoint], target: Mapping[str, object],
    role: str, plan: _Plan, depart_at: datetime,
) -> list[Endpoint]:
    """Append the legs that lead to one stop; return where the rider then stands."""
    _only(target, ("destination_id", "address", "position"), role)
    network, routing, profile = call.dataset.network, call.dataset.routing, call.profile
    ride: RoutePath | None = None
    walk: RoutePath | None = None
    if target.get("position") is not None:
        here = _position(target["position"], f"{role}.position")
        _inside(call, here, role)
        stops = [
            p for p in serving_points(call.dataset, here, profile, radius_m=30.0)
        ]
        for unknown in (False, True):
            ride = router.route(
                origins, stops, profile, depart_at=depart_at, allow_unknown=unknown
            ).path
            if ride is None and profile.vehicle_class is not VehicleClass.PEDESTRIAN:
                doors = snap(routing, *here, PEDESTRIAN, allow_unknown=unknown)
                both = ride_and_walk(
                    router, origins, doors, profile, depart_at=depart_at, allow_unknown=unknown
                ) if doors else None
                if both is not None:
                    ride, walk = both.ride, both.walk
            if ride is not None:
                break
        end = here
    else:
        destination, match, conflict = _destination(call, target)
        by_id, decision = _rank(call, router, origins, destination, None, match, None, depart_at)
        options = [*decision.ranked, *decision.unconfirmed]
        if options:
            chosen = options[0]
            ride, walk = chosen.vehicle_path, chosen.walk_path
            entrance = by_id[chosen.entrance_id]
            end = (entrance.latitude, entrance.longitude)
            plan.lines.append(
                _point(end, role=f"{role}_entrance", entrance_id=chosen.entrance_id)
            )
            if decision.status is not DecisionStatus.CONFIRMED or conflict:
                plan.questions.append(f"confirm_{role}_entrance")
            if ReasonCode.NO_WALKING_ROUTE in chosen.reasons:
                plan.questions.append("final_walk_not_mapped")
    if ride is None:
        raise Unavailable("no_permitted_route", f"No permitted route to {role} is known")
    for path, mode in ((ride, "ride"), (walk, "walk")):
        if path is None:
            continue
        if profile.vehicle_class is VehicleClass.PEDESTRIAN:
            mode = "walk"
        plan.legs.append(_leg(call, router, path, mode, f"to_{role}", depart_at))
        depart_at += timedelta(seconds=path.assumed_duration_s)
        plan.paths.append(path)
        line = _line(router.geometry(path), role=f"to_{role}", mode=mode,
                     confirmed=path.confirmed)
        if line is not None:
            plan.lines.append(line)
    plan.ends.append(end)
    last = ride.portions[-1] if ride.portions else None
    if last is None:
        return list(origins)
    stop = EdgePoint(last.edge_id, last.end_m)
    concerns = stop_concerns(network, stop)
    plan.legs[-1 if walk is None else -2]["stop_concerns"] = [c.value for c in concerns]
    if profile.vehicle_class is VehicleClass.PEDESTRIAN:
        return both_directions(routing, stop)
    # The rider leaves the way they were facing; turning round needs a permitted place.
    return [stop]


def _plan_route(call: _Call) -> _Answer:
    _only(
        call.inputs,
        ("origin", "pickup", "destination", "closures", "depart_at", "handling_s"), "inputs",
    )
    _only(call.options, ("vehicle", "algorithm", "alternatives", "now"), "options")
    depart = call.now
    if call.inputs.get("depart_at") is not None:
        depart = timestamp(call.inputs["depart_at"], "depart_at")
        if depart < call.now:
            raise RequestError("invalid_request", "depart_at cannot be before now")
    origin, origins = _origins(call)
    router = FastRouter(
        call.dataset.network, now=call.now, reports=_reports(call), index=call.dataset.routing,
        algorithm=_choice(call.options, "algorithm", ALGORITHMS, "astar"),
    )
    plan = _Plan([], [], [], [], [])
    here: Sequence[Endpoint] = origins
    clock = depart
    if call.inputs.get("pickup") is not None:
        here = _reach(call, router, here, _mapping(call.inputs["pickup"], "pickup"), "pickup",
                      plan, clock)
        # Gates on the second leg are judged at the time the rider gets there.
        waiting = call.inputs.get("handling_s")
        handling = 300.0 if waiting is None else non_negative(waiting, "handling_s")
        clock += timedelta(seconds=handling + sum(p.assumed_duration_s for p in plan.paths))
    first_leg = len(plan.paths)
    target = _mapping(call.inputs.get("destination"), "destination")
    _reach(call, router, here, target, "destination", plan, clock)
    others = _whole(call.options, "alternatives", 0, 0, 3)
    alternatives = []
    if others:
        main = plan.paths[first_leg]
        if main.portions:
            last = main.portions[-1]
            for path in router.alternatives(
                here, [EdgePoint(last.edge_id, last.end_m)], call.profile, depart_at=clock,
                limit=others + 1, allow_unknown=not main.confirmed,
            ):
                if path.edge_ids != main.edge_ids:
                    alternatives.append(_leg(call, router, path, "ride", "alternative", clock))
                    line = _line(router.geometry(path), role="alternative", mode="ride",
                                 confirmed=path.confirmed)
                    if line is not None:
                        plan.lines.append(line)
    questions = list(dict.fromkeys(plan.questions))
    if any(not p.confirmed for p in plan.paths):
        questions.append("confirm_unverified_roads")
    if not call.dataset.network.turn_data_complete:
        questions.append("check_turn_signs")
    answer = _Answer(CONFIRM if questions else OK, {
        "vehicle": call.profile.name,
        "distance_m": round(sum(p.distance_m for p in plan.paths), 1),
        "assumed_duration_s": round(sum(p.assumed_duration_s for p in plan.paths), 1),
        "legs": plan.legs, "alternatives": alternatives, "questions": questions,
        "algorithm": router.used_algorithm,
    })
    answer.features = [
        _point((origin.latitude, origin.longitude), role="origin"),
        *(_point(p, role="stop") for p in plan.ends), *plan.lines,
    ]
    answer.warn("Durations use a fixed speed and are not arrival times")
    if "check_turn_signs" in questions:
        answer.warn("Turn bans are only partly mapped; obey road signs")
    if any(leg["permission_basis_m"].get("class_default") for leg in plan.legs):
        answer.warn(
            "Some roads carry no access tag and are treated as public by their class",
        )
    return answer


def _process_trace(call: _Call) -> _Answer:
    _only(call.inputs, ("fixes", "consent"), "inputs")
    consent = _consent(call.inputs, "trace_processing")
    fixes = _fixes(call)
    if len(fixes) < 2:
        raise RequestError("invalid_request", "A trace needs at least two fixes")
    method = _choice(call.options, "method", METHODS, "adaptive")
    points = smooth(fixes, method=method)
    if not points:
        raise Unavailable("no_usable_fix", "No fix is accurate enough to use")
    places = [(p.latitude, p.longitude) for p in points]
    matched = []
    local = None
    if _flag(call.options, "match", True):
        local = neighbourhood(call.dataset.network, box_around(places))
        if local is not None:
            matched = match_to_roads(local, fixes, points, call.profile, consent=consent)
    segments = sorted({p.segment for p in points})
    gaps = []
    for a, b in pairwise(points):
        if a.segment != b.segment:
            gaps.append({
                "from": fixes[a.index].observed_at.isoformat(),
                "to": fixes[b.index].observed_at.isoformat(),
                "duration_s": (fixes[b.index].observed_at - fixes[a.index].observed_at)
                .total_seconds(),
            })
    radii = sorted(p.uncertainty_m for p in points)
    answer = _Answer(OK if not gaps else CONFIRM, {
        "method": method, "fixes_received": len(fixes), "fixes_used": len(points),
        "fixes_downweighted": sum(p.weight < 0.5 for p in points),
        "segments": len(segments), "gaps": gaps,
        "observed_distance_m": round(path_length(points), 1),
        "median_uncertainty_m": round(radii[len(radii) // 2], 1),
        "matched_fixes": len(matched) if local is not None else None,
        "matched_streets": sorted({
            name for m in matched if (name := call.dataset.network.rules[m.edge_id].name)
        }),
    })
    for segment in segments:
        own = [p for p in points if p.segment == segment]
        # One entry per position of the line, so a player can show each fix in time.
        line = _line([(p.latitude, p.longitude) for p in own], role="smoothed_trace",
                     segment=segment, fixes=[p.index for p in own],
                     uncertainty_m=[round(p.uncertainty_m, 1) for p in own])
        if line is not None:
            answer.features.append(line)
    answer.features += [
        _point((m.latitude, m.longitude), role="matched_point", fix=m.index,
               confidence=round(m.confidence, 3))
        for m in matched
    ]
    if gaps:
        answer.warn("Movement during gaps is unknown and was not filled in")
    if local is None:
        answer.warn("No mapped road lies near this trace")
    return answer


def _audit_trip(call: _Call) -> _Answer:
    names = (
        "fixes", "trip_start", "trip_end", "legs", "displayed_m", "planned_m", "payout_policy",
        "reported_minor", "waiting_s", "consent",
    )
    _only(call.inputs, names, "inputs")
    consent = _consent(call.inputs, "distance_audit")
    fixes = _fixes(call)
    start = timestamp(call.inputs.get("trip_start"), "trip_start")
    end = timestamp(call.inputs.get("trip_end"), "trip_end")
    legs = []
    for i, item in enumerate(_items(call.inputs.get("legs", ()), "legs", 50)):
        entry = _mapping(item, f"legs[{i}]")
        _only(entry, ("kind", "start", "end"), f"legs[{i}]")
        legs.append(TripLeg(
            LegKind(entry.get("kind")), timestamp(entry.get("start"), "start"),
            timestamp(entry.get("end"), "end"),
        ))

    def metres(name: str) -> float | None:
        value = call.inputs.get(name)
        return None if value is None else non_negative(value, name)

    local = None
    if fixes and _flag(call.options, "match", True):
        local = neighbourhood(
            call.dataset.network, box_around([(f.latitude, f.longitude) for f in fixes])
        )
    audit = audit_distance(
        fixes, trip_start=start, trip_end=end, consent=consent, legs=legs,
        displayed_m=metres("displayed_m"), planned_m=metres("planned_m"), network=local,
        profile=call.profile,
    )
    payout = None
    if call.inputs.get("payout_policy") is not None or call.inputs.get("reported_minor") is not None:
        raw = call.inputs.get("payout_policy")
        policy = None if raw is None else PayoutPolicy.from_dict(_mapping(raw, "payout_policy"))
        reported, waiting = call.inputs.get("reported_minor"), call.inputs.get("waiting_s")
        for value, name in ((reported, "reported_minor"), (waiting, "waiting_s")):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise RequestError("invalid_request", f"{name} must be a whole number")
        payout = reconcile_payout(
            policy, completed_at=end, reported_minor=reported, audit=audit,  # type: ignore
            waiting_s=waiting,  # type: ignore[arg-type]
        )
    document = jsonable(audit)
    assert isinstance(document, dict)
    document["portions"] = [
        {"edge_id": p.edge_id, "length_m": round(p.length_m, 1), "inferred": p.inferred}
        for p in audit.portions
    ]
    document["coverage"] = round(audit.coverage, 4)
    doubts = bool(audit.reasons) or (payout is not None and bool(payout.reasons))
    answer = _Answer(CONFIRM if doubts else OK, {
        "audit": document, "payout": None if payout is None else jsonable(payout),
    })
    if call.inputs.get("payout_policy") is None:
        answer.warn("Without the rate card no expected payout is given")
    answer.warn(
            "A difference is a question for support, not evidence of wrongdoing",
    )
    return answer


def _benchmark(call: _Call) -> _Answer:
    from .evaluation import SUITES, run_suite

    _only(call.inputs, ("suite", "cases", "seed"), "inputs")
    suite = _choice(call.inputs, "suite", tuple(SUITES), "pins")
    cases = _whole(call.inputs, "cases", 200, 20, 2_000)
    seed = _whole(call.inputs, "seed", 2026, 0, 2**31 - 1)
    result = run_suite(call.dataset, suite, cases=cases, seed=seed)
    answer = _Answer(OK, {
        "suite": suite, "cases": cases, "seed": seed,
        "evidence": call.dataset.manifest.evidence, "simulated_events": True,
    }, metrics=result)
    answer.warn("Deliveries are simulated; this is not field accuracy")
    return answer


_HANDLERS: dict[str, Callable[[_Call], _Answer]] = {
    "validate_pin": _validate_pin, "rank_entrances": _rank_entrances, "plan_route": _plan_route,
    "process_trace": _process_trace, "audit_trip": _audit_trip, "benchmark": _benchmark,
}
_OPTIONS = {
    "validate_pin": ("vehicle", "now"), "rank_entrances": ("vehicle", "now"),
    "plan_route": ("vehicle", "now", "algorithm", "alternatives"),
    "process_trace": ("vehicle", "now", "method", "match"),
    "audit_trip": ("vehicle", "now", "match"), "benchmark": ("now",),
}


def _response(status: str, data: dict[str, object] | None = None, **parts: object) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "status": status, "data": data or {},
        "geojson": {"type": "FeatureCollection", "features": parts.get("features", [])},
        "warnings": parts.get("warnings", []), "provenance": parts.get("provenance", {}),
        "metrics": parts.get("metrics", {}),
    }


def _failure(status: str, code: str, message: str, provenance: dict | None = None) -> dict:
    return _response(
        status, {"code": code, "message": message}, provenance=provenance or {}
    )


def _texts(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _texts(item)
            if isinstance(key, str) and not key.replace("_", "").isalpha():
                yield key
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _safe_message(error: Exception, request: Mapping[str, object]) -> str:
    """The reason, unless it would repeat something the client sent."""
    message = str(error)
    if not message or any(t and t in message for t in _texts(request.get("inputs"))):
        return "A field holds a value that is not allowed"
    return message


def _run(request: object) -> dict:
    if not isinstance(request, Mapping):
        return _failure(ERROR, "invalid_request", "The request must be an object")
    provenance: dict = {}
    try:
        _only(request, ("schema_version", "operation", "dataset_id", "inputs", "options"),
              "The request")
        if request.get("schema_version") != SCHEMA_VERSION:
            raise RequestError("unsupported_version", f"schema_version must be {SCHEMA_VERSION}")
        operation = _choice(request, "operation", OPERATIONS, "")
        inputs = _mapping(request.get("inputs", {}), "inputs")
        options = _mapping(request.get("options", {}), "options")
        _only(options, _OPTIONS[operation], "options")
        now = (
            datetime.now(timezone.utc) if options.get("now") is None
            else timestamp(options["now"], "now")
        )
        dataset_id = request.get("dataset_id")
        if not isinstance(dataset_id, str):
            raise RequestError("invalid_request", "dataset_id must be text")
        try:
            dataset = load_dataset(dataset_id)
        except DatasetError as error:
            return _failure(UNAVAILABLE, "dataset_unavailable", str(error))
        provenance = {**dataset.manifest.provenance(), "operation": operation,
                      "decided_at": now.isoformat()}
        answer = _HANDLERS[operation](_Call(dataset, inputs, options, now))
    except Unavailable as error:
        return _failure(UNAVAILABLE, error.code, str(error), provenance)
    except RequestError as error:
        return _failure(ERROR, error.code, str(error), provenance)
    except (TypeError, ValueError, PermissionError) as error:
        return _failure(ERROR, "invalid_value", _safe_message(error, request), provenance)
    return _response(
        answer.status, answer.data, features=answer.features, warnings=answer.warnings,
        provenance=provenance, metrics=answer.metrics,
    )


def run_case(request: dict) -> dict:
    """Answer one request of the fieldkit contract.

    Bad requests come back with status ``error`` and unanswerable ones with
    ``unavailable``; both carry ``data.code`` and ``data.message``. ``needs_confirmation``
    means the answer is usable only after a person checks what it lists.
    """
    started = time.perf_counter()
    response = _run(request)
    elapsed = (time.perf_counter() - started) * 1000
    response["metrics"] = {**response["metrics"], "elapsed_ms": round(elapsed, 2)}
    provenance = response["provenance"]
    _LOG.info(
        "operation=%s dataset=%s status=%s elapsed_ms=%.1f",
        provenance.get("operation", "unknown"), provenance.get("dataset_id", "unknown"),
        response["status"], elapsed,
    )
    return response


__all__ = ["MOTORCYCLE", "OPERATIONS", "PROFILES", "SCHEMA_VERSION", "run_case"]
