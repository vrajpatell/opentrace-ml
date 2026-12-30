"""Compose pin checks, entrance selection and routing into one last-mile plan."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..hazards import DEFAULT_POTHOLE_LABELS, RoadHazard
from ..models import GeoPoint
from ..routing import DEFAULT_ROUTE_WEIGHTS, RouteScoreWeights, RouteSignals, score_route
from ._geometry import LatLon
from .access import AccessPolicy, AccessReport
from .address import AddressParts
from .buildings import BuildingDirectory, FinalStop
from .contracts import (
    CONTRACT_VERSION,
    SCOOTER,
    Code,
    DecisionStatus,
    LocationObservation,
    ObservationSource,
    Purpose,
    ReasonCode,
    VehicleProfile,
    aware,
    jsonable,
    non_negative,
    positive,
)
from .entrances import (
    Entrance,
    EntranceDecision,
    EntrancePolicy,
    EntranceRanker,
    assess_by_road,
    rank_entrances,
    resolve_pickup,
)
from .geocoding import GeocodeQuery, Geocoder
from .network import RestrictedNetwork
from .pins import PinPolicy, PinStatus, PinValidation, validate_pin
from .router import EdgePoint, Endpoint, LastMileRouter, RoutePath, attach_origin


class Question(Code):
    """Things only a person can settle. Hosts choose the wording and the recipient."""

    CONFIRM_RIDER_ROAD = "confirm_rider_road"
    CONFIRM_PICKUP_POINT = "confirm_pickup_point"
    CONFIRM_ADDRESS = "confirm_address"
    CONFIRM_PIN = "confirm_pin"
    CONFIRM_ENTRANCE_ACCESS = "confirm_entrance_access"
    CHOOSE_ENTRANCE = "choose_entrance"
    ASK_INTERNAL_DIRECTIONS = "ask_internal_directions"
    NO_ROUTE_CONTACT_SUPPORT = "no_route_contact_support"


# --- Comparing feasible alternatives ------------------------------------------------


@dataclass(frozen=True, slots=True)
class TravelTimeEvidence:
    """A measured travel time for one edge and vehicle, valid until ``valid_until``.

    ``validated`` means it was checked against observed trips of this vehicle type.
    """

    edge_id: str
    vehicle: str
    seconds: float
    samples: int
    validated: bool
    source: str
    valid_until: datetime

    def __post_init__(self) -> None:
        positive(self.seconds, "seconds")
        aware(self.valid_until, "valid_until")


@dataclass(frozen=True, slots=True)
class SegmentForecast:
    """A traffic forecast tied to one edge. ``traffic_ratio`` is 0 (free) to 1 (jammed)."""

    edge_id: str
    traffic_ratio: float
    valid_from: datetime
    valid_to: datetime
    cadence_s: float
    training_domain: str

    def __post_init__(self) -> None:
        if not 0 <= non_negative(self.traffic_ratio, "traffic_ratio") <= 1:
            raise ValueError("traffic_ratio must be between 0 and 1")
        positive(self.cadence_s, "cadence_s")
        if aware(self.valid_to, "valid_to") <= aware(self.valid_from, "valid_from"):
            raise ValueError("valid_to must be after valid_from")


def usable_traffic_ratio(
    path: RoutePath,
    forecasts: Iterable[SegmentForecast],
    *,
    at: datetime,
    required_domain: str,
    max_cadence_s: float = 3600.0,
) -> float | None:
    """Length-weighted traffic ratio, or ``None`` unless forecasts truly apply.

    Every edge needs a forecast for that edge, covering ``at``, at a fine enough
    cadence, from a model trained on ``required_domain``. A single station
    elsewhere therefore never influences a route.
    """
    by_edge = {
        f.edge_id: f.traffic_ratio
        for f in sorted(forecasts, key=lambda f: (f.edge_id, f.valid_from, f.traffic_ratio))
        if f.valid_from <= at < f.valid_to
        and f.cadence_s <= max_cadence_s
        and f.training_domain == required_domain
    }
    total = sum(p.length_m for p in path.portions)
    if total <= 0 or any(p.edge_id not in by_edge for p in path.portions):
        return None
    return sum(by_edge[p.edge_id] * p.length_m for p in path.portions) / total


def validated_travel_time_s(
    path: RoutePath, evidence: Iterable[TravelTimeEvidence], *, at: datetime, min_samples: int = 30
) -> float | None:
    """Travel time from validated measurements covering the whole path, else ``None``."""
    by_edge: dict[str, float] = {}
    for item in sorted(evidence, key=lambda e: (e.edge_id, e.samples, e.seconds)):
        if (
            item.vehicle == path.profile
            and item.validated is True
            and item.samples >= min_samples
            and item.valid_until > at
        ):
            by_edge[item.edge_id] = item.seconds
    if not path.portions or any(p.edge_id not in by_edge for p in path.portions):
        return None
    # First and last edges count in full: the evidence covers whole edges only.
    return sum(by_edge[p.edge_id] for p in path.portions)


def hazards_on_path(
    network: RestrictedNetwork,
    path: RoutePath,
    hazards: Iterable[RoadHazard],
    *,
    radius_m: float = 10.0,
    pothole_labels: Sequence[str] = DEFAULT_POTHOLE_LABELS,
) -> tuple[int, int]:
    """Count (potholes, other hazards) whose nearest edges include the path.

    A hazard has no height, so one under a flyover counts for both levels.
    """
    portions: dict[str, list[tuple[float, float]]] = {}
    for portion in path.portions:
        portions.setdefault(portion.edge_id, []).append((portion.start_m, portion.end_m))
    potholes = other = 0
    for hazard in hazards:
        near = network.road_network.candidates(
            GeoPoint(hazard.latitude, hazard.longitude, 0.0), radius_m, len(network.edges)
        )
        if any(
            c.distance_m <= near[0].distance_m + 2.0
            and any(a - 1 <= c.offset_m <= b + 1 for a, b in portions.get(c.edge.edge_id, ()))
            for c in near
        ):
            if hazard.label in pothole_labels:
                potholes += 1
            else:
                other += 1
    return potholes, other


@dataclass(frozen=True, slots=True)
class RankedRoute:
    path: RoutePath
    score: Mapping[str, object]
    travel_time_s: float | None


def rank_routes(
    network: RestrictedNetwork,
    paths: Sequence[RoutePath],
    *,
    at: datetime,
    hazards: Iterable[RoadHazard] = (),
    travel_times: Iterable[TravelTimeEvidence] = (),
    forecasts: Iterable[SegmentForecast] = (),
    training_domain: str = "",
    weights: RouteScoreWeights = DEFAULT_ROUTE_WEIGHTS,
) -> list[RankedRoute]:
    """Order permitted paths with the existing :func:`opentrace_ml.score_route`.

    Paths with unknown edges are refused: scoring compares routes that are already
    permitted and must not be able to promote one that is not.
    """
    if any(not path.confirmed for path in paths):
        raise ValueError("Only confirmed paths can be ranked")
    travelled = [p for p in paths if p.distance_m > 0]
    if not travelled:
        return [RankedRoute(p, {}, None) for p in paths]
    hazards, travel_times, forecasts = list(hazards), list(travel_times), list(forecasts)
    shortest = min(p.distance_m for p in travelled)
    ranked = []
    for path in travelled:
        potholes, other = hazards_on_path(network, path, hazards)
        ratio = usable_traffic_ratio(path, forecasts, at=at, required_domain=training_domain)
        signals = RouteSignals(
            "|".join(path.edge_ids), path.distance_m, shortest, potholes, other, ratio or 0.0
        )
        ranked.append(
            RankedRoute(
                path,
                score_route(signals, weights),
                validated_travel_time_s(path, travel_times, at=at),
            )
        )
    timed = all(r.travel_time_s is not None for r in ranked)
    ranked.sort(
        key=lambda r: (
            -float(r.score["reliability_score"]),  # type: ignore[arg-type]
            r.travel_time_s if timed and r.travel_time_s is not None else r.path.distance_m,
            r.path.edge_ids,
        )
    )
    return ranked


# --- Replanning ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReplanDecision:
    switch: bool
    reason: str


def decide_replan(
    router: LastMileRouter,
    remaining: RoutePath,
    candidate: RoutePath | None,
    profile: VehicleProfile,
    *,
    depart_at: datetime,
    last_switch_at: datetime | None = None,
    min_saving_m: float = 100.0,
    min_saving_ratio: float = 0.15,
    min_interval_s: float = 60.0,
) -> ReplanDecision:
    """Decide whether to leave the ``remaining`` route, without flip-flopping.

    A route that is no longer permitted is always abandoned. Otherwise a new route
    must be confirmed, clearly shorter, and not follow another switch too closely.
    """
    if router.check_path(remaining.portions, profile, depart_at=depart_at):
        return ReplanDecision(True, "current_route_not_permitted")
    if candidate is None or not candidate.confirmed:
        return ReplanDecision(False, "no_confirmed_alternative")
    if last_switch_at is not None:
        elapsed = (depart_at - last_switch_at).total_seconds()
        if elapsed < min_interval_s:
            return ReplanDecision(False, "switched_recently")
    saving = remaining.distance_m - candidate.distance_m
    if saving >= max(min_saving_m, min_saving_ratio * remaining.distance_m):
        return ReplanDecision(True, "clearly_shorter")
    return ReplanDecision(False, "saving_too_small")


# --- Complete plan ------------------------------------------------------------------


@dataclass(frozen=True, slots=True, repr=False)
class StopRequest:
    """One stop. ``destination_id`` may be omitted when an address identifies it."""

    pin: LocationObservation
    entrances: tuple[Entrance, ...]
    destination_id: str | None = None
    address: AddressParts | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entrances", tuple(self.entrances))
        if self.destination_id is None and self.address is None:
            raise ValueError("A stop needs a destination_id or an address")

    def __repr__(self) -> str:
        return "StopRequest(redacted)"


@dataclass(frozen=True, slots=True, repr=False)
class LastMilePlan:
    """The decision, its evidence and what remains to be asked.

    ``status`` is ``confirmed`` only when every edge ridden and walked is permitted
    by the supplied evidence and nothing about the destination is in doubt.
    ``geometry`` is private; :meth:`as_dict` leaves out coordinates and addresses.
    """

    contract: str
    graph_version: str
    status: DecisionStatus
    decided_at: datetime
    pickup: EntranceDecision
    pin_check: PinValidation | None
    dropoff: EntranceDecision | None
    final_stop: FinalStop | None
    pickup_path: RoutePath | None
    delivery_path: RoutePath | None
    walking_path: RoutePath | None
    questions: tuple[Question, ...]
    reasons: tuple[ReasonCode, ...]
    geometry: Mapping[str, list[LatLon]]

    _private_fields = ("geometry",)

    def __repr__(self) -> str:
        return f"LastMilePlan(status={self.status}, details=redacted)"

    def as_dict(self) -> dict[str, object]:
        """JSON-compatible operational response without coordinates or addresses."""
        document = jsonable(self)
        assert isinstance(document, dict)
        check = document.get("pin_check")
        if isinstance(check, dict):
            check["requires_confirmation"] = (
                self.pin_check is not None and self.pin_check.requires_confirmation
            )
        return document


def plan_last_mile(
    network: RestrictedNetwork,
    *,
    rider: LocationObservation,
    pickup: StopRequest,
    dropoff: StopRequest,
    now: datetime,
    profile: VehicleProfile = SCOOTER,
    reports: Iterable[AccessReport] = (),
    geocoder: Geocoder | None = None,
    directory: BuildingDirectory | None = None,
    ranker: EntranceRanker | None = None,
    hazards: Iterable[RoadHazard] = (),
    handling_s: float = 300.0,
    max_rider_fix_age_s: float = 60.0,
    access_policy: AccessPolicy | None = None,
    entrance_policy: EntrancePolicy | None = None,
    pin_policy: PinPolicy | None = None,
) -> LastMilePlan:
    """Plan rider → pickup → drop-off, including the final walk.

    ``handling_s`` is the assumed wait at the pickup; it only shifts when gates are
    checked. The function performs no network access. When evidence is missing or
    contradictory it returns questions instead of guessing.
    """
    aware(now, "now")
    if pickup.destination_id is None:
        raise ValueError("The pickup stop needs a destination_id")
    router = LastMileRouter(network, now=now, reports=reports, policy=access_policy)
    hazards = list(hazards)
    questions: list[Question] = []
    reasons: list[ReasonCode] = []
    geometry: dict[str, list[LatLon]] = {}

    start = attach_origin(network, rider, profile)
    origins: Sequence[Endpoint] = start.origins
    reasons.extend(start.reasons)
    if start.reasons:
        questions.append(Question.CONFIRM_RIDER_ROAD)
    if (
        rider.source is ObservationSource.DEVICE_GPS
        and not 0 <= rider.age_seconds(now) <= max_rider_fix_age_s
    ):
        reasons.append(ReasonCode.ORIGIN_STALE)
        questions.append(Question.CONFIRM_RIDER_ROAD)

    pickup_decision = resolve_pickup(
        router, pickup.entrances, merchant_id=pickup.destination_id, origins=origins,
        depart_at=now, profile=profile, pin=pickup.pin, ranker=ranker, policy=entrance_policy,
    )
    _ask(pickup_decision, Question.CONFIRM_PICKUP_POINT, questions)

    # Drop-off: settle what the address means before choosing a gate for it.
    pin_check: PinValidation | None = None
    place_id = dropoff.destination_id
    if dropoff.address is not None and geocoder is not None:
        candidates = geocoder.geocode(GeocodeQuery.from_address(dropoff.address))
        gates = [
            (e.name, e.latitude, e.longitude)
            for e in dropoff.entrances
            if e.name and Purpose.DELIVERY in e.purposes
        ]
        pin_check = validate_pin(
            dropoff.pin, dropoff.address, candidates,
            now=now, network=network, entrances=gates, profile=profile, policy=pin_policy,
        )
        place_id = place_id or pin_check.place_id
        if pin_check.status is PinStatus.LIKELY_MISMATCH:
            questions.append(Question.CONFIRM_PIN)
        elif pin_check.status is not PinStatus.CONSISTENT:
            questions.append(Question.CONFIRM_ADDRESS)

    pickup_path: RoutePath | None = None
    delivery_path: RoutePath | None = None
    walking_path: RoutePath | None = None
    final_stop: FinalStop | None = None
    decision: EntranceDecision | None = None
    if place_id is None:
        reasons.append(ReasonCode.DESTINATION_UNRESOLVED)
        questions.append(Question.CONFIRM_ADDRESS)

    chosen = pickup_decision.selected
    if chosen is not None and chosen.vehicle_path is not None:
        counter = next(
            e for e in pickup.entrances
            if (e.destination_id, e.entrance_id) == (pickup.destination_id, chosen.entrance_id)
        )
        pickup_path = chosen.vehicle_path
        for road in _by_hazards(router, origins, counter, profile, now, hazards, pickup_path):
            if assess_by_road(
                router, counter, chosen, road,
                walk_targets=(), profile=profile, depart_at=now, policy=entrance_policy,
            ):
                pickup_path = road
                break
        geometry["to_pickup"] = router.geometry(pickup_path)
        leave_at = now + timedelta(seconds=pickup_path.assumed_duration_s + handling_s)
        last = pickup_path.portions[-1] if pickup_path.portions else None
        pickup_origin = (
            [EdgePoint(last.edge_id, last.end_m, pickup_path.edge_ids[:-1])] if last is not None
            else [counter.approaches[pickup_path.destination_index]]
        )
        if place_id is not None:
            address = dropoff.address or AddressParts("")
            final_stop = (directory or BuildingDirectory(())).final_stop(place_id, address)
            decision = rank_entrances(
                router, dropoff.entrances, destination_id=place_id, purpose=Purpose.DELIVERY,
                origins=pickup_origin, depart_at=leave_at, profile=profile, pin=dropoff.pin,
                address=dropoff.address, walk_targets=final_stop.target_nodes, ranker=ranker,
                policy=entrance_policy,
            )
            _ask(decision, Question.CONFIRM_ENTRANCE_ACCESS, questions)
            gate = decision.selected
            if gate is not None and gate.vehicle_path is not None:
                door = next(
                    e for e in dropoff.entrances
                    if (e.destination_id, e.entrance_id) == (place_id, gate.entrance_id)
                )
                delivery_path, arrival = gate.vehicle_path, gate
                for road in _by_hazards(
                    router, pickup_origin, door, profile, leave_at, hazards, delivery_path
                ):
                    # The gate or the walk may have changed by the time a detour arrives.
                    again = assess_by_road(
                        router, door, gate, road, walk_targets=final_stop.target_nodes,
                        profile=profile, depart_at=leave_at, policy=entrance_policy,
                    )
                    if again is not None:
                        delivery_path, arrival = road, again
                        break
                geometry["delivery"] = router.geometry(delivery_path)
                walking_path = arrival.walk_path
                if walking_path is not None:
                    geometry["walking"] = router.geometry(walking_path)
                    reasons.append(ReasonCode.WALKING_HANDOFF)
                reasons.extend(final_stop.reasons)
                if not final_stop.complete or arrival.targets_missed:
                    questions.append(Question.ASK_INTERNAL_DIRECTIONS)

    blocking = [q for q in questions if q is not Question.ASK_INTERNAL_DIRECTIONS]
    decisions = [d for d in (pickup_decision, decision) if d is not None]
    if any(d.status is DecisionStatus.NO_PERMITTED_OPTION for d in decisions):
        status = DecisionStatus.NO_PERMITTED_OPTION
    elif any(d.status is DecisionStatus.INSUFFICIENT_EVIDENCE for d in decisions):
        status = DecisionStatus.INSUFFICIENT_EVIDENCE
    elif blocking or delivery_path is None:
        status = DecisionStatus.NEEDS_CONFIRMATION
    else:
        status = DecisionStatus.CONFIRMED
    return LastMilePlan(
        CONTRACT_VERSION, network.graph_version, status, now, pickup_decision, pin_check,
        decision, final_stop, pickup_path, delivery_path, walking_path,
        tuple(dict.fromkeys(questions)), tuple(dict.fromkeys(reasons)), geometry,
    )


def _by_hazards(
    router: LastMileRouter,
    origins: Sequence[Endpoint],
    entrance: Entrance,
    profile: VehicleProfile,
    depart_at: datetime,
    hazards: Sequence[RoadHazard],
    shortest: RoutePath,
) -> list[RoutePath]:
    """Permitted roads to ``entrance``, best first once hazards are counted."""
    if not hazards or shortest.distance_m == 0:
        return []
    paths = router.alternatives(origins, entrance.approaches, profile, depart_at=depart_at)
    return [r.path for r in rank_routes(router.network, paths, at=depart_at, hazards=hazards)]


def _ask(decision: EntranceDecision, question: Question, questions: list[Question]) -> None:
    if decision.status is DecisionStatus.NO_PERMITTED_OPTION:
        questions.append(Question.NO_ROUTE_CONTACT_SUPPORT)
    elif decision.status is DecisionStatus.INSUFFICIENT_EVIDENCE:
        questions.append(question)
    elif decision.status is DecisionStatus.NEEDS_CONFIRMATION:
        choose = {ReasonCode.COMPETING_ENTRANCES, ReasonCode.LOW_CONFIDENCE} & set(decision.reasons)
        questions.append(Question.CHOOSE_ENTRANCE if choose else question)
