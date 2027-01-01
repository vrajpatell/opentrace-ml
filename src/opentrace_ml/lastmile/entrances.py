"""Choose a reachable pickup counter or delivery entrance.

Order of work: closures and permissions remove candidates, routing proves which
remaining ones can be reached, and only then does a score order them. Neither the
baseline score nor a learned ranker can bring back an entrance that access rules
removed. Scores are scores; only a calibrated ranker reports probabilities.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

from ..hazards import cluster_detections
from ..models import BoundingBox, Detection, GeoDetection
from ._geometry import distance_m
from .access import WeeklySchedule
from .address import AddressParts, name_similarity
from .contracts import (
    PEDESTRIAN,
    RADIUS_68_OVER_SIGMA,
    SCOOTER,
    Access,
    Code,
    DecisionStatus,
    LocationObservation,
    ProcessingConsent,
    Purpose,
    ReasonCode,
    VehicleProfile,
    aware,
    coordinate,
    identifier,
    non_negative,
    positive,
)
from .network import RestrictedNetwork
from .router import EdgePoint, Endpoint, LastMileRouter, NodePoint, RoutePath, approach_points

FEATURE_VERSION = "entrance-features/v1"
FEATURES: tuple[str, ...] = (
    "pin_proximity",
    "address_agreement",
    "source_quality",
    "freshness",
    "trip_support",
    "approach_cost",
    "is_nearest_to_pin",
)


class EntranceSource(Code):
    """Evidence behind an entrance, strongest first."""

    AUTHORIZED = "authorized"
    MERCHANT_CONFIRMED = "merchant_confirmed"
    MAPPED = "mapped"
    HISTORICAL = "historical"


_SOURCE_QUALITY = {
    EntranceSource.AUTHORIZED: 1.0,
    EntranceSource.MERCHANT_CONFIRMED: 0.9,
    EntranceSource.MAPPED: 0.6,
    EntranceSource.HISTORICAL: 0.3,
}


@dataclass(frozen=True, slots=True, repr=False)
class Entrance:
    """A door, gate or counter, separate from the destination it serves.

    ``approaches`` are the vehicle stopping points beside it. ``stopping`` says
    whether stopping there is verified. ``walk_node`` is where walking starts and
    ``entry_edge_id`` is the pedestrian edge through the gate, whose barrier
    decides whether the gate is open. ``site_id`` tells apart the old and new
    premises of a merchant that moved.
    """

    entrance_id: str
    destination_id: str
    latitude: float
    longitude: float
    purposes: frozenset[Purpose]
    approaches: tuple[EdgePoint, ...]
    source: EntranceSource
    observed_at: datetime
    stopping: Access = Access.UNKNOWN
    name: str | None = None
    walk_node: str | None = None
    entry_edge_id: str | None = None
    hours: WeeklySchedule | None = None
    site_id: str | None = None
    valid_until: datetime | None = None
    distinct_trips: int = 0

    _private_fields = ("latitude", "longitude")

    def __post_init__(self) -> None:
        identifier(self.entrance_id, "entrance_id")
        identifier(self.destination_id, "destination_id")
        coordinate(self.latitude, self.longitude)
        object.__setattr__(self, "purposes", frozenset(Purpose(p) for p in self.purposes))
        object.__setattr__(self, "approaches", tuple(self.approaches))
        object.__setattr__(self, "source", EntranceSource(self.source))
        object.__setattr__(self, "stopping", Access(self.stopping))
        aware(self.observed_at, "observed_at")
        if self.valid_until is not None:
            aware(self.valid_until, "valid_until")
        if isinstance(self.distinct_trips, bool) or not isinstance(self.distinct_trips, int):
            raise TypeError("distinct_trips must be an integer")
        if self.distinct_trips < 0:
            raise ValueError("distinct_trips cannot be negative")

    def __repr__(self) -> str:
        return f"Entrance(source={self.source}, location=redacted)"


@dataclass(frozen=True, slots=True)
class EntrancePolicy:
    """Baseline weights and decision limits. Weights are normalized to sum to 1."""

    weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "pin_proximity": 0.25,
            "address_agreement": 0.25,
            "source_quality": 0.15,
            "freshness": 0.10,
            "trip_support": 0.10,
            "approach_cost": 0.15,
        }
    )
    #: Baseline score lead needed to select without asking.
    min_margin: float = 0.03
    stale_after_days: float = 365.0
    freshness_days: float = 180.0
    #: Extra walking metres count this many times a riding metre.
    walk_factor: float = 3.0

    def __post_init__(self) -> None:
        if not self.weights or not set(self.weights) <= set(FEATURES):
            raise ValueError("weights must name known entrance features")
        total = sum(non_negative(v, "weight") for v in self.weights.values())
        if total <= 0:
            raise ValueError("At least one weight must be positive")
        object.__setattr__(self, "weights", {k: v / total for k, v in self.weights.items()})
        non_negative(self.min_margin, "min_margin")
        for name in ("stale_after_days", "freshness_days", "walk_factor"):
            positive(getattr(self, name), name)


class EntranceRanker(Protocol):
    """Interface of learned rankers. Implementations must be deterministic."""

    feature_version: str
    #: Smallest top probability that may be selected without asking.
    auto_threshold: float | None

    def scores(self, features: Sequence[Mapping[str, float]]) -> list[float]:
        """One score per candidate; higher is better."""

    def probabilities(self, features: Sequence[Mapping[str, float]]) -> list[float] | None:
        """Calibrated choice probabilities, or ``None`` when not calibrated."""


class EntranceState(Code):
    FEASIBLE = "feasible"
    UNCONFIRMED = "unconfirmed"
    ELIMINATED = "eliminated"


@dataclass(frozen=True, slots=True)
class EntranceAssessment:
    """Evidence about one entrance. ``walk_target`` is the node reached on foot."""

    entrance_id: str
    state: EntranceState
    reasons: tuple[ReasonCode, ...]
    vehicle_path: RoutePath | None = None
    walk_path: RoutePath | None = None
    walk_target: str | None = None
    targets_missed: int = 0
    score: float | None = None
    probability: float | None = None
    features: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EntranceDecision:
    status: DecisionStatus
    selected: EntranceAssessment | None
    ranked: tuple[EntranceAssessment, ...]
    unconfirmed: tuple[EntranceAssessment, ...]
    eliminated: tuple[EntranceAssessment, ...]
    reasons: tuple[ReasonCode, ...]
    ranker: str


def _walk(
    router: LastMileRouter,
    entrance: Entrance,
    targets: Sequence[str],
    arrive_at: datetime,
    allow_unknown: bool,
) -> tuple[RoutePath | None, str | None, int]:
    """Deepest target reachable on foot, and how many deeper ones were missed."""
    if entrance.walk_node is not None:
        for missed, target in enumerate(targets):
            path = router.route(
                [NodePoint(entrance.walk_node)],
                [NodePoint(target)],
                PEDESTRIAN,
                depart_at=arrive_at,
                allow_unknown=allow_unknown,
            ).path
            if path is not None:
                return path, target, missed
    return None, None, len(targets)


def _precheck(
    entrance: Entrance, purpose: Purpose, now: datetime, newest_site: str | None
) -> ReasonCode | None:
    if purpose not in entrance.purposes:
        return ReasonCode.PURPOSE_MISMATCH
    if entrance.valid_until is not None and entrance.valid_until <= now:
        return ReasonCode.ENTRANCE_EXPIRED
    if newest_site is not None and entrance.site_id != newest_site:
        return ReasonCode.SUPERSEDED_SITE
    if entrance.stopping is Access.PROHIBITED:
        return ReasonCode.STOPPING_PROHIBITED
    return None


def _newest_site(entrances: Sequence[Entrance]) -> str | None:
    """Latest premises confirmed by an authorized source, if any record names one."""
    trusted = [
        e
        for e in entrances
        if e.site_id is not None
        and e.source in (EntranceSource.AUTHORIZED, EntranceSource.MERCHANT_CONFIRMED)
    ]
    if not trusted:
        return None
    return max(trusted, key=lambda e: (e.observed_at, e.site_id or "")).site_id


def _assess(
    router: LastMileRouter,
    entrance: Entrance,
    origins: Sequence[Endpoint],
    targets: Sequence[str],
    profile: VehicleProfile,
    depart_at: datetime,
    stale_after: timedelta,
    vehicle: RoutePath | None = None,
) -> EntranceAssessment:
    """Check one entrance at the arrival time of ``vehicle``, or of the shortest ride."""
    reasons: list[ReasonCode] = []
    if entrance.source is EntranceSource.HISTORICAL:
        # Past arrivals show where riders stopped, not that they may enter.
        reasons.append(ReasonCode.ENTRANCE_NOT_VERIFIED)
    if entrance.stopping is Access.UNKNOWN:
        reasons.append(ReasonCode.STOPPING_NOT_VERIFIED)
    if router.now - entrance.observed_at > stale_after:
        reasons.append(ReasonCode.ENTRANCE_STALE)

    def eliminated(*why: ReasonCode) -> EntranceAssessment:
        return EntranceAssessment(entrance.entrance_id, EntranceState.ELIMINATED, why)

    if vehicle is None:
        vehicle = router.route(origins, entrance.approaches, profile, depart_at=depart_at).path
    if vehicle is None:
        vehicle = router.route(
            origins, entrance.approaches, profile, depart_at=depart_at, allow_unknown=True
        ).path
        if vehicle is None:
            return eliminated(ReasonCode.NO_VEHICLE_ROUTE)
        reasons.append(ReasonCode.ROUTE_NEEDS_CONFIRMATION)
    arrive_at = depart_at + timedelta(seconds=vehicle.assumed_duration_s)
    if entrance.hours is not None and not entrance.hours.is_open(arrive_at):
        return eliminated(ReasonCode.COUNTER_CLOSED)
    if entrance.entry_edge_id is not None:
        crossing = timedelta(
            seconds=router.network.length_m(entrance.entry_edge_id) / PEDESTRIAN.assumed_speed_m_s
        )
        access, why = router.edge_access(
            entrance.entry_edge_id, PEDESTRIAN, arrive_at, arrive_at + crossing
        )
        if access is Access.PROHIBITED:
            return eliminated(why)
        if access is Access.UNKNOWN:
            reasons.append(why)
    walk, target, missed = _walk(router, entrance, targets, arrive_at, False)
    if missed and reasons:
        # Already unconfirmed: show where it would lead if the unknowns check out.
        walk, target, missed = _walk(router, entrance, targets, arrive_at, True)
    if missed:
        reasons.append(ReasonCode.NO_WALKING_ROUTE)
    blocking = [r for r in reasons if r is not ReasonCode.NO_WALKING_ROUTE]
    return EntranceAssessment(
        entrance.entrance_id,
        EntranceState.UNCONFIRMED if blocking else EntranceState.FEASIBLE,
        tuple(dict.fromkeys(reasons)),
        vehicle,
        walk,
        target,
        missed,
    )


def assess_by_road(
    router: LastMileRouter,
    entrance: Entrance,
    chosen: EntranceAssessment,
    road: RoutePath,
    *,
    walk_targets: Sequence[str],
    profile: VehicleProfile,
    depart_at: datetime,
    policy: EntrancePolicy | None = None,
) -> EntranceAssessment | None:
    """Assess ``chosen`` again for arriving by ``road``; ``None`` if that is worse.

    Opening hours, the gate and the walk depend on when the rider arrives, so
    evidence gathered for one road cannot be reused for a longer one.
    """
    stale_after = timedelta(days=(policy or EntrancePolicy()).stale_after_days)
    again = _assess(router, entrance, (), walk_targets, profile, depart_at, stale_after, road)
    same = again.state is chosen.state and again.targets_missed <= chosen.targets_missed
    return again if same else None


def entrance_features(
    entrances: Sequence[Entrance],
    assessments: Sequence[EntranceAssessment],
    *,
    now: datetime,
    pin: LocationObservation | None = None,
    address: AddressParts | None = None,
    policy: EntrancePolicy | None = None,
) -> list[dict[str, float]]:
    """Features in [0, 1] for one group of candidates, using only past evidence."""
    policy = policy or EntrancePolicy()
    if any(entrance.observed_at > now for entrance in entrances):
        raise ValueError("Entrance evidence cannot be newer than the decision time")
    gaps = [
        None if pin is None else distance_m((pin.latitude, pin.longitude), (e.latitude, e.longitude))
        for e in entrances
    ]
    known = [gap for gap in gaps if gap is not None]
    costs = [
        (a.vehicle_path.distance_m if a.vehicle_path else 0.0)
        + policy.walk_factor * (a.walk_path.distance_m if a.walk_path else 0.0)
        for a in assessments
    ]
    rows = []
    for entrance, gap, cost in zip(entrances, gaps, costs):
        proximity = 0.5
        if gap is not None and pin is not None:
            proximity = math.exp(-gap / (30.0 + 2 * pin.accuracy_m / RADIUS_68_OVER_SIGMA))
        agreement = 0.5
        if address is not None and address.gate and entrance.name:
            agreement = 1.0 if name_similarity(address.gate, entrance.name) >= 0.86 else 0.0
        age_days = (now - entrance.observed_at).total_seconds() / 86_400
        rows.append(
            {
                "pin_proximity": proximity,
                "address_agreement": agreement,
                "source_quality": _SOURCE_QUALITY[entrance.source],
                "freshness": math.exp(-age_days / policy.freshness_days),
                "trip_support": 1 - math.exp(-entrance.distinct_trips / 10),
                "approach_cost": math.exp(-(cost - min(costs)) / 500),
                "is_nearest_to_pin": float(bool(known) and gap == min(known)),
            }
        )
    return rows


def baseline_score(features: Mapping[str, float], policy: EntrancePolicy | None = None) -> float:
    """Weighted mean of the named features, in [0, 1]. Not a probability."""
    policy = policy or EntrancePolicy()
    return sum(weight * features[name] for name, weight in policy.weights.items())


def rank_entrances(
    router: LastMileRouter,
    entrances: Sequence[Entrance],
    *,
    destination_id: str,
    purpose: Purpose,
    origins: Sequence[Endpoint],
    depart_at: datetime,
    profile: VehicleProfile = SCOOTER,
    pin: LocationObservation | None = None,
    address: AddressParts | None = None,
    walk_targets: Sequence[str] = (),
    ranker: EntranceRanker | None = None,
    policy: EntrancePolicy | None = None,
) -> EntranceDecision:
    """Rank entrances of one destination that can be reached with permission.

    ``walk_targets`` are nodes to reach on foot, deepest first (see
    :meth:`BuildingDirectory.final_stop`). Entrances that reach a deeper target
    come first; the score orders the rest. Candidates whose access is unknown are
    returned under ``unconfirmed`` and never selected.
    """
    policy = policy or EntrancePolicy()
    purpose = Purpose(purpose)
    aware(depart_at, "depart_at")
    identifier(destination_id, "destination_id")
    pool = sorted(
        (e for e in entrances if e.destination_id == destination_id and e.observed_at <= router.now),
        key=lambda e: e.entrance_id,
    )
    if len({e.entrance_id for e in pool}) != len(pool):
        raise ValueError("entrance_id values must be unique")
    name = "baseline" if ranker is None else "learned"
    if not pool:
        return EntranceDecision(
            DecisionStatus.INSUFFICIENT_EVIDENCE, None, (), (), (),
            (ReasonCode.NO_KNOWN_ENTRANCE,), name,
        )
    newest_site = _newest_site([e for e in pool if purpose in e.purposes])
    stale_after = timedelta(days=policy.stale_after_days)
    assessed: list[EntranceAssessment] = []
    for entrance in pool:
        why = _precheck(entrance, purpose, router.now, newest_site)
        if why is not None:
            assessed.append(
                EntranceAssessment(entrance.entrance_id, EntranceState.ELIMINATED, (why,))
            )
        else:
            assessed.append(
                _assess(router, entrance, origins, walk_targets, profile, depart_at, stale_after)
            )
    by_id = {e.entrance_id: e for e in pool}
    eliminated = tuple(a for a in assessed if a.state is EntranceState.ELIMINATED)
    open_ones = [a for a in assessed if a.state is not EntranceState.ELIMINATED]
    reasons: list[ReasonCode] = []

    feasible: list[EntranceAssessment] = []
    unconfirmed: list[EntranceAssessment] = []
    for state, group in (
        (EntranceState.FEASIBLE, feasible),
        (EntranceState.UNCONFIRMED, unconfirmed),
    ):
        members = [a for a in open_ones if a.state is state]
        if not members:
            continue
        rows = entrance_features(
            [by_id[a.entrance_id] for a in members],
            members, now=router.now, pin=pin, address=address, policy=policy,
        )
        scores, probabilities = _scores(rows, ranker, policy, reasons)
        group.extend(
            EntranceAssessment(
                a.entrance_id, a.state, a.reasons, a.vehicle_path, a.walk_path, a.walk_target,
                a.targets_missed, scores[i],
                None if probabilities is None else probabilities[i], rows[i],
            )
            for i, a in enumerate(members)
        )
        group.sort(key=lambda a: (a.targets_missed, -(a.score or 0.0), a.entrance_id))
    if ReasonCode.RANKER_FALLBACK in reasons:
        name = "baseline"

    if not feasible:
        status = (
            DecisionStatus.NEEDS_CONFIRMATION if unconfirmed
            else DecisionStatus.NO_PERMITTED_OPTION
        )
        if unconfirmed:
            reasons.append(ReasonCode.ROUTE_NEEDS_CONFIRMATION)
        return EntranceDecision(
            status, None, (), tuple(unconfirmed), eliminated, tuple(dict.fromkeys(reasons)), name
        )

    top = feasible[0]
    status = DecisionStatus.CONFIRMED
    rivals = [a for a in feasible[1:] if a.targets_missed == top.targets_missed]
    if not rivals:
        reasons.append(ReasonCode.ONLY_REACHABLE_ENTRANCE)
    elif ranker is not None and name == "learned" and top.probability is not None:
        threshold = ranker.auto_threshold
        if threshold is None or top.probability < threshold:
            reasons.append(ReasonCode.LOW_CONFIDENCE)
            status = DecisionStatus.NEEDS_CONFIRMATION
        else:
            reasons.append(ReasonCode.HIGHEST_RANKED)
    elif name == "learned":
        # An uncalibrated learned score has no meaning beyond its order.
        reasons.append(ReasonCode.LOW_CONFIDENCE)
        status = DecisionStatus.NEEDS_CONFIRMATION
    elif (top.score or 0.0) - (rivals[0].score or 0.0) < policy.min_margin:
        reasons.append(ReasonCode.COMPETING_ENTRANCES)
        status = DecisionStatus.NEEDS_CONFIRMATION
    else:
        reasons.append(ReasonCode.HIGHEST_RANKED)
    chosen = by_id[top.entrance_id]
    if address is not None and address.gate and chosen.name:
        same = name_similarity(address.gate, chosen.name) >= 0.86
        reasons.append(
            ReasonCode.ADDRESS_NAMES_ENTRANCE if same else ReasonCode.ADDRESS_NAMES_OTHER_ENTRANCE
        )
    if pin is not None:
        usable = [e for e in pool if purpose in e.purposes]
        nearest = min(
            usable,
            key=lambda e: (
                distance_m((pin.latitude, pin.longitude), (e.latitude, e.longitude)),
                e.entrance_id,
            ),
        )
        if nearest.entrance_id in {a.entrance_id for a in eliminated}:
            reasons.append(ReasonCode.NEAREST_ENTRANCE_BLOCKED)
    if (
        not router.network.turn_data_complete
        and profile.vehicle_class is not PEDESTRIAN.vehicle_class
    ):
        reasons.append(ReasonCode.TURN_DATA_INCOMPLETE)
        status = DecisionStatus.NEEDS_CONFIRMATION
    return EntranceDecision(
        status, top, tuple(feasible), tuple(unconfirmed), eliminated,
        tuple(dict.fromkeys(reasons)), name,
    )


def _scores(
    rows: Sequence[Mapping[str, float]],
    ranker: EntranceRanker | None,
    policy: EntrancePolicy,
    reasons: list[ReasonCode],
) -> tuple[list[float], list[float] | None]:
    if ranker is not None:
        if ranker.feature_version == FEATURE_VERSION:
            scores = ranker.scores(rows)
            if len(scores) == len(rows) and all(math.isfinite(s) for s in scores):
                return scores, ranker.probabilities(rows)
        reasons.append(ReasonCode.RANKER_FALLBACK)
    return [baseline_score(row, policy) for row in rows], None


def resolve_pickup(
    router: LastMileRouter,
    entrances: Sequence[Entrance],
    *,
    merchant_id: str,
    origins: Sequence[Endpoint],
    depart_at: datetime,
    profile: VehicleProfile = SCOOTER,
    pin: LocationObservation | None = None,
    ranker: EntranceRanker | None = None,
    policy: EntrancePolicy | None = None,
) -> EntranceDecision:
    """Pick the merchant counter or service door to ride to.

    The merchant's pin is only one input: a pin on the rear wall cannot pull the
    choice to a road that has no pickup door. When a merchant-confirmed or
    authorized record shows newer premises, older premises are eliminated with
    ``superseded_site``.
    """
    return rank_entrances(
        router, entrances, destination_id=merchant_id, purpose=Purpose.PICKUP, origins=origins,
        depart_at=depart_at, profile=profile, pin=pin, ranker=ranker, policy=policy,
    )


@dataclass(frozen=True, slots=True, repr=False)
class ArrivalObservation:
    """One ping near a past, confirmed handover. ``trip_id`` is a pseudonym."""

    trip_id: str
    destination_id: str
    purpose: Purpose
    latitude: float
    longitude: float
    accuracy_m: float
    observed_at: datetime
    dwell_s: float
    handover_confirmed: bool

    def __post_init__(self) -> None:
        identifier(self.trip_id, "trip_id")
        identifier(self.destination_id, "destination_id")
        object.__setattr__(self, "purpose", Purpose(self.purpose))
        coordinate(self.latitude, self.longitude)
        positive(self.accuracy_m, "accuracy_m")
        non_negative(self.dwell_s, "dwell_s")
        aware(self.observed_at, "observed_at")

    def __repr__(self) -> str:
        return "ArrivalObservation(redacted)"


def entrances_from_arrivals(
    network: RestrictedNetwork,
    arrivals: Iterable[ArrivalObservation],
    *,
    consent: ProcessingConsent,
    now: datetime,
    drives_on_left: bool,
    profile: VehicleProfile = SCOOTER,
    radius_m: float = 15.0,
    min_trips: int = 3,
    min_dwell_s: float = 45.0,
    max_accuracy_m: float = 25.0,
) -> list[Entrance]:
    """Propose entrances from consented past arrivals.

    Only confirmed handovers with a real dwell count, so pass-through traffic and
    pauses on the way are dropped. Each trip contributes one median position.
    Destinations, purposes and road sides are separated before clustering. The
    proposals have source ``historical``, which can never be selected without
    confirmation. ``distinct_trips`` counts trip pseudonyms, not people.
    """
    consent.require("entrance_inference")
    aware(now, "now")
    if isinstance(min_trips, bool) or not isinstance(min_trips, int) or min_trips < 3:
        raise ValueError("min_trips must be an integer of at least 3")
    trips: dict[tuple[str, Purpose, str], list[ArrivalObservation]] = {}
    for item in arrivals:
        if (
            item.handover_confirmed is True
            and item.dwell_s >= min_dwell_s
            and item.accuracy_m <= max_accuracy_m
            and item.observed_at <= now
        ):
            trips.setdefault((item.destination_id, item.purpose, item.trip_id), []).append(item)
    located = []
    latest: dict[str, datetime] = {}
    kept: dict[str, tuple[str, Purpose, tuple[EdgePoint, ...]]] = {}
    for (destination, purpose, trip), pings in sorted(trips.items()):
        latitude = statistics.median(p.latitude for p in pings)
        longitude = statistics.median(p.longitude for p in pings)
        approaches = approach_points(
            network, latitude, longitude, profile, drives_on_left=drives_on_left
        )
        if not approaches:
            continue
        ways = sorted({network.way_id(a.edge_id) for a in approaches})
        label = "|".join((destination, purpose.value, *ways))
        kept.setdefault(label, (destination, purpose, approaches))
        frame = f"{trip}|{label}"
        latest[frame] = max(p.observed_at for p in pings)
        confidence = min(1.0, 5.0 / statistics.median(p.accuracy_m for p in pings))
        located.append(
            GeoDetection(
                Detection(label, confidence, BoundingBox(0, 0, 0, 0), 0.0, frame),
                latitude,
                longitude,
            )
        )
    proposals = []
    # Reuses hazard clustering: same label, single linkage, accuracy-weighted centre.
    clusters = cluster_detections(located, radius_m=radius_m, min_detections=min_trips)
    ordered = sorted(clusters, key=lambda c: (c.label, c.latitude, c.longitude))
    for number, cluster in enumerate(ordered, start=1):
        destination, purpose, _ = kept[cluster.label]
        centre = (cluster.latitude, cluster.longitude)
        members = [
            latest[item.detection.frame_id or ""]
            for item in located
            if item.detection.label == cluster.label
            and distance_m((item.latitude, item.longitude), centre) <= radius_m * 2
        ]
        proposals.append(
            Entrance(
                f"historical-{number}",
                destination,
                cluster.latitude,
                cluster.longitude,
                frozenset({purpose}),
                approach_points(
                    network, cluster.latitude, cluster.longitude, profile,
                    drives_on_left=drives_on_left,
                ),
                EntranceSource.HISTORICAL,
                max(members, default=now),
                distinct_trips=cluster.frames,
            )
        )
    return proposals
