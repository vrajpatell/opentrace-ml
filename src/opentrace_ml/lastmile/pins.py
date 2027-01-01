"""Check whether a location pin agrees with a written address."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

from ._geometry import distance_m, polygon_distance_m, segments_cross
from .address import AddressParts, name_similarity
from .contracts import (
    RADIUS_95_OVER_68,
    SCOOTER,
    Access,
    Code,
    LocationObservation,
    ObservationSource,
    ReasonCode,
    VehicleProfile,
    aware,
    positive,
)
from .geocoding import FINE_LEVELS, GeocodeCandidate, ResolutionLevel
from .network import RestrictedNetwork

__all__ = ["PinPolicy", "PinStatus", "PinValidation", "validate_pin"]


class PinStatus(Code):
    CONSISTENT = "consistent"
    LIKELY_MISMATCH = "likely_mismatch"
    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class PinPolicy:
    """Transparent thresholds in metres and seconds; tune them on labelled data."""

    max_accuracy_m: float = 100.0
    max_device_fix_age_s: float = 600.0
    #: Extra distance beyond the pin's 95 % radius before calling a mismatch.
    mismatch_margin_m: float = 60.0
    #: Text scores closer than this are treated as competing places.
    competing_score: float = 0.12
    landmark_radius_m: float = 250.0

    def __post_init__(self) -> None:
        for name in ("max_accuracy_m", "max_device_fix_age_s", "mismatch_margin_m",
                     "competing_score", "landmark_radius_m"):
            positive(getattr(self, name), name)


@dataclass(frozen=True, slots=True, repr=False)
class PinValidation:
    """Comparison result. The original pin is returned unchanged.

    ``place_id`` is set only when one place matches the address clearly.
    ``requires_confirmation`` is true whenever a host would have to ask before
    changing or relying on the pin; nothing here ever replaces it.
    """

    status: PinStatus
    reasons: tuple[ReasonCode, ...]
    original_pin: LocationObservation
    place_id: str | None = None
    place_level: ResolutionLevel | None = None
    distance_m: float | None = None
    allowance_m: float | None = None
    competing_place_ids: tuple[str, ...] = ()

    @property
    def requires_confirmation(self) -> bool:
        return self.status is not PinStatus.CONSISTENT

    def __repr__(self) -> str:
        return f"PinValidation(status={self.status}, pin=redacted)"


def _place_distance(pin: LocationObservation, place: GeocodeCandidate) -> float:
    here = (pin.latitude, pin.longitude)
    if place.footprint is not None:
        return polygon_distance_m(here, place.footprint)
    return max(0.0, distance_m(here, (place.latitude, place.longitude)) - place.radius_m)


def validate_pin(
    pin: LocationObservation,
    address: AddressParts,
    candidates: Sequence[GeocodeCandidate],
    *,
    now: datetime,
    network: RestrictedNetwork | None = None,
    entrances: Sequence[tuple[str, float, float]] = (),
    profile: VehicleProfile = SCOOTER,
    policy: PinPolicy | None = None,
) -> PinValidation:
    """Compare ``pin`` with geocoded ``candidates`` for ``address``.

    ``candidates`` come from any :class:`Geocoder`. ``entrances`` is an optional
    list of ``(gate name, latitude, longitude)`` for the matched place; it separates
    "right building, another gate" from "wrong building". ``network`` adds the
    street, road-side and reachability checks.

    A locality, postal-code or city match is too coarse to judge a doorstep, so it
    yields ``insufficient_evidence`` rather than a mismatch.
    """
    if not isinstance(pin, LocationObservation):
        raise TypeError("pin must be a LocationObservation")
    aware(now, "now")
    policy = policy or PinPolicy()
    reasons: list[ReasonCode] = []

    def result(status: PinStatus, **values: object) -> PinValidation:
        return PinValidation(
            status, tuple(dict.fromkeys(reasons)), pin, **values  # type: ignore[arg-type]
        )

    if address.invalid_postal_code:
        reasons.append(ReasonCode.POSTAL_CODE_INVALID)
    if address.conflicts:
        reasons.append(ReasonCode.ADDRESS_FIELD_CONFLICT)
    unusable = False
    if pin.accuracy_m > policy.max_accuracy_m:
        reasons.append(ReasonCode.PIN_INACCURATE)
        unusable = True
    if (
        pin.source is ObservationSource.DEVICE_GPS
        and not 0 <= pin.age_seconds(now) <= policy.max_device_fix_age_s
    ):
        reasons.append(ReasonCode.PIN_STALE)
        unusable = True

    fine = [c for c in candidates if c.level in FINE_LEVELS]
    if not fine:
        reasons.append(
            ReasonCode.COARSE_RESOLUTION if candidates else ReasonCode.ADDRESS_NOT_RESOLVED
        )
        return result(PinStatus.INSUFFICIENT_EVIDENCE)
    fine.sort(key=lambda c: (-c.match_score, c.place_id))
    best = fine[0]
    rivals = [
        c
        for c in fine[1:]
        if c.place_id != best.place_id
        and best.match_score - c.match_score < policy.competing_score
    ]
    if rivals:
        # Same-name societies: the pin may support one, but it cannot settle the address.
        reasons.append(ReasonCode.COMPETING_PLACES)
        if best.conflicts or any(c.conflicts for c in rivals):
            reasons.append(ReasonCode.ADDRESS_FIELD_CONFLICT)
        ids = tuple(sorted(c.place_id for c in (best, *rivals)))
        return result(PinStatus.AMBIGUOUS, competing_place_ids=ids)
    if best.fuzzy:
        reasons.append(ReasonCode.FUZZY_NAME_MATCH)
    if "postal_code" in best.conflicts:
        reasons.append(ReasonCode.POSTAL_CODE_CONFLICT)

    here = (pin.latitude, pin.longitude)
    gap = _place_distance(pin, best)
    allowance = pin.accuracy_m * RADIUS_95_OVER_68
    place = {
        "place_id": best.place_id,
        "place_level": best.level,
        "distance_m": gap,
        "allowance_m": allowance,
    }
    if unusable:
        return result(PinStatus.INSUFFICIENT_EVIDENCE, **place)

    if gap == 0:
        reasons.append(ReasonCode.PIN_WITHIN_PLACE)
        status = PinStatus.CONSISTENT
    elif gap <= allowance:
        reasons.append(ReasonCode.PIN_NEAR_PLACE)
        status = PinStatus.CONSISTENT
    elif gap > allowance + policy.mismatch_margin_m:
        reasons.append(ReasonCode.PIN_FAR_FROM_PLACE)
        status = PinStatus.LIKELY_MISMATCH
    else:
        reasons.append(ReasonCode.PIN_DISTANCE_INCONCLUSIVE)
        status = PinStatus.AMBIGUOUS

    if network is not None:
        reasons.extend(_road_reasons(pin, address, best, gap, network, profile))
    if status is PinStatus.CONSISTENT and address.gate and entrances:
        nearest = min(entrances, key=lambda e: (distance_m(here, (e[1], e[2])), e[0]))
        if name_similarity(address.gate, nearest[0]) < 0.86:
            reasons.append(ReasonCode.CORRECT_PLACE_DIFFERENT_GATE)
    for mark in candidates:
        if mark.level is ResolutionLevel.LANDMARK:
            near = _place_distance(pin, mark) <= policy.landmark_radius_m + allowance
            reasons.append(
                ReasonCode.LANDMARK_SUPPORTS_PIN if near else ReasonCode.LANDMARK_FAR_FROM_PIN
            )
    # Contradictory address text cannot support a confident answer either way.
    if status is PinStatus.CONSISTENT and (
        address.conflicts or ReasonCode.POSTAL_CODE_CONFLICT in reasons
    ):
        status = PinStatus.AMBIGUOUS
    return result(status, **place)


def _road_reasons(
    pin: LocationObservation,
    address: AddressParts,
    place: GeocodeCandidate,
    gap_m: float,
    network: RestrictedNetwork,
    profile: VehicleProfile,
) -> list[ReasonCode]:
    found = []
    here = (pin.latitude, pin.longitude)
    nearby = network.road_network.candidates(
        pin.geo_point(), max(50.0, pin.accuracy_m), len(network.edges)
    )
    drivable = [
        c for c in nearby if network.mapped_access(c.edge.edge_id, profile)[0] is Access.ALLOWED
    ]
    if not drivable or (nearby and drivable[0].distance_m > pin.accuracy_m):
        found.append(ReasonCode.PIN_NOT_ON_PERMITTED_ROAD)
    if gap_m > 0:
        street = address.street or place.street
        if street and drivable:
            name = network.rules[drivable[0].edge.edge_id].name
            if name and name_similarity(street, name) < 0.86:
                found.append(ReasonCode.WRONG_STREET)
        target = (place.latitude, place.longitude)
        if any(
            network.rules[edge_id].divided
            and any(segments_cross(here, target, a, b) for a, b in pairwise(edge.coordinates))
            for edge_id, edge in network.edges.items()
        ):
            found.append(ReasonCode.OPPOSITE_ROAD_SIDE)
    return found
