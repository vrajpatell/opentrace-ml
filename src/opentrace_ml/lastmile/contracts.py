"""Versioned data contracts, reason codes and validation shared by the package.

Conventions used everywhere in :mod:`opentrace_ml.lastmile`:

* distances are metres, durations seconds, angles degrees clockwise from north;
* absolute times are timezone-aware :class:`datetime.datetime` values;
* Python objects use latitude, longitude; GeoJSON positions are longitude, latitude;
* ``accuracy_m`` is a 68 % horizontal radius, the convention mobile platforms use.

Invalid arguments raise ``ValueError``/``TypeError``. A valid request without
enough evidence returns a result whose status and reason codes say so. Error
messages and ``repr`` never contain coordinates, addresses or identifiers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime
from enum import Enum
from numbers import Real

from ..models import GeoPoint

CONTRACT_VERSION = "lastmile/v1"

#: Ratio of the 95 % to the 68 % radius of a circular Gaussian position error.
RADIUS_95_OVER_68 = math.sqrt(math.log(1 - 0.95) / math.log(1 - 0.68))
#: 68 % radius divided by the per-axis standard deviation.
RADIUS_68_OVER_SIGMA = math.sqrt(-2 * math.log(1 - 0.68))


class Code(str, Enum):
    """Base for string enums that serialize as their value."""

    def __str__(self) -> str:
        return str(self.value)


class VehicleClass(Code):
    MOTORCYCLE = "motorcycle"
    CAR = "car"
    PEDESTRIAN = "pedestrian"


class Access(Code):
    """What the available evidence says about using an edge, gate or stop."""

    ALLOWED = "allowed"
    PROHIBITED = "prohibited"
    UNKNOWN = "unknown"


class Purpose(Code):
    PICKUP = "pickup"
    DELIVERY = "delivery"


class ObservationSource(Code):
    DEVICE_GPS = "device_gps"
    CUSTOMER_PIN = "customer_pin"
    MERCHANT_PIN = "merchant_pin"
    GEOCODER = "geocoder"
    SYNTHETIC = "synthetic"


class DecisionStatus(Code):
    """Outcome of a selection or plan."""

    CONFIRMED = "confirmed"
    NEEDS_CONFIRMATION = "needs_confirmation"
    NO_PERMITTED_OPTION = "no_permitted_option"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ReasonCode(Code):
    """Machine-readable reasons. Values are stable within ``lastmile/v1``."""

    # Pins and addresses
    PIN_WITHIN_PLACE = "pin_within_place"
    PIN_NEAR_PLACE = "pin_near_place"
    PIN_FAR_FROM_PLACE = "pin_far_from_place"
    PIN_DISTANCE_INCONCLUSIVE = "pin_distance_inconclusive"
    PIN_INACCURATE = "pin_inaccurate"
    PIN_STALE = "pin_stale"
    PIN_NOT_ON_PERMITTED_ROAD = "pin_not_on_permitted_road"
    WRONG_STREET = "wrong_street"
    OPPOSITE_ROAD_SIDE = "opposite_road_side"
    CORRECT_PLACE_DIFFERENT_GATE = "correct_place_different_gate"
    LANDMARK_SUPPORTS_PIN = "landmark_supports_pin"
    LANDMARK_FAR_FROM_PIN = "landmark_far_from_pin"
    POSTAL_CODE_CONFLICT = "postal_code_conflict"
    POSTAL_CODE_INVALID = "postal_code_invalid"
    ADDRESS_FIELD_CONFLICT = "address_field_conflict"
    ADDRESS_NOT_RESOLVED = "address_not_resolved"
    COARSE_RESOLUTION = "coarse_resolution"
    COMPETING_PLACES = "competing_places"
    FUZZY_NAME_MATCH = "fuzzy_name_match"
    GEOCODER_UNAVAILABLE = "geocoder_unavailable"
    # Access evidence
    MAPPED_PERMISSION = "mapped_permission"
    MAPPED_PROHIBITION = "mapped_prohibition"
    ACCESS_NOT_RECORDED = "access_not_recorded"
    FOOT_ONLY_PATH = "foot_only_path"
    WIDTH_TOO_NARROW = "width_too_narrow"
    SURFACE_UNSUITABLE = "surface_unsuitable"
    UNSUPPORTED_RESTRICTION = "unsupported_restriction"
    TURN_PROHIBITED = "turn_prohibited"
    TURN_MANDATORY = "turn_mandatory"
    U_TURN_NOT_PERMITTED = "u_turn_not_permitted"
    DISCONNECTED = "disconnected"
    TURN_DATA_INCOMPLETE = "turn_data_incomplete"
    REPORTED_CLOSED = "reported_closed"
    REPORTED_OPEN = "reported_open"
    REPORT_UNCONFIRMED = "report_unconfirmed"
    CONFLICTING_REPORTS = "conflicting_reports"
    CLOSURE_REPORT_EXPIRED = "closure_report_expired"
    SCHEDULED_OPEN = "scheduled_open"
    SCHEDULED_CLOSED = "scheduled_closed"
    ACCESS_CHANGES_NEAR_ARRIVAL = "access_changes_near_arrival"
    # Entrances
    PURPOSE_MISMATCH = "purpose_mismatch"
    SUPERSEDED_SITE = "superseded_site"
    ENTRANCE_EXPIRED = "entrance_expired"
    ENTRANCE_STALE = "entrance_stale"
    ENTRANCE_NOT_VERIFIED = "entrance_not_verified"
    COUNTER_CLOSED = "counter_closed"
    STOPPING_PROHIBITED = "stopping_prohibited"
    STOPPING_NOT_VERIFIED = "stopping_not_verified"
    NO_VEHICLE_ROUTE = "no_vehicle_route"
    NO_WALKING_ROUTE = "no_walking_route"
    ROUTE_NEEDS_CONFIRMATION = "route_needs_confirmation"
    COMPETING_ENTRANCES = "competing_entrances"
    ONLY_REACHABLE_ENTRANCE = "only_reachable_entrance"
    HIGHEST_RANKED = "highest_ranked"
    ADDRESS_NAMES_ENTRANCE = "address_names_entrance"
    ADDRESS_NAMES_OTHER_ENTRANCE = "address_names_other_entrance"
    NO_KNOWN_ENTRANCE = "no_known_entrance"
    RANKER_FALLBACK = "ranker_fallback"
    LOW_CONFIDENCE = "low_confidence"
    # Internal navigation and planning
    DESTINATION_UNRESOLVED = "destination_unresolved"
    INTERIOR_NOT_MAPPED = "interior_not_mapped"
    INTERIOR_NOT_AUTHORIZED = "interior_not_authorized"
    HANDOFF_RULE = "handoff_rule"
    WALKING_HANDOFF = "walking_handoff"
    ORIGIN_OFF_NETWORK = "origin_off_network"
    ORIGIN_ROAD_AMBIGUOUS = "origin_road_ambiguous"
    ORIGIN_STALE = "origin_stale"
    NEAREST_ENTRANCE_BLOCKED = "nearest_entrance_blocked"
    # Tracking
    FIX_ACCEPTED = "fix_accepted"
    FIX_DUPLICATE = "fix_duplicate"
    FIX_OUT_OF_ORDER = "fix_out_of_order"
    FIX_FROM_FUTURE = "fix_from_future"
    FIX_INACCURATE = "fix_inaccurate"
    FIX_IMPLAUSIBLE = "fix_implausible"
    FIX_FROZEN = "fix_frozen"
    REACQUIRED = "reacquired"
    PROJECTED = "projected"
    PROJECTION_EXPIRED = "projection_expired"
    NETWORK_STALE = "network_stale"
    NO_FIX_YET = "no_fix_yet"
    # Audit and payout
    NO_OBSERVATIONS = "no_observations"
    MISSING_INTERVALS = "missing_intervals"
    COVERAGE_INSUFFICIENT = "coverage_insufficient"
    MATCHING_INCOMPLETE = "matching_incomplete"
    LEG_UNCLASSIFIED = "leg_unclassified"
    POLICY_MISSING = "policy_missing"
    POLICY_NOT_EFFECTIVE = "policy_not_effective"
    DISTANCE_MISSING = "distance_missing"
    WAITING_TIME_MISSING = "waiting_time_missing"
    REPORTED_PAYOUT_MISSING = "reported_payout_missing"
    DISTANCE_UNCERTAINTY = "distance_uncertainty"


def finite(value: object, name: str) -> float:
    """Return ``value`` as a float, rejecting bools, non-numbers, NaN and infinity."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def positive(value: object, name: str) -> float:
    number = finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def non_negative(value: object, name: str) -> float:
    number = finite(value, name)
    if number < 0:
        raise ValueError(f"{name} cannot be negative")
    return number


def identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def aware(value: object, name: str) -> datetime:
    """Require a timezone-aware datetime."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value


_RFC3339 = re.compile(
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})", re.ASCII
)


def timestamp(value: object, name: str) -> datetime:
    """Parse an RFC 3339 timestamp, which always carries an offset."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    match = _RFC3339.fullmatch(value)
    try:
        if match is None:
            raise ValueError
        whole, fraction, offset = match.groups()
        # Python 3.10 reads neither "Z" nor other than three or six decimals.
        micros = (fraction or "").ljust(6, "0")[:6]
        return datetime.fromisoformat(f"{whole}.{micros}{'+00:00' if offset == 'Z' else offset}")
    except ValueError:
        raise ValueError(f"{name} must be an RFC 3339 timestamp") from None


def coordinate(latitude: object, longitude: object) -> tuple[float, float]:
    """Validate a WGS84 latitude/longitude pair."""
    lat, lon = finite(latitude, "latitude"), finite(longitude, "longitude")
    if not -90 <= lat <= 90:
        raise ValueError("latitude must be between -90 and 90")
    if not -180 <= lon <= 180:
        raise ValueError("longitude must be between -180 and 180")
    return lat, lon


def jsonable(value: object) -> object:
    """Convert result objects to JSON-compatible values.

    Coordinate, address and trip fields are dropped at every level: a dataclass
    lists them in ``_private_fields``. The output is still operational data for
    the trip's own participants, not a public export.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        hidden = getattr(type(value), "_private_fields", ())
        return {
            f.name: jsonable(getattr(value, f.name))
            for f in fields(value)
            if f.name not in hidden and not f.name.startswith("_")
        }
    if isinstance(value, dict):
        return {str(jsonable(k)): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(v) for v in value), key=str)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


@dataclass(frozen=True, slots=True)
class VehicleProfile:
    """How a rider travels. ``assumed_speed_m_s`` only orders gate checks in time;

    it is a planning assumption, never an arrival-time claim.
    """

    name: str
    vehicle_class: VehicleClass
    width_m: float
    assumed_speed_m_s: float
    clearance_m: float = 0.3
    blocked_surfaces: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        identifier(self.name, "name")
        object.__setattr__(self, "vehicle_class", VehicleClass(self.vehicle_class))
        positive(self.width_m, "width_m")
        positive(self.assumed_speed_m_s, "assumed_speed_m_s")
        non_negative(self.clearance_m, "clearance_m")
        object.__setattr__(self, "blocked_surfaces", frozenset(self.blocked_surfaces))


SCOOTER = VehicleProfile(
    "scooter", VehicleClass.MOTORCYCLE, 0.8, 5.0, blocked_surfaces=frozenset({"steps", "sand"})
)
CAR = VehicleProfile(
    "car", VehicleClass.CAR, 1.8, 5.0, blocked_surfaces=frozenset({"steps", "sand"})
)
PEDESTRIAN = VehicleProfile("pedestrian", VehicleClass.PEDESTRIAN, 0.5, 1.2, clearance_m=0.0)


@dataclass(frozen=True, slots=True, repr=False)
class LocationObservation:
    """One measured or user-supplied position with its uncertainty.

    ``observed_at`` is when the position was measured, not when it arrived.
    ``heading_deg`` and ``speed_m_s`` are optional device readings.
    """

    latitude: float
    longitude: float
    accuracy_m: float
    observed_at: datetime
    source: ObservationSource
    heading_deg: float | None = None
    speed_m_s: float | None = None
    speed_accuracy_m_s: float | None = None

    _private_fields = ("latitude", "longitude")

    def __post_init__(self) -> None:
        lat, lon = coordinate(self.latitude, self.longitude)
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)
        object.__setattr__(self, "accuracy_m", positive(self.accuracy_m, "accuracy_m"))
        aware(self.observed_at, "observed_at")
        object.__setattr__(self, "source", ObservationSource(self.source))
        if self.heading_deg is not None and not 0 <= finite(self.heading_deg, "heading_deg") < 360:
            raise ValueError("heading_deg must be in [0, 360)")
        if self.speed_m_s is not None:
            non_negative(self.speed_m_s, "speed_m_s")
        if self.speed_accuracy_m_s is not None:
            positive(self.speed_accuracy_m_s, "speed_accuracy_m_s")

    def __repr__(self) -> str:
        return f"LocationObservation(source={self.source}, coordinates=redacted)"

    def age_seconds(self, now: datetime) -> float:
        """Seconds between measurement and ``now``; negative for future fixes."""
        return (aware(now, "now") - self.observed_at).total_seconds()

    def geo_point(self, timestamp_seconds: float = 0.0) -> GeoPoint:
        return GeoPoint(self.latitude, self.longitude, timestamp_seconds)

    def to_geojson_position(self) -> list[float]:
        """``[longitude, latitude]``, the order GeoJSON requires."""
        return [self.longitude, self.latitude]

    @classmethod
    def from_geojson_position(
        cls,
        position: object,
        *,
        accuracy_m: float,
        observed_at: datetime,
        source: ObservationSource,
    ) -> LocationObservation:
        """Build from a GeoJSON ``[longitude, latitude]`` position."""
        if not isinstance(position, (list, tuple)) or len(position) not in (2, 3):
            raise ValueError("A GeoJSON position is [longitude, latitude]")
        return cls(position[1], position[0], accuracy_m, observed_at, source)

    def to_dict(self) -> dict[str, object]:
        """Versioned document for storage or transport. It contains the coordinates."""
        return {
            "contract": CONTRACT_VERSION,
            "position": self.to_geojson_position(),
            "accuracy_m": self.accuracy_m,
            "observed_at": self.observed_at.isoformat(),
            "source": self.source.value,
            "heading_deg": self.heading_deg,
            "speed_m_s": self.speed_m_s,
            "speed_accuracy_m_s": self.speed_accuracy_m_s,
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> LocationObservation:
        """Read :meth:`to_dict` output, rejecting other versions and unknown fields."""
        if not isinstance(document, Mapping) or document.get("contract") != CONTRACT_VERSION:
            raise ValueError(f"Location observations must declare contract '{CONTRACT_VERSION}'")
        required = {"contract", "position", "accuracy_m", "observed_at", "source"}
        optional = {"heading_deg", "speed_m_s", "speed_accuracy_m_s"}
        if not required <= set(document) <= required | optional:
            raise ValueError("Location observation has missing or unknown fields")
        observation = cls.from_geojson_position(
            document["position"],
            accuracy_m=document["accuracy_m"],  # type: ignore[arg-type]
            observed_at=timestamp(document["observed_at"], "observed_at"),
            source=document["source"],  # type: ignore[arg-type]
        )
        return replace(
            observation,
            **{k: document[k] for k in optional & set(document)},  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ProcessingConsent:
    """Consent for named purposes, checked before historical traces are read."""

    purposes: frozenset[str]
    granted: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.purposes, str):
            raise TypeError("purposes must be a collection of strings")
        object.__setattr__(self, "purposes", frozenset(self.purposes))

    def require(self, purpose: str) -> None:
        if self.granted is not True or purpose not in self.purposes:
            raise PermissionError(f"Explicit consent for purpose '{purpose}' is required")
