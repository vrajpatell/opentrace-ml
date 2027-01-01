"""Judge a customer pin against buildings, gates, roads and past arrivals.

The core :func:`opentrace_ml.lastmile.validate_pin` compares one distance with a fixed
allowance, which misses most pins that are 30-100 m off. This module asks which story
explains the pin better:

* *right place*: the customer meant this destination and the position has the stated
  error;
* *wrong place*: the pin was dropped 20 m to 3 km away from it.

The answer is a probability that depends on the stated accuracy and on the size of the
destination. A 40 m gap is damning for a 6 m fix and means nothing for a 60 m fix, so
the second case abstains. The pin itself is always returned unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ..lastmile._geometry import (
    LatLon,
    distance_m,
    from_xy,
    point_in_polygon,
    polygon_distance_m,
    segments_cross,
    to_xy,
)
from ..lastmile.contracts import (
    PEDESTRIAN,
    RADIUS_68_OVER_SIGMA,
    SCOOTER,
    Code,
    LocationObservation,
    VehicleProfile,
    positive,
)
from ..lastmile.pins import PinStatus
from .arrivals import DoorEstimate
from .dataset import Dataset
from .doors import Destination, DestinationLevel, destination_entrances

_BARRIER_CLASSES = frozenset({"motorway", "trunk", "primary"})


class PinFinding(Code):
    """Facts about a pin. Each is a reason to look, not a verdict by itself."""

    INSIDE_DESTINATION = "inside_destination"
    INSIDE_OTHER_BUILDING = "inside_other_building"
    IN_OTHER_COMPOUND = "in_other_compound"
    ACROSS_DIVIDED_ROAD = "across_divided_road"
    ACROSS_MAIN_ROAD = "across_main_road"
    BEHIND_WALL = "behind_wall"
    NEAREST_ENTRANCE_NOT_ACCESSIBLE = "nearest_entrance_not_accessible"
    MATCHES_PAST_ARRIVALS = "matches_past_arrivals"
    FAR_FROM_PAST_ARRIVALS = "far_from_past_arrivals"
    LANDMARK_NEARBY = "landmark_nearby"
    LANDMARK_FAR = "landmark_far"
    ADDRESS_NAMES_OTHER_PLACE = "address_names_other_place"
    ACCURACY_NOT_STATED = "accuracy_not_stated"
    ACCURACY_TOO_LOW = "accuracy_too_low"
    NO_FOOTPRINT = "no_footprint"
    POSITION_FROM_LISTING = "position_from_listing"
    POSITIONS_DISAGREE = "positions_disagree"


@dataclass(frozen=True, slots=True)
class PinModel:
    """Assumptions of the comparison. They come from simulation, not field data."""

    #: Share of wrong pins expected before looking.
    prior_wrong: float = 0.2
    #: How far from the outline a correct pin is still placed (door, kerb), 1 sigma.
    placement_m: float = 6.0
    #: Correct pins cluster this tightly around a learned door, 1 sigma.
    door_placement_m: float = 15.0
    nearest_wrong_m: float = 20.0
    farthest_wrong_m: float = 3000.0
    #: Share of positions with an error far beyond the stated accuracy.
    outlier_share: float = 0.02
    #: At or above this the pin is more likely wrong than right.
    mismatch_above: float = 0.5
    #: Below this nobody is asked. In between, the pin is *ambiguous* and the customer
    #: is asked. Chosen on simulated tuning pins; on real-map simulations about one
    #: correct pin in seventeen is asked about needlessly.
    consistent_below: float = 0.2
    #: Accuracies to average over when the client did not state one.
    assumed_accuracies_m: tuple[float, ...] = (8.0, 15.0, 30.0, 50.0)

    def __post_init__(self) -> None:
        for name in ("placement_m", "door_placement_m", "nearest_wrong_m", "farthest_wrong_m"):
            positive(getattr(self, name), name)
        if self.nearest_wrong_m >= self.farthest_wrong_m:
            raise ValueError("nearest_wrong_m must be below farthest_wrong_m")
        if not 0 < self.prior_wrong < 1 or not 0 <= self.outlier_share < 1:
            raise ValueError("prior_wrong and outlier_share must be shares")
        if not 0 < self.consistent_below < self.mismatch_above < 1:
            raise ValueError("Decision limits must satisfy 0 < consistent < mismatch < 1")


@dataclass(frozen=True, slots=True, repr=False)
class AlternativePin:
    """A place to offer the customer. It is never applied automatically."""

    latitude: float
    longitude: float
    source: str
    uncertainty_m: float | None
    entrance_id: str | None = None

    def __repr__(self) -> str:
        return f"AlternativePin(source={self.source}, location=redacted)"


@dataclass(frozen=True, slots=True, repr=False)
class PinReport:
    """``original_pin`` is what the customer sent. Nothing here replaces it."""

    status: PinStatus
    original_pin: LocationObservation
    destination_id: str
    wrong_probability: float | None
    gap_m: float | None
    findings: tuple[PinFinding, ...]
    alternatives: tuple[AlternativePin, ...] = ()
    nearest_entrance_id: str | None = None
    accessible_entrance_id: str | None = None
    features: dict[str, float] = field(default_factory=dict)

    @property
    def requires_confirmation(self) -> bool:
        return self.status is not PinStatus.CONSISTENT

    def __repr__(self) -> str:
        return f"PinReport(status={self.status}, pin=redacted)"


def _inside_points(rings: Sequence[Sequence[LatLon]], origin: LatLon) -> np.ndarray:
    """Up to a few hundred evenly spread points inside the outlines, in metres."""
    found: list[tuple[float, float]] = []
    share = max(12, 160 // max(1, len(rings)))
    for ring in rings[:60]:
        flat = [to_xy(p, origin) for p in ring]
        xs, ys = [p[0] for p in flat], [p[1] for p in flat]
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        step = max(1.0, math.sqrt(max(width * height, 1.0) / share))
        inside = []
        for i in range(max(1, int(width / step))):
            for j in range(max(1, int(height / step))):
                x = min(xs) + (i + 0.5) * width / max(1, int(width / step))
                y = min(ys) + (j + 0.5) * height / max(1, int(height / step))
                if point_in_polygon(from_xy(x, y, origin), ring):
                    inside.append((x, y))
        found += inside or [(sum(xs) / len(xs), sum(ys) / len(ys))]
    return np.array(found)


def _area(ring: Sequence[LatLon], origin: LatLon) -> float:
    flat = [to_xy(p, origin) for p in ring]
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in pairwise([*flat, flat[0]]))) / 2


def _ring_density(distance: float, radii: np.ndarray, sigma: float) -> np.ndarray:
    """Density at ``distance`` from the centre of points spread on circles with noise."""
    x = distance * radii / sigma**2
    small = np.minimum(x, 500.0)
    # exp(-x)·I0(x), with its asymptotic form where I0 would overflow.
    scaled = np.where(
        x < 500, np.i0(small) * np.exp(-small),
        (1 + 1 / (8 * np.maximum(x, 1.0))) / np.sqrt(2 * math.pi * np.maximum(x, 1e-9)),
    )
    return np.exp(-((distance - radii) ** 2) / (2 * sigma**2)) * scaled / (2 * math.pi * sigma**2)


def wrong_place_probability(
    pin: LatLon,
    accuracy_m: float | None,
    rings: Sequence[Sequence[LatLon]],
    *,
    door: DoorEstimate | None = None,
    model: PinModel | None = None,
) -> tuple[float, float]:
    """Probability that ``pin`` was meant for somewhere else, and its gap in metres.

    ``door``, the place where past deliveries ended, is used only without a footprint.
    With one it changed nothing measurable on simulated tuning pins.
    """
    model = model or PinModel()
    if rings:
        origin = rings[0][0]
        x, y = to_xy(pin, origin)
        inside = _inside_points(rings, origin)
        gap = min(polygon_distance_m(pin, ring) for ring in rings)
        radius = math.sqrt(sum(_area(r, origin) for r in rings) / math.pi)
        squared = (inside[:, 0] - x) ** 2 + (inside[:, 1] - y) ** 2
        placement = model.placement_m
    elif door is not None:
        # A point with its own spread: learned doors stand in for a missing outline.
        away = distance_m(pin, (door.latitude, door.longitude))
        radius = model.door_placement_m
        gap = max(0.0, away - radius)
        squared = np.array([away**2])
        placement = math.hypot(model.door_placement_m, door.uncertainty_m)
    else:
        raise ValueError("A footprint or a learned door is needed")
    centre_gap = gap + radius if gap > 0 else min(radius, math.sqrt(float(squared.min())))
    shifts = np.geomspace(model.nearest_wrong_m, model.farthest_wrong_m, 96)
    wrong_share = 1 / len(shifts)  # Log-uniform: equal weight per step.
    accuracies = model.assumed_accuracies_m if accuracy_m is None else (accuracy_m,)
    total = 0.0
    for accuracy in accuracies:
        sigma = math.hypot(accuracy / RADIUS_68_OVER_SIGMA, placement)
        wide = 4 * sigma
        close = float(np.exp(-squared / (2 * sigma**2)).mean()) / (2 * math.pi * sigma**2)
        tail = float(np.exp(-squared / (2 * wide**2)).mean()) / (2 * math.pi * wide**2)
        right = (1 - model.outlier_share) * close + model.outlier_share * tail
        wrong = float(_ring_density(centre_gap, radius + shifts, sigma).sum()) * wrong_share
        weight = model.prior_wrong * wrong
        total += weight / (weight + (1 - model.prior_wrong) * right + 1e-300)
    return total / len(accuracies), gap


def _crossings(dataset: Dataset, pin: LatLon, target: LatLon) -> list[PinFinding]:
    """Divided roads, main roads and walls between the pin and the destination."""
    found = []
    gap = distance_m(pin, target)
    if gap > 1500:
        return []
    middle = ((pin[0] + target[0]) / 2, (pin[1] + target[1]) / 2)
    network = dataset.network
    divided = main = False
    for hit in dataset.routing.locator.near(*middle, gap / 2 + 5):
        rule = network.rules[hit.edge_id]
        if rule.level != 0 or not (rule.divided or rule.road_class in _BARRIER_CLASSES):
            continue
        if any(
            segments_cross(pin, target, a, b)
            for a, b in pairwise(network.edges[hit.edge_id].coordinates)
        ):
            divided |= rule.divided
            main = True
    if divided:
        found.append(PinFinding.ACROSS_DIVIDED_ROAD)
    elif main:
        found.append(PinFinding.ACROSS_MAIN_ROAD)
    for key, _ in dataset.wall_index.within(*middle, gap / 2 + 15):
        wall_id, part, _ = key.rsplit("|", 2)
        line = dataset.wall[wall_id].line
        if segments_cross(pin, target, line[int(part)], line[int(part) + 1]):
            found.append(PinFinding.BEHIND_WALL)
            break
    return found


def check_pin(
    dataset: Dataset,
    pin: LocationObservation,
    destination: Destination,
    *,
    accuracy_stated: bool = True,
    door: DoorEstimate | None = None,
    landmark: LatLon | None = None,
    address_conflict: bool = False,
    positions_disagree: bool = False,
    profile: VehicleProfile = SCOOTER,
    model: PinModel | None = None,
    max_accuracy_m: float = 100.0,
) -> PinReport:
    """Compare a pin with its destination and list places to offer instead.

    ``accuracy_stated=False`` says that ``pin.accuracy_m`` is a placeholder; the check
    then averages over plausible accuracies. ``landmark`` is the position of a landmark
    named in the address. An address that names another place never yields
    ``consistent``.

    A business listing can be hundreds of metres from the place it names. So when the
    destination is known only from listings, or map sources put it more than 150 m
    apart, distance alone gives ``ambiguous`` and no probability, never
    ``likely_mismatch``. Past arrivals settle the question.
    """
    model = model or PinModel()
    here = (pin.latitude, pin.longitude)
    findings: list[PinFinding] = []
    if not destination.rings and door is None:
        return PinReport(
            PinStatus.INSUFFICIENT_EVIDENCE, pin, destination.destination_id, None, None,
            (PinFinding.NO_FOOTPRINT,),
        )
    accuracy = pin.accuracy_m if accuracy_stated else None
    if accuracy is None:
        findings.append(PinFinding.ACCURACY_NOT_STATED)
    probability, gap = wrong_place_probability(
        here, accuracy, destination.rings, door=door, model=model
    )
    inside = any(point_in_polygon(here, r) for r in destination.rings)
    if inside:
        findings.append(PinFinding.INSIDE_DESTINATION)
    around = dataset.buildings.within(*here, 40.0)
    own_ids = {destination.destination_id}
    if destination.compound_id is not None and destination.level is not DestinationLevel.BUILDING:
        own_ids.update(dataset.compound[destination.compound_id].building_ids)
    elsewhere = bool(around) and around[0][1] == 0 and around[0][0].building_id not in own_ids
    if elsewhere and not inside:
        findings.append(PinFinding.INSIDE_OTHER_BUILDING)
    other_compound = None if not around else dataset.compound_of.get(around[0][0].building_id)
    if not inside and other_compound is not None and other_compound != destination.compound_id:
        findings.append(PinFinding.IN_OTHER_COMPOUND)
    crossings = [] if inside else _crossings(dataset, here, _nearest(here, destination))
    findings += crossings
    door_gap = None
    if door is not None:
        door_gap = distance_m(here, (door.latitude, door.longitude))
        limit = 2 * math.hypot(pin.accuracy_m, model.door_placement_m, door.uncertainty_m)
        findings.append(
            PinFinding.MATCHES_PAST_ARRIVALS if door_gap <= limit
            else PinFinding.FAR_FROM_PAST_ARRIVALS
        )
    if landmark is not None:
        close = distance_m(here, landmark) <= 300 + pin.accuracy_m
        findings.append(PinFinding.LANDMARK_NEARBY if close else PinFinding.LANDMARK_FAR)

    if accuracy is not None and accuracy > max_accuracy_m:
        findings.append(PinFinding.ACCURACY_TOO_LOW)
        # Even a poor fix rules a place out when it is many radii away.
        sure = probability >= 0.99 and gap > 4 * accuracy
        status = PinStatus.LIKELY_MISMATCH if sure else PinStatus.INSUFFICIENT_EVIDENCE
    elif probability >= model.mismatch_above:
        status = PinStatus.LIKELY_MISMATCH
    elif probability < model.consistent_below:
        status = PinStatus.CONSISTENT
    else:
        status = PinStatus.AMBIGUOUS
    if address_conflict:
        findings.append(PinFinding.ADDRESS_NAMES_OTHER_PLACE)
        if status is PinStatus.CONSISTENT:
            status = PinStatus.AMBIGUOUS

    listing = destination.level is DestinationLevel.PLACE
    shown: float | None = probability
    if listing:
        findings.append(PinFinding.POSITION_FROM_LISTING)
    if positions_disagree:
        findings.append(PinFinding.POSITIONS_DISAGREE)
    if status is PinStatus.LIKELY_MISMATCH and door is None and (listing or positions_disagree):
        status, shown = PinStatus.AMBIGUOUS, None

    entrances = destination_entrances(dataset, destination, profile, door=door)
    by_gap = sorted(
        entrances, key=lambda e: (distance_m(here, (e.latitude, e.longitude)), e.entrance_id)
    )
    usable = [e for e in by_gap if _open_on_foot(dataset, e.entry_edge_id)]
    nearest = by_gap[0].entrance_id if by_gap else None
    accessible = usable[0].entrance_id if usable else None
    if usable and nearest != accessible:
        findings.append(PinFinding.NEAREST_ENTRANCE_NOT_ACCESSIBLE)
    alternatives: list[AlternativePin] = []
    if status is not PinStatus.CONSISTENT:
        if door is not None:
            alternatives.append(
                AlternativePin(door.latitude, door.longitude, "past_arrivals", door.uncertainty_m)
            )
        alternatives += [
            AlternativePin(e.latitude, e.longitude, e.source.value, None, e.entrance_id)
            for e in usable if not e.entrance_id.startswith("arrivals:")
        ][:3]
        if not alternatives:
            alternatives.append(AlternativePin(*destination.centre, "building_centre", None))
    features = {
        "log_odds": math.log(max(probability, 1e-9) / max(1 - probability, 1e-9)),
        "gap_m": min(gap, 5000.0),
        "gap_over_accuracy": min(gap / max(pin.accuracy_m, 1.0), 100.0),
        "accuracy_m": pin.accuracy_m,
        "inside_other_building": float(elsewhere),
        "other_compound": float(PinFinding.IN_OTHER_COMPOUND in findings),
        "crosses_road": float(any(
            f in (PinFinding.ACROSS_DIVIDED_ROAD, PinFinding.ACROSS_MAIN_ROAD) for f in crossings
        )),
        "nearest_building_m": around[0][1] if around else 40.0,
        "door_gap_m": -1.0 if door_gap is None else min(door_gap, 5000.0),
    }
    return PinReport(
        status, pin, destination.destination_id, shown, gap, tuple(findings),
        tuple(alternatives), nearest, accessible, features,
    )


def _nearest(here: LatLon, destination: Destination) -> LatLon:
    """A vertex or centre of the destination close to ``here``."""
    points = [p for ring in destination.rings for p in ring] or [destination.centre]
    return min(points, key=lambda p: distance_m(here, p))


def _open_on_foot(dataset: Dataset, entry_edge_id: str | None) -> bool:
    """Whether nothing on the map bars people on foot from this entrance."""
    if entry_edge_id is None:
        return True
    routing = dataset.routing
    return routing.tables(PEDESTRIAN).access[routing.number[entry_edge_id]] > 0
