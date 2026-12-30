"""Explicit privacy boundary for reviewed, thresholded candidate road geometry."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .map_matching import MapMatchResult


@dataclass(frozen=True, slots=True)
class AggregateRoadCandidate:
    """A quantized aggregate cell; never contains contributor IDs or raw paths."""

    cell_lat: int
    cell_lon: int
    grid_degrees: float
    contributors: int
    minimum_contributors: int
    human_reviewed: bool = False
    noisy: bool = False
    epsilon: float | None = None
    delta: float | None = None

    def to_geojson(self) -> dict[str, object]:
        if self.human_reviewed is not True:
            raise PermissionError("Explicit human review is required before export")
        if (
            isinstance(self.minimum_contributors, bool)
            or not isinstance(self.minimum_contributors, Integral)
            or self.minimum_contributors < 3
            or isinstance(self.contributors, bool)
            or not isinstance(self.contributors, Integral)
            or self.contributors < self.minimum_contributors
        ):
            raise ValueError("Candidate does not satisfy its contributor threshold")
        _grid(self.grid_degrees)
        for value in (self.cell_lat, self.cell_lon):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError("Cell indices must be integers")
        south = max(-90.0, self.cell_lat * self.grid_degrees)
        west = max(-180.0, self.cell_lon * self.grid_degrees)
        north = min(90.0, (self.cell_lat + 1) * self.grid_degrees)
        east = min(180.0, (self.cell_lon + 1) * self.grid_degrees)
        if not south < north or not west < east:
            raise ValueError("Cell lies outside coordinate bounds")
        properties: dict[str, object] = {
            "contributing_trips": self.contributors,
            "human_reviewed": True,
            "grid_degrees": self.grid_degrees,
        }
        if self.noisy:
            properties.update(
                {"noisy_count": True, "dp_epsilon": self.epsilon, "dp_delta": self.delta}
            )
        return {
            "type": "Feature",
            "properties": properties,
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[west, south], [east, south], [east, north], [west, north], [west, south]]
                ],
            },
        }


def _grid(value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or not 0.001 <= value <= 1:
        raise ValueError("grid_degrees must be between 0.001 and 1 degree")


def _cell(latitude: float, longitude: float, grid_degrees: float) -> tuple[int, int]:
    # Keep exact upper boundaries inside the final finite cell.
    lat = min(math.floor(latitude / grid_degrees), math.ceil(90 / grid_degrees) - 1)
    lon = min(math.floor(longitude / grid_degrees), math.ceil(180 / grid_degrees) - 1)
    return lat, lon


def aggregate_unmatched_traces(
    results: Iterable[MapMatchResult],
    *,
    minimum_contributors: int = 3,
    grid_degrees: float = 0.001,
    consent_granted: bool,
) -> tuple[AggregateRoadCandidate, ...]:
    """Count distinct consenting trip pseudonyms per cell; suppress small groups.

    Repeat uploads/points from the same pseudonym count once. The caller must
    keep trip IDs stable across retries and verify consent for aggregation.
    Grid cells are discovery areas, not inferred road centerlines or anonymity.
    """
    if consent_granted is not True:
        raise PermissionError("Explicit aggregation consent is required")
    if (
        isinstance(minimum_contributors, bool)
        or not isinstance(minimum_contributors, Integral)
        or minimum_contributors < 3
    ):
        raise ValueError("minimum_contributors must be an integer of at least 3")
    _grid(grid_degrees)
    groups: dict[tuple[int, int], set[str]] = defaultdict(set)
    for result in results:
        if not isinstance(result, MapMatchResult) or not re.fullmatch(
            r"trip_[0-9a-f]{64}", result.trip_id
        ):
            raise ValueError("Aggregation requires validated map-match results")
        for observation in result.observations:
            if observation.is_matched:
                continue
            p = observation.source_point
            groups[_cell(p.latitude, p.longitude, grid_degrees)].add(result.trip_id)
    return tuple(
        AggregateRoadCandidate(lat, lon, grid_degrees, len(ids), minimum_contributors)
        for (lat, lon), ids in sorted(groups.items())
        if len(ids) >= minimum_contributors
    )


def dp_release_threshold(epsilon: float, delta: float, max_cells_per_trip: int) -> int:
    """Smallest noisy count that keeps a single trip's cells hidden with probability 1 - delta.

    With discrete Laplace noise of parameter ``a = exp(-epsilon / k)``, a cell
    whose only contributor is one trip (true count 1) is released with
    probability ``a**(t - 1) / (1 + a)`` at threshold ``t``. A trip touches at
    most ``k`` cells, so ``k * a**(t - 1) / (1 + a) <= delta`` bounds the chance
    that any of its singleton cells appears.
    """
    probability = _noise_probability(epsilon, delta, max_cells_per_trip)
    return _threshold(probability, delta, max_cells_per_trip)


def _threshold(probability: float, delta: float, k: int) -> int:
    # Work in log space so small delta/k cannot underflow. Use the actual
    # sampler probability, including any rounding in its representation.
    log_a = math.log1p(-probability)
    steps = (math.log(delta) + math.log(2 - probability) - math.log(k)) / log_a
    return 1 + max(1, math.ceil(steps))


def _noise_probability(epsilon: float, delta: float, max_cells_per_trip: int) -> float:
    if isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    if isinstance(delta, bool) or not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    if (
        isinstance(max_cells_per_trip, bool)
        or not isinstance(max_cells_per_trip, Integral)
        or max_cells_per_trip < 1
    ):
        raise ValueError("max_cells_per_trip must be a positive integer")
    rate = epsilon / max_cells_per_trip
    probability = -math.expm1(-rate)
    # At either floating-point endpoint the sampler becomes deterministic
    # or loses the geometric tail. Reject before inspecting any trip.
    if probability >= 1.0 or 1.0 - probability == 1.0:
        raise ValueError("epsilon / max_cells_per_trip is outside the supported noise range")
    # Round toward more noise when the representable probability would
    # otherwise imply a larger privacy budget than requested.
    if -math.log1p(-probability) > rate:
        probability = math.nextafter(probability, 0.0)
    return probability


def private_aggregate_unmatched_traces(
    results: Iterable[MapMatchResult],
    *,
    epsilon: float,
    delta: float = 1e-6,
    max_cells_per_trip: int = 5,
    minimum_contributors: int = 3,
    grid_degrees: float = 0.001,
    consent_granted: bool,
    rng: np.random.Generator | None = None,
) -> tuple[AggregateRoadCandidate, ...]:
    """Release unmatched-trace cells with (epsilon, delta) differential privacy.

    The privacy unit is one trip pseudonym: all results sharing a pseudonym
    (segments, retries) are merged first. Each trip contributes to at most
    ``max_cells_per_trip`` cells, chosen uniformly at random when it touches
    more. Each cell count receives two-sided geometric (discrete Laplace) noise
    with scale ``max_cells_per_trip / epsilon``, and only cells whose noisy count
    reaches :func:`dp_release_threshold` (and ``minimum_contributors``) are
    returned, with their noisy count. This threshold does not certify a minimum
    number of actual trips. Unsupported noise parameters raise ValueError
    before any records are read. Repeated releases over the same trips
    compose: two calls spend ``2 * epsilon`` and ``2 * delta``.

    Leave ``rng`` unset in production so noise comes from operating-system
    entropy; pass a seeded generator only in tests. A trip pseudonym is not a
    person, so one person's many trips are protected only per trip. For
    high-assurance deployments, review this mechanism or use a vetted DP library.
    """

    if consent_granted is not True:
        raise PermissionError("Explicit aggregation consent is required")
    probability = _noise_probability(epsilon, delta, max_cells_per_trip)
    if (
        isinstance(minimum_contributors, bool)
        or not isinstance(minimum_contributors, Integral)
        or minimum_contributors < 3
    ):
        raise ValueError("minimum_contributors must be an integer of at least 3")
    _grid(grid_degrees)
    generator = np.random.default_rng() if rng is None else rng
    cells_by_trip: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for result in results:
        if not isinstance(result, MapMatchResult) or not re.fullmatch(
            r"trip_[0-9a-f]{64}", result.trip_id
        ):
            raise ValueError("Aggregation requires validated map-match results")
        for observation in result.observations:
            if not observation.is_matched:
                p = observation.source_point
                cells_by_trip[result.trip_id].add(_cell(p.latitude, p.longitude, grid_degrees))
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for trip in sorted(cells_by_trip):
        cells = sorted(cells_by_trip[trip])
        if len(cells) > max_cells_per_trip:
            chosen = generator.choice(len(cells), size=max_cells_per_trip, replace=False)
            cells = [cells[i] for i in sorted(chosen)]
        for cell in cells:
            counts[cell] += 1
    threshold = max(_threshold(probability, delta, max_cells_per_trip), minimum_contributors)
    released = []
    for (lat, lon), count in sorted(counts.items()):
        noise = int(generator.geometric(probability)) - int(generator.geometric(probability))
        noisy = count + noise
        if noisy >= threshold:
            released.append(
                AggregateRoadCandidate(
                    lat, lon, grid_degrees, noisy, threshold,
                    noisy=True, epsilon=float(epsilon), delta=float(delta),
                )
            )
    return tuple(released)
