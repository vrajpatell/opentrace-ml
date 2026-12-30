"""Audit how much of a trip's distance the observations support.

Every figure stays separate: displayed, planned, raw GPS, cleaned GPS and matched
network distance. Nothing is ever added across a recording gap. Gaps are listed
with their duration and, as a lower bound only, the straight line between their
ends.
"""

from __future__ import annotations

import heapq
import math
import secrets
import statistics
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby, pairwise

from ..geo import haversine_distance_m
from ..hmm_matching import HMMMapMatcher, RoadEdge, RoadNetwork
from ..map_matching import MapMatchObservation
from ..models import GeoPoint
from ..trace import PreparedTrace, PreparedTraceSegments, TraceCleaningConfig, prepare_trace
from ._geometry import LatLon, to_xy
from .contracts import (
    PEDESTRIAN,
    RADIUS_68_OVER_SIGMA,
    SCOOTER,
    Code,
    LocationObservation,
    ProcessingConsent,
    ReasonCode,
    VehicleProfile,
    aware,
    non_negative,
    positive,
)
from .network import RestrictedNetwork


class LegKind(Code):
    TO_PICKUP = "to_pickup"
    WAITING = "waiting"
    DELIVERY = "delivery"
    DETOUR = "detour"
    WALKING = "walking"


@dataclass(frozen=True, slots=True)
class TripLeg:
    """A classified time interval of the trip, supplied by the host application."""

    kind: LegKind
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", LegKind(self.kind))
        if aware(self.end, "end") <= aware(self.start, "start"):
            raise ValueError("A trip leg must end after it starts")


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Cleaning limits. ``jitter_sigmas`` scales the smallest movement that counts."""

    max_gap_s: float = 20.0
    max_accuracy_m: float = 40.0
    max_speed_m_s: float = 30.0
    min_step_m: float = 6.0
    jitter_sigmas: float = 2.5

    def __post_init__(self) -> None:
        for name in ("max_gap_s", "max_accuracy_m", "max_speed_m_s", "min_step_m"):
            positive(getattr(self, name), name)
        non_negative(self.jitter_sigmas, "jitter_sigmas")


@dataclass(frozen=True, slots=True)
class MissingInterval:
    """Time without usable fixes. ``displacement_m`` is not travelled distance."""

    start: datetime
    end: datetime
    displacement_m: float | None

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()


@dataclass(frozen=True, slots=True)
class LegDistance:
    """Distance of one leg.

    ``matched_m`` covers only the ``matched_s`` seconds that could be placed on the
    network, and is ``None`` if there were none. ``uncertainty_m`` includes not
    knowing where the rider was when the leg began or ended.
    """

    kind: LegKind
    duration_s: float
    observed_s: float
    cleaned_m: float
    matched_m: float | None
    matched_s: float
    uncertainty_m: float


@dataclass(frozen=True, slots=True)
class TravelledPortion:
    """A travelled stretch of a directed edge.

    ``inferred`` marks a whole short edge that must connect two consecutive fixes
    but has no fix of its own.
    """

    edge_id: str
    start_m: float
    end_m: float
    inferred: bool = False

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


@dataclass(frozen=True, slots=True)
class DistanceAudit:
    """Separate distance figures in metres; ``None`` means not supplied or unknown.

    ``raw_gps_m`` joins every received fix, including jumps, and only shows how
    much cleaning changed. ``cleaned_m`` is the distance the fixes support.
    ``matched_m`` follows directed road edges and includes ``matched_inferred_m``. It
    leaves out travel off the network, so compare ``matched_s`` with ``observed_s``.
    ``uncertainty_m`` describes measurement noise, not missing intervals.
    """

    displayed_m: float | None
    planned_m: float | None
    rerouted_m: tuple[float, ...]
    raw_gps_m: float
    cleaned_m: float
    matched_m: float | None
    matched_inferred_m: float | None
    matched_s: float
    uncertainty_m: float
    duration_s: float
    observed_s: float
    unclassified_s: float
    legs: tuple[LegDistance, ...]
    missing: tuple[MissingInterval, ...]
    portions: tuple[TravelledPortion, ...]
    duplicates_removed: int
    conflicting_removed: int
    inaccurate_removed: int
    implausible_removed: int
    reasons: tuple[ReasonCode, ...]

    @property
    def coverage(self) -> float:
        """Share of the trip's duration spanned by usable fixes."""
        return self.observed_s / self.duration_s


@dataclass(frozen=True, slots=True)
class ObservedInterval:
    """Seconds from the trip start; ``displacement_m`` is not travelled distance."""

    start_s: float
    end_s: float
    displacement_m: float | None


@dataclass(frozen=True, slots=True)
class ObservedDistance:
    observed_m: float
    observed_s: float
    coverage: float
    missing: tuple[ObservedInterval, ...]


def measure_observed_distance(
    points: Sequence[GeoPoint], *, duration_s: float, max_gap_s: float
) -> ObservedDistance:
    """Sum distance inside uninterrupted stretches; the rule Go implements too.

    Fixes at most ``max_gap_s`` apart form a stretch, and nothing is added between
    stretches. Unlike :func:`audit_distance` it neither cleans nor matches fixes, so
    pass clean ones, strictly ordered and timed from the trip start.
    """
    positive(duration_s, "duration_s")
    positive(max_gap_s, "max_gap_s")
    if any(a.timestamp_seconds >= b.timestamp_seconds for a, b in pairwise(points)) or (
        points and points[-1].timestamp_seconds > duration_s
    ):
        raise ValueError("Fixes must be strictly ordered within the trip")
    stretches: list[list[GeoPoint]] = []
    for point in points:
        if stretches and point.timestamp_seconds - stretches[-1][-1].timestamp_seconds <= max_gap_s:
            stretches[-1].append(point)
        else:
            stretches.append([point])
    # A lone fix spans no time, so it neither adds coverage nor splits a gap.
    stretches = [s for s in stretches if len(s) > 1]
    distance = sum(haversine_distance_m(a, b) for s in stretches for a, b in pairwise(s))
    observed = sum(s[-1].timestamp_seconds - s[0].timestamp_seconds for s in stretches)
    missing = []
    last: GeoPoint | None = None
    for stretch in [*stretches, None]:
        begin = 0.0 if last is None else last.timestamp_seconds
        end = duration_s if stretch is None else stretch[0].timestamp_seconds
        if end - begin > max_gap_s or not stretches:
            gap = None
            if last is not None and stretch is not None:
                gap = haversine_distance_m(last, stretch[0])
            missing.append(ObservedInterval(begin, end, gap))
        if stretch is not None:
            last = stretch[-1]
    return ObservedDistance(distance, observed, observed / duration_s, tuple(missing))


def metres_to_km(metres: float) -> float:
    return non_negative(metres, "metres") / 1000


@dataclass(frozen=True, slots=True)
class _Fix:
    seconds: float
    point: GeoPoint
    accuracy_m: float


def _usable(
    observations: Iterable[LocationObservation],
    start: datetime,
    end: datetime,
    config: AuditConfig,
) -> tuple[list[_Fix], float, int, int, int]:
    """Order fixes by measurement time and settle duplicates; also the raw distance."""
    by_time: dict[float, list[LocationObservation]] = {}
    for item in observations:
        if not isinstance(item, LocationObservation):
            raise TypeError("observations must contain LocationObservation items")
        if start <= item.observed_at <= end:
            seconds = round((item.observed_at - start).total_seconds(), 3)
            by_time.setdefault(seconds, []).append(item)
    fixes, duplicates, conflicts = [], 0, 0
    for seconds in sorted(by_time):
        group = by_time[seconds]
        places = {(i.latitude, i.longitude) for i in group}
        duplicates += len(group) - len(places)
        conflicts += len(places) - 1
        best = min(group, key=lambda i: (i.accuracy_m, i.latitude, i.longitude))
        fixes.append(_Fix(seconds, best.geo_point(seconds), best.accuracy_m))
    raw = sum(haversine_distance_m(a.point, b.point) for a, b in pairwise(fixes))
    accurate = [f for f in fixes if f.accuracy_m <= config.max_accuracy_m]
    return accurate, raw, duplicates, conflicts, len(fixes) - len(accurate)


def _segments(fixes: list[_Fix], config: AuditConfig) -> tuple[list[PreparedTrace], int]:
    """Clean and split with :func:`prepare_trace`; points keep trip-relative times."""

    def speed(a: _Fix, b: _Fix) -> float:
        return haversine_distance_m(a.point, b.point) / (b.seconds - a.seconds)

    removed = 0
    # prepare_trace trusts its first point, so drop a leading jump beforehand.
    while (
        len(fixes) >= 3
        and speed(fixes[0], fixes[1]) > config.max_speed_m_s
        and speed(fixes[1], fixes[2]) <= config.max_speed_m_s
    ):
        fixes = fixes[1:]
        removed += 1
    if len(fixes) < 2:
        return [], removed
    try:
        prepared = prepare_trace(
            [f.point for f in fixes],
            trip_id="distance-audit",
            # The pseudonym is never returned, so a throwaway key is enough.
            secret_key=secrets.token_bytes(32),
            consent_granted=True,
            config=TraceCleaningConfig(
                max_speed_m_s=config.max_speed_m_s, max_gap_seconds=config.max_gap_s
            ),
        )
    except ValueError:
        return [], removed
    assert isinstance(prepared, PreparedTraceSegments)
    removed += prepared.report.cleaning.speed_outliers_removed
    first = fixes[0].seconds
    segments = []
    for segment, offset in zip(prepared.segments, prepared.start_offsets_seconds):
        points = tuple(
            GeoPoint(p.latitude, p.longitude, round(first + offset + p.timestamp_seconds, 3))
            for p in segment.points
        )
        segments.append(PreparedTrace(segment.trip_id, points, segment.report))
    return segments, removed


class _LegTotals:
    def __init__(self, leg: TripLeg | None, start: datetime) -> None:
        self.leg = leg
        self.start = (leg.start - start).total_seconds() if leg else 0.0
        self.end = (leg.end - start).total_seconds() if leg else 0.0
        self.observed = self.cleaned = self.variance = 0.0
        self.matched = self.matched_s = 0.0
        #: Doubt about the split between legs; it cancels out in the trip total.
        self.shared = 0.0


class _Legs:
    """Assigns times, and movement that spans a boundary, to the supplied legs."""

    def __init__(self, legs: Sequence[TripLeg], start: datetime) -> None:
        self.items = [_LegTotals(leg, start) for leg in legs]
        self.other = _LegTotals(None, start)
        self.cuts = sorted({t for item in self.items for t in (item.start, item.end)})

    def at(self, seconds: float) -> _LegTotals:
        for item in self.items:
            if item.start <= seconds <= item.end:
                return item
        return self.other

    def spans(self, begin: float, end: float) -> list[tuple[_LegTotals, float, float]]:
        """The legs between two times, each with its part of the interval."""
        times = [begin, *(t for t in self.cuts if begin < t < end), end]
        return [(self.at((a + b) / 2), a, b) for a, b in pairwise(times)]

    def shares(
        self, points: Sequence[GeoPoint], first: int, last: int
    ) -> list[tuple[_LegTotals, float]]:
        """Split the move between two fixes by where the rider was at each boundary.

        Elapsed time would be wrong: after a long wait it would give the wait most of
        the first metres ridden. The position at a boundary is interpolated between
        the two fixes around it, only to divide a distance that was observed.
        """
        a, b = points[first], points[last]
        spans = self.spans(a.timestamp_seconds, b.timestamp_seconds)
        if len(spans) == 1:
            return [(spans[0][0], 1.0)]
        origin = (a.latitude, a.longitude)
        east, north = to_xy((b.latitude, b.longitude), origin)
        length = east**2 + north**2
        shares, done = [], 0.0
        for item, _, until in spans[:-1]:
            reached = done
            if length > 0:
                x, y = to_xy(_position(points, first, last, until), origin)
                reached = min(1.0, max(done, (x * east + y * north) / length))
            shares.append((item, reached - done))
            done = reached
        return [*shares, (spans[-1][0], 1 - done)]


def _around(points: Sequence[GeoPoint], first: int, last: int, seconds: float) -> int:
    """Index of the last fix in ``[first, last)`` at or before ``seconds``."""
    times = [p.timestamp_seconds for p in points[first:last]]
    return first + bisect_right(times, seconds) - 1


def _position(points: Sequence[GeoPoint], first: int, last: int, seconds: float) -> LatLon:
    index = _around(points, first, last, seconds)
    a, b = points[index], points[index + 1]
    ratio = (seconds - a.timestamp_seconds) / (b.timestamp_seconds - a.timestamp_seconds)
    return (
        a.latitude + ratio * (b.latitude - a.latitude),
        a.longitude + ratio * (b.longitude - a.longitude),
    )


def audit_distance(
    observations: Iterable[LocationObservation],
    *,
    trip_start: datetime,
    trip_end: datetime,
    consent: ProcessingConsent,
    legs: Sequence[TripLeg] = (),
    displayed_m: float | None = None,
    planned_m: float | None = None,
    rerouted_m: Sequence[float] = (),
    network: RestrictedNetwork | None = None,
    profile: VehicleProfile = SCOOTER,
    config: AuditConfig | None = None,
) -> DistanceAudit:
    """Audit one finished trip from its fixes.

    ``displayed_m``, ``planned_m`` and ``rerouted_m`` are figures the host already
    has; they are carried through, never mixed with observations. With ``network``,
    fixes are also map-matched per uninterrupted segment. Late uploads are fine:
    fixes are ordered by measurement time.
    """
    consent.require("distance_audit")
    config = config or AuditConfig()
    if aware(trip_end, "trip_end") <= aware(trip_start, "trip_start"):
        raise ValueError("trip_end must be after trip_start")
    for name, value in (("displayed_m", displayed_m), ("planned_m", planned_m)):
        if value is not None:
            non_negative(value, name)
    rerouted = tuple(non_negative(v, "rerouted_m") for v in rerouted_m)
    ordered = sorted(legs, key=lambda leg: leg.start)
    if any(a.end > b.start for a, b in pairwise(ordered)):
        raise ValueError("Trip legs cannot overlap")
    if ordered and (ordered[0].start < trip_start or ordered[-1].end > trip_end):
        raise ValueError("Trip legs must lie within the trip")
    duration = (trip_end - trip_start).total_seconds()

    fixes, raw, duplicates, conflicts, inaccurate = _usable(
        observations, trip_start, trip_end, config
    )
    segments, implausible = _segments(fixes, config)
    accuracy = {f.seconds: f.accuracy_m for f in fixes}
    split = _Legs(ordered, trip_start)
    totals, other = split.items, split.other

    observed = 0.0
    for segment in segments:
        begin, finish = segment.points[0].timestamp_seconds, segment.points[-1].timestamp_seconds
        observed += finish - begin
        for item in totals:
            item.observed += max(0.0, min(finish, item.end) - max(begin, item.start))
        _add_cleaned(segment.points, accuracy, split, config)
    other.observed = observed - sum(item.observed for item in totals)

    portions: list[TravelledPortion] = []
    if network is not None and segments:
        noise = statistics.median(accuracy.values()) / RADIUS_68_OVER_SIGMA
        portions = _match(segments, network, profile, noise, split)

    missing = _missing(segments, trip_start, trip_end, config)
    reasons = []
    if not segments:
        reasons.append(ReasonCode.NO_OBSERVATIONS)
    if missing:
        reasons.append(ReasonCode.MISSING_INTERVALS)
    unclassified = duration - sum(item.end - item.start for item in totals)
    if unclassified > 1e-6:
        reasons.append(ReasonCode.LEG_UNCLASSIFIED)
    everything = [*totals, other]
    matched_s = sum(i.matched_s for i in everything)
    if network is not None and observed - matched_s > 1e-6:
        reasons.append(ReasonCode.MATCHING_INCOMPLETE)
    return DistanceAudit(
        displayed_m=displayed_m,
        planned_m=planned_m,
        rerouted_m=rerouted,
        raw_gps_m=raw,
        cleaned_m=sum(i.cleaned for i in everything),
        matched_m=sum(i.matched for i in everything) if matched_s else None,
        matched_inferred_m=sum(p.length_m for p in portions if p.inferred) if matched_s else None,
        matched_s=matched_s,
        uncertainty_m=math.sqrt(sum(i.variance for i in everything)),
        duration_s=duration,
        observed_s=observed,
        unclassified_s=max(0.0, unclassified),
        legs=tuple(
            LegDistance(
                i.leg.kind, i.end - i.start, i.observed, i.cleaned,
                i.matched if i.matched_s else None, i.matched_s,
                math.sqrt(i.variance + i.shared),
            )
            for i in totals
            if i.leg is not None
        ),
        missing=tuple(missing),
        portions=_merge(portions),
        duplicates_removed=duplicates,
        conflicting_removed=conflicts,
        inaccurate_removed=inaccurate,
        implausible_removed=implausible,
        reasons=tuple(reasons),
    )


def _jitter(points: Sequence[GeoPoint]) -> float:
    """Per-axis noise seen in the fixes, from how far each lies off its neighbours' line.

    The median ignores the few fixes at corners. Fewer than five give no estimate,
    and zero means no correction.
    """
    residuals = []
    for before, here, after in zip(points, points[1:], points[2:]):
        span = after.timestamp_seconds - before.timestamp_seconds
        ratio = (here.timestamp_seconds - before.timestamp_seconds) / span
        origin = (before.latitude, before.longitude)
        east, north = to_xy((after.latitude, after.longitude), origin)
        x, y = to_xy((here.latitude, here.longitude), origin)
        residual = math.hypot(x - ratio * east, y - ratio * north)
        residuals.append(residual / math.sqrt(1 + ratio**2 + (1 - ratio) ** 2))
    if len(residuals) < 5:
        return 0.0
    # The median length of a two-dimensional Gaussian is sigma * sqrt(2 ln 2).
    return statistics.median(residuals) / math.sqrt(2 * math.log(2))


def _add_cleaned(
    points: Sequence[GeoPoint],
    accuracy: Mapping[float, float],
    split: _Legs,
    config: AuditConfig,
) -> None:
    """Sum steps larger than GPS noise, measured from the last counted position.

    A step counts once two fixes in a row lie beyond the noise threshold, so one
    stray fix at a standstill adds nothing. Noise across the direction of travel
    lengthens each step by about ``variance / (2 * step)``; that is removed, using
    the jitter measured in the fixes. Reported accuracy is only an upper limit: a
    receiver that smooths its output would otherwise lose real distance.

    The uncertainty propagates position noise through the summed length, then adds
    how much a straight step may cut a corner and any movement too small to count.
    A leg that starts or ends between two fixes also carries doubt about how much of
    that movement was its own: up to the whole step, taken as evenly likely.
    """
    for cut in split.cuts:
        if points[0].timestamp_seconds < cut < points[-1].timestamp_seconds:
            index = _around(points, 0, len(points) - 1, cut)
            before, after = points[index], points[index + 1]
            if before.timestamp_seconds < cut:
                doubt = haversine_distance_m(before, after) ** 2 / 12
                sides = split.spans(before.timestamp_seconds, after.timestamp_seconds)
                for item in {id(s[0]): s[0] for s in sides}.values():
                    item.shared += doubt

    def per_axis(point: GeoPoint) -> float:
        return accuracy[point.timestamp_seconds] / RADIUS_68_OVER_SIGMA

    def beyond(anchor: GeoPoint, point: GeoPoint) -> float:
        """Distance from the anchor if it exceeds noise, else zero."""
        step = haversine_distance_m(anchor, point)
        noise = config.jitter_sigmas * math.hypot(per_axis(anchor), per_axis(point))
        return step if step > max(config.min_step_m, noise) else 0.0

    jitter = _jitter(points)
    anchor, start = points[0], 0
    ahead = dict(pairwise(range(len(points))))
    for item, group in groupby(
        range(1, len(points)), key=lambda i: split.at(points[i].timestamp_seconds)
    ):
        variance, corner = 0.0, 0.0
        heading: tuple[float, float] = (0.0, 0.0)
        last = anchor
        for index in group:
            last = point = points[index]
            step = beyond(anchor, point)
            following = ahead.get(index)
            if not step or (following is not None and not beyond(anchor, points[following])):
                continue
            sigma = math.hypot(
                min(jitter, per_axis(anchor)), min(jitter, per_axis(point))
            )
            for owner, share in split.shares(points, start, index):
                owner.cleaned += share * (step - sigma**2 / (2 * step))
            east, north = to_xy(
                (point.latitude, point.longitude), (anchor.latitude, anchor.longitude)
            )
            turned = (east / step - heading[0]) ** 2 + (north / step - heading[1]) ** 2
            variance += per_axis(anchor) ** 2 * turned
            if heading != (0.0, 0.0):
                corner += 0.1 * step * turned
            heading = (east / step, north / step)
            anchor, start = point, index
        variance += per_axis(last) ** 2 + haversine_distance_m(anchor, last) ** 2
        item.variance += variance + corner**2


def _merge(portions: Sequence[TravelledPortion]) -> tuple[TravelledPortion, ...]:
    """Join stretches that continue on the same edge; separate laps stay separate."""
    merged: list[TravelledPortion] = []
    for item in portions:
        last = merged[-1] if merged else None
        if (
            last is not None
            and (last.edge_id, last.inferred) == (item.edge_id, item.inferred)
            and last.end_m == item.start_m
        ):
            merged[-1] = TravelledPortion(item.edge_id, last.start_m, item.end_m, item.inferred)
        else:
            merged.append(item)
    return tuple(merged)


def _missing(
    segments: Sequence[PreparedTrace], start: datetime, end: datetime, config: AuditConfig
) -> list[MissingInterval]:
    duration = (end - start).total_seconds()
    if not segments:
        return [MissingInterval(start, end, None)]
    edges: list[tuple[float, float, float | None]] = [
        (0.0, segments[0].points[0].timestamp_seconds, None)
    ]
    for left, right in pairwise(segments):
        a, b = left.points[-1], right.points[0]
        edges.append((a.timestamp_seconds, b.timestamp_seconds, haversine_distance_m(a, b)))
    edges.append((segments[-1].points[-1].timestamp_seconds, duration, None))
    return [
        MissingInterval(start + timedelta(seconds=a), start + timedelta(seconds=b), gap)
        for a, b, gap in edges
        if b - a > config.max_gap_s
    ]


def _match(
    segments: Sequence[PreparedTrace],
    network: RestrictedNetwork,
    profile: VehicleProfile,
    noise_m: float,
    split: _Legs,
) -> list[TravelledPortion]:
    """Map-match riding and walking stretches and total their edge portions."""
    sigma = min(15.0, max(3.0, noise_m))
    matchers: dict[bool, HMMMapMatcher | None] = {}

    def matcher_for(on_foot: bool) -> HMMMapMatcher | None:
        """Built when first needed; ``None`` if this mode has no edge at all."""
        if on_foot not in matchers:
            mode = PEDESTRIAN if on_foot else profile
            matchers[on_foot] = (
                HMMMapMatcher(network.matching_network(mode), sigma_m=sigma, beta_m=5.0)
                if network.matchable_edges(mode) else None
            )
        return matchers[on_foot]

    def walking(point: GeoPoint) -> bool:
        leg = split.at(point.timestamp_seconds).leg
        return leg is not None and leg.kind is LegKind.WALKING

    portions = []
    for segment in segments:
        previous: GeoPoint | None = None
        for on_foot, group in groupby(segment.points, key=walking):
            points = tuple(group)
            joined = points if previous is None else (previous, *points)
            previous = points[-1]
            if len(joined) < 2:
                continue
            matcher = matcher_for(on_foot)
            if matcher is None:
                continue
            kept = _thin(joined, 2 * sigma)
            index = {p.timestamp_seconds: i for i, p in enumerate(joined)}
            result = matcher.match(PreparedTrace(segment.trip_id, kept, segment.report))
            for begin, end, steps in _travelled(result.observations, matcher.network, sigma):
                portions.extend(steps)
                length = sum(p.length_m for p in steps)
                for item, share in split.shares(joined, index[begin], index[end]):
                    item.matched += share * length
                for item, a, b in split.spans(begin, end):
                    item.matched_s += b - a
    return portions


def _thin(points: tuple[GeoPoint, ...], spacing_m: float) -> tuple[GeoPoint, ...]:
    """Drop fixes closer than ``spacing_m`` to the last kept one, but keep both ends.

    Newson and Krumm recommend this: moves smaller than the noise mislead the HMM.
    """
    kept = [points[0]]
    for point in points[1:-1]:
        if haversine_distance_m(kept[-1], point) >= spacing_m:
            kept.append(point)
    return (*kept, points[-1])


def _travelled(
    observations: Sequence[MapMatchObservation], network: RoadNetwork, sigma_m: float
) -> Iterator[tuple[float, float, list[TravelledPortion]]]:
    """Turn matched points into directed edge portions, partial at both ends.

    Yields the start, end and portions of each interval the network explains, with no
    portions while standing still. Intervals it cannot explain are left out.
    A second lap adds its edges again. Small backward moves on an edge are noise:
    progress counts only past the furthest point reached.
    """
    edges = {edge.edge_id: edge for edge in network.edges}
    outgoing: dict[str, list[RoadEdge]] = {}
    for edge in network.edges:
        outgoing.setdefault(edge.start_node, []).append(edge)
    current: tuple[str, float] | None = None
    last_point: GeoPoint | None = None
    for item in observations:
        if item.matched_point is None or item.edge_id is None:
            current = None
            continue
        offset = next(
            c.offset_m
            for c in network.candidates(item.matched_point, 5.0, len(network.edges))
            if c.edge.edge_id == item.edge_id
        )
        seconds = item.source_point.timestamp_seconds
        if current is None or last_point is None:
            current = (item.edge_id, offset)
        elif current[0] == item.edge_id:
            if offset < current[1] - 4 * sigma_m:
                # Too far back to be noise and not a mapped loop: start afresh.
                current = (item.edge_id, offset)
            else:
                ahead = [TravelledPortion(item.edge_id, current[1], offset)]
                moved_on = offset > current[1]
                yield last_point.timestamp_seconds, seconds, ahead if moved_on else []
                current = (item.edge_id, max(offset, current[1]))
        else:
            left, right = edges[current[0]], edges[item.edge_id]
            head = left.length_m - current[1]
            moved = haversine_distance_m(last_point, item.source_point)
            limit = 1.5 * moved + 4 * sigma_m
            between = _connect(outgoing, left.end_node, right.start_node, limit - head - offset)
            if between is not None:
                steps = [
                    TravelledPortion(left.edge_id, current[1], left.length_m),
                    *(TravelledPortion(e.edge_id, 0.0, e.length_m, True) for e in between),
                    TravelledPortion(right.edge_id, 0.0, offset),
                ]
                yield (
                    last_point.timestamp_seconds, seconds,
                    [step for step in steps if step.length_m > 0],
                )
            current = (item.edge_id, offset)
        last_point = item.source_point


def _connect(
    outgoing: Mapping[str, Sequence[RoadEdge]], source: str, target: str, limit_m: float
) -> list[RoadEdge] | None:
    """Shortest edge sequence between nodes within ``limit_m``, or ``None``."""
    if limit_m < 0:
        return None
    if source == target:
        return []
    # Edge IDs before the edges themselves keep heap comparisons on strings.
    queue: list[tuple[float, str, tuple[str, ...]]] = [(0.0, source, ())]
    edges: dict[str, RoadEdge] = {}
    done: set[str] = set()
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node == target:
            return [edges[edge_id] for edge_id in path]
        if node in done:
            continue
        done.add(node)
        for edge in outgoing.get(node, ()):
            edges[edge.edge_id] = edge
            if cost + edge.length_m <= limit_m:
                heapq.heappush(queue, (cost + edge.length_m, edge.end_node, (*path, edge.edge_id)))
    return None
