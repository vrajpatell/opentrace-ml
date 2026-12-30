"""Clean a recorded trace: smoothing, outlier handling and map matching.

:class:`~opentrace_ml.lastmile.LiveTracker` answers "where is the rider now" and may
only look back. A finished trace can also look ahead, so :func:`smooth` runs a
Kalman filter forwards and a smoother backwards. It never fills gaps: long silences
split the trace.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ..hmm_matching import HMMMapMatcher
from ..lastmile._geometry import LatLon, distance_m, from_xy, to_xy
from ..lastmile.contracts import (
    RADIUS_68_OVER_SIGMA,
    LocationObservation,
    ProcessingConsent,
    VehicleProfile,
)
from ..lastmile.network import Barrier, RestrictedNetwork
from ..models import GeoPoint
from ..trace import PreparedTrace, prepare_trace
from .regions import GeoBox

METHODS = ("raw", "kalman", "adaptive")


@dataclass(frozen=True, slots=True)
class SmoothingConfig:
    """``acceleration_m_s2`` is the usual change of a scooter's speed, 1 sigma."""

    acceleration_m_s2: float = 1.0
    max_gap_s: float = 30.0
    #: Fixes further than this many sigmas from the prediction lose weight.
    robust_sigmas: float = 2.0
    #: Errors of consecutive fixes are related; inflating them avoids false trust.
    correlation_inflation: float = 1.5
    max_accuracy_m: float = 150.0


@dataclass(frozen=True, slots=True)
class SmoothedPoint:
    """``index`` refers to the input fix. ``uncertainty_m`` is a 68 % radius."""

    index: int
    latitude: float
    longitude: float
    uncertainty_m: float
    weight: float
    segment: int


def _runs(fixes: Sequence[LocationObservation], config: SmoothingConfig) -> list[list[int]]:
    """Indices of usable fixes in time order, split at long silences."""
    usable = [i for i, f in enumerate(fixes) if f.accuracy_m <= config.max_accuracy_m]
    usable.sort(key=lambda i: (fixes[i].observed_at, i))
    runs: list[list[int]] = []
    for i in usable:
        if runs:
            step = (fixes[i].observed_at - fixes[runs[-1][-1]].observed_at).total_seconds()
            if step <= 0:
                continue  # Same instant twice: keep the first.
            if step <= config.max_gap_s:
                runs[-1].append(i)
                continue
        runs.append([i])
    return runs


def smooth(
    fixes: Sequence[LocationObservation], *, method: str = "adaptive",
    config: SmoothingConfig | None = None,
) -> list[SmoothedPoint]:
    """Smooth a finished trace.

    ``kalman`` trusts the stated accuracy. ``adaptive`` also learns from the trace how
    far that accuracy can be trusted, and gives sudden jumps less weight.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    config = config or SmoothingConfig()
    points: list[SmoothedPoint] = []
    for segment, run in enumerate(_runs(fixes, config)):
        if method == "raw":
            points += [
                SmoothedPoint(i, fixes[i].latitude, fixes[i].longitude, fixes[i].accuracy_m, 1.0,
                              segment)
                for i in run
            ]
            continue
        points += _smooth_run(fixes, run, segment, method == "adaptive", config)
    return points


def _smooth_run(
    fixes: Sequence[LocationObservation], run: Sequence[int], segment: int, adaptive: bool,
    config: SmoothingConfig,
) -> list[SmoothedPoint]:
    origin = (fixes[run[0]].latitude, fixes[run[0]].longitude)
    measured = np.array([to_xy((fixes[i].latitude, fixes[i].longitude), origin) for i in run])
    seconds = np.array([
        (fixes[i].observed_at - fixes[run[0]].observed_at).total_seconds() for i in run
    ])
    stated = np.array([max(1.0, fixes[i].accuracy_m / RADIUS_68_OVER_SIGMA) for i in run])
    weights: np.ndarray = np.ones(len(run))
    scale = config.correlation_inflation if adaptive else 1.0
    states, spreads = _forward_backward(measured, seconds, stated * scale, config)
    if adaptive and len(run) >= 5:
        for _ in range(4):
            misses = np.linalg.norm(measured - states[:, :2], axis=1) / stated
            # The median ignores jumps; a Rayleigh median is 1.18 sigma.
            scale = min(6.0, max(0.5, float(np.median(misses)) / 1.18)) * (
                config.correlation_inflation
            )
            ratio = misses / scale / config.robust_sigmas
            weights = np.where(ratio <= 1, 1.0, 1 / np.maximum(ratio, 1.0) ** 2)
            spread = stated * scale / np.sqrt(np.maximum(weights, 1e-4))
            states, spreads = _forward_backward(measured, seconds, spread, config)
    found = []
    for k, i in enumerate(run):
        latitude, longitude = from_xy(float(states[k, 0]), float(states[k, 1]), origin)
        found.append(
            SmoothedPoint(i, latitude, longitude, float(spreads[k]) * RADIUS_68_OVER_SIGMA,
                          float(weights[k]), segment)
        )
    return found


def _forward_backward(
    measured: np.ndarray, seconds: np.ndarray, sigma: np.ndarray, config: SmoothingConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-velocity Kalman filter and Rauch-Tung-Striebel smoother."""
    count = len(measured)
    # Both axes share one 2x2 covariance because the noise is the same on each.
    means = np.zeros((count, 2, 2))  # [step, (position, velocity), axis]
    covs = np.zeros((count, 2, 2))
    predicted_means, predicted_covs = np.zeros_like(means), np.zeros_like(covs)
    steps = np.zeros((count, 2, 2))
    mean = np.array([measured[0], [0.0, 0.0]])
    cov = np.diag([sigma[0] ** 2, 15.0**2])
    means[0], covs[0] = mean, cov
    variance = config.acceleration_m_s2**2
    for k in range(1, count):
        dt = float(seconds[k] - seconds[k - 1])
        move = np.array([[1.0, dt], [0.0, 1.0]])
        # White acceleration noise with a one-second correlation.
        noise = variance * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        mean, cov = move @ mean, move @ cov @ move.T + noise
        steps[k], predicted_means[k], predicted_covs[k] = move, mean, cov
        gain = cov[:, 0] / (cov[0, 0] + sigma[k] ** 2)
        mean = mean + np.outer(gain, measured[k] - mean[0])
        cov = cov - np.outer(gain, cov[0])
        means[k], covs[k] = mean, cov
    for k in range(count - 2, -1, -1):
        back = covs[k] @ steps[k + 1].T @ np.linalg.inv(predicted_covs[k + 1])
        means[k] = means[k] + back @ (means[k + 1] - predicted_means[k + 1])
        covs[k] = covs[k] + back @ (covs[k + 1] - predicted_covs[k + 1]) @ back.T
    return means[:, 0, :], np.sqrt(np.maximum(covs[:, 0, 0], 0.0))


def neighbourhood(network: RestrictedNetwork, box: GeoBox) -> RestrictedNetwork | None:
    """The part of a network that touches ``box``, with its rules."""
    kept = [
        e for e in network.edges.values()
        if any(box.contains(*p) for p in e.coordinates)
        or box.intersects(GeoBox(
            min(p[1] for p in e.coordinates), min(p[0] for p in e.coordinates),
            max(p[1] for p in e.coordinates) + 1e-9, max(p[0] for p in e.coordinates) + 1e-9,
        ))
    ]
    if not kept:
        return None
    ids = {e.edge_id for e in kept}
    nodes = {n for e in kept for n in (e.start_node, e.end_node)}
    barriers = []
    for barrier in network.barriers.values():
        inside = tuple(e for e in barrier.edge_ids if e in ids)
        if inside:
            barriers.append(
                Barrier(barrier.barrier_id, inside, schedule=barrier.schedule,
                        standing=barrier.standing, vehicles=barrier.vehicles,
                        provenance=barrier.provenance)
            )
    return RestrictedNetwork(
        kept, [network.rules[e.edge_id] for e in kept], graph_version=network.graph_version,
        provenance=network.provenance,
        restrictions=[r for r in network.restrictions if set(r.path) <= ids],
        barriers=barriers, u_turn_nodes=network.u_turn_nodes & nodes,
        turn_data_complete=network.turn_data_complete,
    )


def box_around(points: Sequence[LatLon], margin_m: float = 250.0) -> GeoBox:
    south, north = min(p[0] for p in points), max(p[0] for p in points)
    west, east = min(p[1] for p in points), max(p[1] for p in points)
    d_lat = margin_m / 111_000
    d_lon = d_lat / max(0.05, math.cos(math.radians((south + north) / 2)))
    return GeoBox(west - d_lon, south - d_lat, east + d_lon, north + d_lat)


@dataclass(frozen=True, slots=True)
class MatchedPoint:
    index: int
    edge_id: str
    latitude: float
    longitude: float
    confidence: float


def match_to_roads(
    network: RestrictedNetwork, fixes: Sequence[LocationObservation],
    points: Sequence[SmoothedPoint], profile: VehicleProfile, *, consent: ProcessingConsent,
    sigma_m: float | None = None,
) -> list[MatchedPoint]:
    """Map-match with the existing HMM matcher on a local part of the network.

    Needs consent for ``trace_processing``. ``confidence`` is the matcher's own.
    """
    consent.require("trace_processing")
    if len(points) < 2 or not network.matchable_edges(profile):
        return []
    if sigma_m is None:
        middle = float(np.median([p.uncertainty_m for p in points])) / RADIUS_68_OVER_SIGMA
        sigma_m = min(20.0, max(4.0, middle * 2))
    matcher = HMMMapMatcher(network.matching_network(profile), sigma_m=sigma_m, beta_m=5.0)
    found = []
    segments = sorted({p.segment for p in points})
    for segment in segments:
        part = [p for p in points if p.segment == segment]
        kept: list[SmoothedPoint] = []
        for p in part:
            # Points closer than the noise only add zig-zags.
            if not kept or distance_m(
                (kept[-1].latitude, kept[-1].longitude), (p.latitude, p.longitude)
            ) >= sigma_m:
                kept.append(p)
        if len(kept) < 2:
            continue
        # A prepared trace counts time from its own first point, so each segment does too.
        start = fixes[kept[0].index].observed_at
        times = {
            (fixes[p.index].observed_at - start).total_seconds(): p.index for p in kept
        }
        prepared = prepare_trace(
            [
                GeoPoint(p.latitude, p.longitude,
                         (fixes[p.index].observed_at - start).total_seconds())
                for p in kept
            ],
            # A fresh key per call: two runs over one trip cannot be linked.
            trip_id=f"segment-{segment}", secret_key=secrets.token_bytes(32),
            consent_granted=True,
        )
        assert isinstance(prepared, PreparedTrace)
        for item in matcher.match(prepared).observations:
            index = times.get(item.source_point.timestamp_seconds)
            if index is not None and item.matched_point is not None and item.edge_id is not None:
                found.append(
                    MatchedPoint(index, item.edge_id, item.matched_point.latitude,
                                 item.matched_point.longitude, item.confidence)
                )
    return found


def path_length(points: Sequence[SmoothedPoint]) -> float:
    """Metres along the smoothed points, never across a gap."""
    return sum(
        distance_m((a.latitude, a.longitude), (b.latitude, b.longitude))
        for a, b in pairwise(points) if a.segment == b.segment
    )
