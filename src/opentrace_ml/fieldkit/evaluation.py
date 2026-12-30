"""Simulated deliveries on any dataset, scored against simple baselines.

Three kinds of evidence are reported apart and never averaged together:

* ``synthetic``: invented map and invented deliveries;
* ``real_map``: open map data with invented deliveries;
* ``field``: consented trips with independent labels. None exist yet, so
  :func:`field_report` says so instead of printing a zero.

The simulator deliberately breaks the pin model's assumptions: stated accuracies are
wrong by a random factor, a few positions are far off, and wrong pins land on nearby
buildings.
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from ..lastmile._geometry import LatLon, distance_m, from_xy, point_in_polygon, polygon_distance_m
from ..lastmile.address import AddressParts
from ..lastmile.contracts import (
    RADIUS_68_OVER_SIGMA,
    SCOOTER,
    LocationObservation,
    ObservationSource,
    ProcessingConsent,
    Purpose,
)
from ..lastmile.distance import audit_distance
from ..lastmile.entrances import EntranceAssessment, rank_entrances
from ..lastmile.geocoding import GeocodeCandidate, ResolutionLevel
from ..lastmile.pins import PinStatus, validate_pin
from ..lastmile.router import EdgePoint, LastMileRouter
from ..lastmile.synthetic import synthetic_fixes
from .arrivals import DoorEstimate, estimate_door
from .dataset import Dataset
from .doors import Destination, destination_entrances, find_destination, street_sides, walk_targets
from .pins import PinModel, check_pin
from .routing import ALGORITHMS, FastRouter
from .traces import (
    METHODS,
    SmoothedPoint,
    box_around,
    match_to_roads,
    neighbourhood,
    path_length,
    smooth,
)
from .trips import TripStore

NOW = datetime(2027, 1, 15, 13, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
RANGES: tuple[tuple[str, float, float], ...] = (
    ("30_100_m", 30, 100), ("100_300_m", 100, 300), ("over_300_m", 300, math.inf),
)
ACCURACY_BANDS: tuple[tuple[str, float, float], ...] = (
    ("5_15_m", 0, 15), ("15_30_m", 15, 30), ("30_80_m", 30, math.inf),
)


# --- Statistics -----------------------------------------------------------------------


def share(hits: int, total: int) -> dict[str, float | int | None]:
    """A proportion with its 95 % Wilson interval; ``None`` without cases."""
    if total == 0:
        return {"value": None, "low": None, "high": None, "cases": 0}
    p, z = hits / total, 1.96
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    reach = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return {
        "value": round(p, 4), "low": round(max(0.0, middle - reach), 4),
        "high": round(min(1.0, middle + reach), 4), "cases": total,
    }


def quantiles(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"median": None, "p95": None, "p99": None, "count": 0}
    middle, high, top = np.percentile(np.asarray(values, dtype=float), [50, 95, 99])
    return {
        "median": round(float(middle), 3), "p95": round(float(high), 3),
        "p99": round(float(top), 3), "count": len(values),
    }


def calibration_error(probabilities: Sequence[float], truth: Sequence[bool]) -> float | None:
    """Mean gap between stated probability and observed share over ten bins."""
    if not probabilities:
        return None
    p, y = np.asarray(probabilities), np.asarray(truth, dtype=float)
    bins = np.minimum((p * 10).astype(int), 9)
    return round(float(sum(
        abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
        for b in range(10) if (bins == b).any()
    )), 4)


# --- Pins -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PinCase:
    """One simulated pin. ``shift_m`` is 0 for a correct pin."""

    destination: Destination
    pin: LocationObservation
    wrong: bool
    shift_m: float
    door: DoorEstimate | None
    #: Spatial block, so nearby destinations never sit in both halves of a split.
    block: str


def _spot_in(ring: Sequence[LatLon], rng: random.Random) -> LatLon:
    south, north = min(p[0] for p in ring), max(p[0] for p in ring)
    west, east = min(p[1] for p in ring), max(p[1] for p in ring)
    for _ in range(60):
        point = (rng.uniform(south, north), rng.uniform(west, east))
        if point_in_polygon(point, ring):
            return point
    return sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring)


def _gap(point: LatLon, destination: Destination) -> float:
    return min(polygon_distance_m(point, ring) for ring in destination.rings)


def _past_arrivals(
    true_door: LatLon, rng: random.Random, count: int
) -> list[tuple[LatLon, float]]:
    """Positions of earlier trips; one in ten was recorded somewhere else."""
    found = []
    for _ in range(count):
        accuracy = rng.uniform(5, 25)
        sigma = accuracy / RADIUS_68_OVER_SIGMA * rng.uniform(0.7, 1.5)
        where = true_door
        if rng.random() < 0.1:
            angle, away = rng.uniform(0, 2 * math.pi), rng.uniform(40, 200)
            where = from_xy(away * math.cos(angle), away * math.sin(angle), true_door)
        found.append((from_xy(rng.gauss(0, sigma), rng.gauss(0, sigma), where), accuracy))
    return found


def simulate_pins(dataset: Dataset, cases: int, seed: int) -> list[PinCase]:
    """Correct and wrong pins for real buildings and compounds of the dataset."""
    rng = random.Random(seed)
    compounds = [c.compound_id for c in dataset.compounds if len(c.building_ids) >= 2]
    ids = dataset.buildings.ids
    found: list[PinCase] = []
    while len(found) < cases:
        if compounds and rng.random() < 0.4:
            destination = find_destination(dataset, rng.choice(compounds))
        else:
            destination = find_destination(dataset, str(ids[rng.randrange(len(ids))]))
        assert destination is not None
        ring = rng.choice(destination.rings)
        spot = _spot_in(ring, rng)
        accuracy = math.exp(rng.uniform(math.log(5), math.log(80)))
        wrong, shift = rng.random() < 0.4, 0.0
        intended = spot
        if wrong:
            wanted = math.exp(rng.uniform(math.log(30), math.log(2000)))
            angle = rng.uniform(0, 2 * math.pi)
            intended = from_xy(wanted * math.cos(angle), wanted * math.sin(angle), spot)
            # People drop pins on things: use the building there, if there is one.
            near = dataset.buildings.within(*intended, 25.0)
            if near and rng.random() < 0.7:
                intended = near[0][0].centre
            shift = _gap(intended, destination)
            if shift < 30 or not dataset.box.contains(*intended):
                continue
        sigma = accuracy / RADIUS_68_OVER_SIGMA * math.exp(rng.gauss(0, 0.3))
        if rng.random() < 0.02:
            sigma *= 4
        point = from_xy(rng.gauss(0, sigma), rng.gauss(0, sigma), intended)
        if not dataset.box.contains(*point):
            continue
        door = None
        if rng.random() < 0.5:
            sides = street_sides(dataset, destination, SCOOTER)
            if sides:
                true_door = (sides[0].latitude, sides[0].longitude)
                door = estimate_door(_past_arrivals(true_door, rng, rng.randint(3, 12)))
        centre = destination.centre
        found.append(
            PinCase(
                destination,
                LocationObservation(*point, accuracy, NOW, ObservationSource.CUSTOMER_PIN),
                wrong, shift, door, f"{math.floor(centre[0] / 0.01)}_{math.floor(centre[1] / 0.01)}",
            )
        )
    return found


def core_flag(case: PinCase) -> PinStatus:
    """The existing fixed-margin check of :mod:`opentrace_ml.lastmile`."""
    rings, centre = case.destination.rings, case.destination.centre
    radius = max(distance_m(centre, p) for ring in rings for p in ring)
    place = GeocodeCandidate(
        "place", ResolutionLevel.SOCIETY, *centre, radius, 0.9, ("society",), "simulated", NOW,
        footprint=rings[0] if len(rings) == 1 else None,
    )
    return validate_pin(case.pin, AddressParts("", society="Place"), [place], now=NOW).status


def pin_scores(
    cases: Sequence[PinCase], flagged: Sequence[bool], decided: Sequence[bool] | None = None
) -> dict[str, object]:
    """Recall by displacement and accuracy, false positives, and coverage.

    ``flagged`` says for whom the customer would be asked to check the pin.
    """
    decided = [True] * len(cases) if decided is None else decided
    wrong = [i for i, c in enumerate(cases) if c.wrong]
    right = [i for i, c in enumerate(cases) if not c.wrong]
    hits = sum(flagged[i] for i in wrong)
    false = sum(flagged[i] for i in right)
    precision = hits / (hits + false) if hits + false else None
    recall = hits / len(wrong) if wrong else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    result: dict[str, object] = {
        "recall": share(hits, len(wrong)),
        "false_positive_rate": share(false, len(right)),
        "precision": share(hits, hits + false),
        "f1": None if f1 is None else round(f1, 4),
        "decision_coverage": share(sum(decided), len(cases)),
    }
    for name, low, high in RANGES:
        part = [i for i in wrong if low <= cases[i].shift_m < high]
        result[f"recall_{name}"] = share(sum(flagged[i] for i in part), len(part))
        for band, least, most in ACCURACY_BANDS:
            inner = [i for i in part if least <= cases[i].pin.accuracy_m < most]
            result[f"recall_{name}_accuracy_{band}"] = share(
                sum(flagged[i] for i in inner), len(inner)
            )
    return result


def _check(dataset: Dataset, case: PinCase, with_door: bool, model: PinModel | None = None):
    return check_pin(
        dataset, case.pin, case.destination, door=case.door if with_door else None, model=model
    )


def _verdict_scores(cases: Sequence[PinCase], verdicts: Sequence[PinStatus]) -> dict[str, object]:
    """Two readings: every pin somebody is asked about, and only firm mismatches."""
    decided = [v in (PinStatus.LIKELY_MISMATCH, PinStatus.CONSISTENT) for v in verdicts]
    return {
        "asks_customer": pin_scores(cases, [v is not PinStatus.CONSISTENT for v in verdicts]),
        "firm_mismatch": pin_scores(
            cases, [v is PinStatus.LIKELY_MISMATCH for v in verdicts], decided
        ),
    }


def pins_suite(dataset: Dataset, cases: int, seed: int) -> dict[str, object]:
    """The new check, with and without past arrivals, against two baselines."""
    sample = simulate_pins(dataset, cases, seed)
    simple = [_gap((c.pin.latitude, c.pin.longitude), c.destination) > 50 for c in sample]
    result: dict[str, object] = {
        "baseline_core_fixed_margin": _verdict_scores(sample, [core_flag(c) for c in sample]),
        "baseline_50_m_rule": {"asks_customer": pin_scores(sample, simple)},
    }
    for name, with_door in (("likelihood", False), ("likelihood_with_arrivals", True)):
        reports, times = [], []
        for case in sample:
            started = time.perf_counter()
            reports.append(_check(dataset, case, with_door))
            times.append((time.perf_counter() - started) * 1000)
        result[name] = {
            **_verdict_scores(sample, [r.status for r in reports]),
            "calibration_error": calibration_error(
                [r.wrong_probability or 0.0 for r in reports], [c.wrong for c in sample]
            ),
            "latency_ms": quantiles(times),
        }
    result["cases_with_past_arrivals"] = sum(c.door is not None for c in sample)
    return result


# --- Entrances ------------------------------------------------------------------------


@dataclass(frozen=True)
class GateCase:
    """One simulated delivery to a compound with several usable gates."""

    orders: Mapping[str, tuple[str, ...]]
    truth: str
    compound_id: str


def _by_distance(
    ids: Sequence[str], places: Mapping[str, LatLon], here: LatLon
) -> tuple[str, ...]:
    return tuple(sorted(ids, key=lambda i: (distance_m(here, places[i]), i)))


def gates_suite(dataset: Dataset, cases: int, seed: int) -> dict[str, object]:
    """Which gate a rider ends up using, for compounds with two or more gates.

    The *true* gate follows an invented habit: mostly the least effort, sometimes one
    fixed gate per compound. Scores say how well the methods recover that habit, not
    how riders behave in the city.
    """
    rng = random.Random(seed)
    many = [c for c in dataset.compounds if len(c.gate_ids) >= 2]
    if not many:
        return {"cases": 0, "note": "No compound with several gates"}
    found: list[GateCase] = []
    router = FastRouter(dataset.network, now=NOW, index=dataset.routing)
    roads = [e.edge_id for e in dataset.network.edges.values() if e.length_m > 20]
    tables = dataset.routing.tables(SCOOTER)
    for _ in range(cases * 4):
        if len(found) >= cases:
            break
        compound = rng.choice(many)
        building = rng.choice(compound.building_ids)
        destination = find_destination(dataset, building)
        assert destination is not None
        entrances = [
            e for e in destination_entrances(dataset, destination, SCOOTER)
            if e.entrance_id in dataset.gate
        ]
        origin = rng.choice(roads)
        if (
            len(entrances) < 2 or tables.access[dataset.routing.number[origin]] < 2
            or distance_m(dataset.network.edges[origin].coordinates[0], destination.centre) > 3000
        ):
            continue
        centre = destination.centre
        noise = rng.uniform(4, 25)
        pin = LocationObservation(
            *from_xy(rng.gauss(0, noise), rng.gauss(0, noise), centre),
            noise * RADIUS_68_OVER_SIGMA, NOW, ObservationSource.CUSTOMER_PIN,
        )
        decision = rank_entrances(
            router, entrances, destination_id=building, purpose=Purpose.DELIVERY,
            origins=[EdgePoint(origin, 5.0)], depart_at=NOW, profile=SCOOTER, pin=pin,
            walk_targets=walk_targets(dataset, destination),
        )
        options = [*decision.ranked, *decision.unconfirmed]
        if len(options) < 2:
            continue

        def effort(item: EntranceAssessment) -> float:
            walk = item.walk_path.distance_m if item.walk_path else 400.0
            ride = item.vehicle_path.distance_m if item.vehicle_path else math.inf
            return ride + 3 * walk + 1000 * item.targets_missed

        habit = sorted(compound.gate_ids)[len(compound.building_ids) % len(compound.gate_ids)]
        usable = [o.entrance_id for o in options]
        truth = min(options, key=effort).entrance_id
        if habit in usable and rng.random() < 0.35:
            truth = habit
        gate = dataset.gate[truth]
        door = estimate_door(
            _past_arrivals((gate.latitude, gate.longitude), rng, rng.randint(0, 6))
        )
        places = {e.entrance_id: (e.latitude, e.longitude) for e in entrances}
        nearest = _by_distance(usable, places, (pin.latitude, pin.longitude))
        baseline = tuple(usable)
        learned = baseline if door is None else _by_distance(
            usable, places, (door.latitude, door.longitude)
        )
        found.append(
            GateCase(
                {"nearest_to_pin": nearest, "existing_baseline": baseline,
                 "baseline_with_past_arrivals": learned},
                truth, compound.compound_id,
            )
        )
    result: dict[str, object] = {
        "cases": len(found), "compounds": len({c.compound_id for c in found}),
        "truth": "simulated habit",
    }
    for name in ("nearest_to_pin", "existing_baseline", "baseline_with_past_arrivals"):
        result[name] = {
            f"top{k}": share(sum(c.truth in c.orders[name][:k] for c in found), len(found))
            for k in (1, 3)
        }
    return result


def doors_suite(dataset: Dataset, cases: int, seed: int) -> dict[str, object]:
    """Error of the door learned from past arrivals, by clustering method."""
    rng = random.Random(seed)
    errors: dict[str, list[float]] = defaultdict(list)
    missing: dict[str, int] = defaultdict(int)
    ids = dataset.buildings.ids
    done = 0
    for _ in range(cases * 5):
        if done >= cases:
            break
        destination = find_destination(dataset, str(ids[rng.randrange(len(ids))]))
        assert destination is not None
        sides = street_sides(dataset, destination, SCOOTER)
        if not sides:
            continue
        done += 1
        truth = (sides[0].latitude, sides[0].longitude)
        arrivals = _past_arrivals(truth, rng, rng.randint(4, 15))
        for method in ("mean", "medoid", "dbscan", "hdbscan"):
            door = estimate_door(arrivals, method=method)
            if door is None:
                missing[method] += 1
            else:
                errors[method].append(distance_m(truth, (door.latitude, door.longitude)))
    return {
        "cases": done, "truth": "simulated door on the street side",
        "error_m": {m: {**quantiles(v), "abstained": missing[m]} for m, v in errors.items()},
    }


# --- Routing --------------------------------------------------------------------------


def _trips(
    dataset: Dataset, rng: random.Random, count: int, low_m: float, high_m: float
) -> list[tuple[EdgePoint, EdgePoint]]:
    """Random pairs of usable places whose straight distance lies in a range."""
    tables, routing = dataset.routing.tables(SCOOTER), dataset.routing
    roads = [
        e for e, n in routing.number.items()
        if tables.access[n] == 2 and routing.length[n] > 10
        and dataset.network.rules[e].level == 0
    ]
    found: list[tuple[EdgePoint, EdgePoint]] = []
    for _ in range(count * 200):
        if len(found) >= count:
            break
        a, b = rng.choice(roads), rng.choice(roads)
        gap = distance_m(
            dataset.network.edges[a].coordinates[0], dataset.network.edges[b].coordinates[0]
        )
        if low_m <= gap <= high_m:
            found.append((
                EdgePoint(a, rng.random() * routing.length[routing.number[a]]),
                EdgePoint(b, rng.random() * routing.length[routing.number[b]]),
            ))
    return found


def routing_suite(
    dataset: Dataset, cases: int, seed: int, *, include_core: bool = False,
    low_m: float = 300, high_m: float = 5000,
) -> dict[str, object]:
    """Latency and correctness of each search on the same trips.

    Every returned route is checked again, rule by rule, by the core router's own
    ``check_path``, which shares no search code with :class:`FastRouter`.
    """
    rng = random.Random(seed)
    trips = _trips(dataset, rng, cases, low_m, high_m)
    core = LastMileRouter(dataset.network, now=NOW)
    names = [*ALGORITHMS, *(["core_dijkstra"] if include_core else [])]
    lengths: dict[str, list[float | None]] = {}
    result: dict[str, object] = {"trips": len(trips), "straight_line_m": [low_m, high_m]}
    dataset.routing.tables(SCOOTER)
    for name in names:
        router = core if name == "core_dijkstra" else FastRouter(
            dataset.network, now=NOW, index=dataset.routing, algorithm=name
        )
        times, violations, found = [], 0, []
        for a, b in trips:
            started = time.perf_counter()
            path = router.route([a], [b], SCOOTER, depart_at=NOW).path
            times.append((time.perf_counter() - started) * 1000)
            found.append(None if path is None else path.distance_m)
            if path is not None:
                violations += len(core.check_path(path.portions, SCOOTER, depart_at=NOW))
        lengths[name] = found
        result[name] = {
            "latency_ms": quantiles(times), "routes_found": sum(x is not None for x in found),
            "prohibited_traversals": violations,
        }
    reference = lengths["dijkstra"]
    result["different_from_dijkstra"] = {
        name: sum(
            (x is None) != (y is None) or (x is not None and y is not None and abs(x - y) > 1e-3)
            for x, y in zip(values, reference)
        )
        for name, values in lengths.items() if name != "dijkstra"
    }
    ratios = []
    for (a, b), length in zip(trips, reference):
        ends = [
            dataset.network.edges[p.edge_id].coordinates[0] for p in (a, b)
        ]
        if length:
            ratios.append(length / max(1.0, distance_m(*ends)))
    result["route_over_straight_line"] = quantiles(ratios)
    return result


# --- Traces ---------------------------------------------------------------------------


def traces_suite(dataset: Dataset, cases: int, seed: int) -> dict[str, object]:
    """Position and distance error of simulated rides with related, uneven GPS errors."""
    rng = random.Random(seed)
    trips = _trips(dataset, rng, cases, 400, 3000)
    consent = ProcessingConsent(frozenset({"trace_processing", "distance_audit"}), True)
    router = FastRouter(dataset.network, now=NOW, index=dataset.routing)
    errors: dict[str, list[float]] = defaultdict(list)
    lengths: dict[str, list[float]] = defaultdict(list)
    right_edges = matched_total = rides = 0
    fixes_total, seconds = 0, 0.0
    for a, b in trips:
        path = router.route([a], [b], SCOOTER, depart_at=NOW).path
        if path is None or path.distance_m < 300:
            continue
        rides += 1
        line = router.geometry(path)
        true_fixes = synthetic_fixes(
            line, start=NOW, speed_m_s=rng.uniform(4, 9), interval_s=2.0
        )
        fixes = _noisy(true_fixes, rng)
        truth = [(f.latitude, f.longitude) for f in true_fixes]
        local = neighbourhood(dataset.network, box_around(truth))
        assert local is not None
        points: list[SmoothedPoint] = []
        for method in METHODS:
            started = time.perf_counter()
            points = smooth(fixes, method=method)
            if method == "adaptive":
                seconds += time.perf_counter() - started
                fixes_total += len(fixes)
            errors[method] += [distance_m(truth[p.index], (p.latitude, p.longitude)) for p in points]
            lengths[method].append(abs(path_length(points) / path.distance_m - 1) * 100)
        matched = match_to_roads(local, fixes, points, SCOOTER, consent=consent)
        errors["adaptive_then_hmm"] += [
            distance_m(truth[m.index], (m.latitude, m.longitude)) for m in matched
        ]
        used = {dataset.network.way_id(e) for e in path.edge_ids}
        matched_total += len(matched)
        right_edges += sum(dataset.network.way_id(m.edge_id) in used for m in matched)
        audit = audit_distance(
            fixes, trip_start=NOW, trip_end=fixes[-1].observed_at, consent=consent, network=local,
            profile=SCOOTER,
        )
        lengths["audit_cleaned"].append(abs(audit.cleaned_m / path.distance_m - 1) * 100)
        if audit.matched_m is not None:
            lengths["audit_matched"].append(abs(audit.matched_m / path.distance_m - 1) * 100)
    return {
        "rides": rides,
        "position_error_m": {k: quantiles(v) for k, v in errors.items()},
        "distance_error_percent": {k: quantiles(v) for k, v in lengths.items()},
        "matched_to_a_road_of_the_ride": share(right_edges, matched_total),
        "smoothing_fixes_per_second": round(fixes_total / seconds) if seconds else None,
    }


def _noisy(fixes: Sequence[LocationObservation], rng: random.Random) -> list[LocationObservation]:
    """Errors that persist between fixes, an unreliable accuracy, and a few jumps."""
    sigma, stated = rng.uniform(3, 10), rng.uniform(0.6, 1.5)
    x, y = rng.gauss(0, sigma), rng.gauss(0, sigma)
    found = []
    for fix in fixes:
        x = 0.8 * x + 0.6 * rng.gauss(0, sigma)
        y = 0.8 * y + 0.6 * rng.gauss(0, sigma)
        jump = (rng.gauss(0, 50), rng.gauss(0, 50)) if rng.random() < 0.04 else (0.0, 0.0)
        found.append(
            LocationObservation(
                *from_xy(x + jump[0], y + jump[1], (fix.latitude, fix.longitude)),
                max(1.0, sigma * RADIUS_68_OVER_SIGMA * stated), fix.observed_at,
                ObservationSource.DEVICE_GPS,
            )
        )
    return found


SUITES: dict[str, Callable[[Dataset, int, int], dict[str, object]]] = {
    "pins": pins_suite, "gates": gates_suite, "doors": doors_suite, "routing": routing_suite,
    "traces": traces_suite,
}


def run_suite(dataset: Dataset, suite: str, *, cases: int, seed: int) -> dict[str, object]:
    if suite not in SUITES:
        raise ValueError(f"suite must be one of {', '.join(SUITES)}")
    return SUITES[suite](dataset, cases, seed)


# --- Model comparison -----------------------------------------------------------------


def compare_pin_models(
    dataset: Dataset, cases: int, seed: int, *, max_false_positive_rate: float = 0.03
) -> dict[str, object]:
    """Does a learned classifier beat the likelihood model on the same pins?

    Blocks of about 1 km are split 50/25/25 into training, calibration and test. Every
    method's threshold is the lowest that keeps false flags under the limit on the
    calibration blocks. XGBoost and LightGBM run only when installed.
    """
    sample = simulate_pins(dataset, cases, seed)
    reports = [_check(dataset, c, True) for c in sample]
    names = sorted(reports[0].features)
    x = np.array([[r.features[n] for n in names] for r in reports])
    y = np.array([c.wrong for c in sample])
    blocks = sorted({c.block for c in sample})
    random.Random(seed).shuffle(blocks)
    group = {
        b: "train" if i < len(blocks) * 0.5 else "calibration" if i < len(blocks) * 0.75
        else "test"
        for i, b in enumerate(blocks)
    }
    part = np.array([group[c.block] for c in sample])
    scores: dict[str, np.ndarray] = {
        "likelihood": np.array([r.wrong_probability or 0.0 for r in reports]),
        "gap_over_accuracy": x[:, names.index("gap_over_accuracy")],
    }
    train = part == "train"
    for name, model in _classifiers(seed).items():
        model.fit(x[train], y[train])
        scores[name] = model.predict_proba(x)[:, 1]
    result: dict[str, object] = {
        "split": {k: int((part == k).sum()) for k in ("train", "calibration", "test")},
        "blocks": len(blocks), "false_positive_limit": max_false_positive_rate,
        "features": names,
    }
    test = np.flatnonzero(part == "test")
    for name, values in scores.items():
        correct = np.sort(values[(part == "calibration") & ~y])
        limit = float(correct[min(len(correct) - 1,
                                  math.ceil(len(correct) * (1 - max_false_positive_rate)))])
        row = pin_scores([sample[i] for i in test], [bool(values[i] > limit) for i in test])
        kept = ("recall", "false_positive_rate", "f1", "recall_30_100_m", "recall_100_300_m",
                "recall_over_300_m")
        result[name] = {"threshold": round(limit, 5), **{k: row[k] for k in kept}}
        if name != "gap_over_accuracy":
            result[name]["calibration_error"] = calibration_error(  # type: ignore[index]
                values[test].tolist(), y[test].tolist()
            )
    return result


def _classifiers(seed: int) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    found = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, random_state=seed
        ),
    }
    try:
        from xgboost import XGBClassifier

        found["xgboost"] = XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.06, n_jobs=2, random_state=seed
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        found["lightgbm"] = LGBMClassifier(
            n_estimators=150, learning_rate=0.06, n_jobs=2, random_state=seed, verbose=-1
        )
    except ImportError:
        pass
    return found


# --- Field evidence -------------------------------------------------------------------


def field_report(store: TripStore | None, now: datetime) -> dict[str, object]:
    """What consented field data exists. Empty evidence is reported as missing."""
    trips = [] if store is None else list(store.usable("field_evaluation", now))
    labelled = [t for t in trips if t.independent_labels()]
    if not labelled:
        return {
            "status": "unavailable", "trips": len(trips), "independently_labelled_trips": 0,
            "metrics": None,
            "reason": "No consented, independently labelled field trips have been collected",
        }
    return {
        "status": "collected", "trips": len(trips),
        "independently_labelled_trips": len(labelled), "metrics": None,
        "reason": "Score these trips with the protocol in docs/FIELD_EVALUATION.md",
    }


__all__ = [
    "NOW", "SUITES", "compare_pin_models", "field_report", "run_suite", "share",
    "simulate_pins",
]
