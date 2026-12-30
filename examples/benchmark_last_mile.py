"""Benchmark last-mile components against simple baselines, offline.

Every input is synthetic. Results show whether the code behaves as designed and
how methods compare under the simulator's assumptions. They are not field accuracy.

    python examples/benchmark_last_mile.py --output benchmarks/last_mile_synthetic.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics
import time
import tracemalloc
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import sklearn

import opentrace_ml
from opentrace_ml.geo import haversine_distance_m
from opentrace_ml.lastmile import (
    SCOOTER,
    AddressParts,
    AuditConfig,
    DecisionStatus,
    GeocodeCandidate,
    LastMileRouter,
    LearnedEntranceRanker,
    LiveTracker,
    LocationObservation,
    NodePoint,
    ObservationSource,
    ProcessingConsent,
    RankingExample,
    ResolutionLevel,
    TrackState,
    audit_distance,
    baseline_score,
    plan_last_mile,
    split_examples,
    validate_pin,
)
from opentrace_ml.lastmile._geometry import from_xy
from opentrace_ml.lastmile.entrances import FEATURES
from opentrace_ml.lastmile.evaluation import (
    error_summary,
    expected_calibration_error,
    paired_top1_difference,
    pin_metrics,
    ranking_metrics,
    selection_metrics,
)
from opentrace_ml.lastmile.simulation import simulate_decisions, simulate_grid
from opentrace_ml.lastmile.synthetic import (
    ANCHOR,
    DEMO_NOW,
    IST,
    build_network,
    build_scenario,
    synthetic_fixes,
)
from opentrace_ml.models import GeoPoint

SEED = 2026
START = datetime(2026, 1, 1, 9, 0, tzinfo=IST)
CONSENT = ProcessingConsent(frozenset({"distance_audit"}), True)
MAX_WRONG_RATE = 0.10


def _order(values: Sequence[float]) -> list[int]:
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def bench_ranking(sites: int, deliveries: int) -> dict[str, object]:
    """Entrance choice on held-out sites and later dates."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    decisions = list(simulate_decisions(sites=sites, deliveries=deliveries, seed=SEED))
    pairs = [(d, e) for d in decisions if (e := d.example()) is not None]
    by_group = {e.group_id: d for d, e in pairs}
    split = split_examples(
        [e for _, e in pairs],
        calibration_from=START + timedelta(days=90),
        test_from=START + timedelta(days=130),
        seed=SEED,
    )
    # Every choice below is fixed before the test split is scored once.
    linear = LearnedEntranceRanker.fit(split.train).calibrate(
        split.calibration, max_wrong_rate=MAX_WRONG_RATE
    )

    def matrix(examples: Sequence[RankingExample]) -> np.ndarray:
        return np.array([[row[n] for n in FEATURES] for e in examples for row in e.features])

    trees = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=8, random_state=SEED
    )
    trees.fit(
        matrix(split.train),
        [int(i == e.chosen_index) for e in split.train for i in range(len(e.features))],
    )
    test = split.test
    tree_scores = iter(trees.predict_proba(matrix(test))[:, 1])
    orders: dict[str, list[list[int]]] = {
        "nearest_reachable_to_pin": [_order([-_gap(by_group[e.group_id], i) for i in
                                             range(len(e.features))]) for e in test],
        "shortest_effort": [_order([f["approach_cost"] for f in e.features]) for e in test],
        "transparent_baseline": [_order([baseline_score(f) for f in e.features]) for e in test],
        "pairwise_logistic": [_order(linear.scores(e.features)) for e in test],
        "gradient_boosted_trees": [
            _order([next(tree_scores) for _ in e.features]) for e in test
        ],
    }
    chosen, names = [e.chosen_index for e in test], [e.site_id for e in test]
    report: dict[str, object] = {
        name: ranking_metrics(value, chosen, names).as_dict() for name, value in orders.items()
    }
    # The unfiltered nearest gate may be closed, so it has no order over feasible gates.
    nearest = [by_group[e.group_id] for e in test]
    report["nearest_to_pin_ignoring_access"] = {
        "decisions": len(nearest),
        "top1": sum(d.nearest_id == d.chosen_id for d in nearest) / len(nearest),
        "sent_to_unreachable_gate": sum(
            d.nearest_id not in {a.entrance_id for a in d.decision.ranked} for d in nearest
        )
        / len(nearest),
    }
    base = orders["transparent_baseline"]
    gains = {
        f"{name}_minus_baseline": paired_top1_difference(orders[name], base, chosen, names)
        for name in ("pairwise_logistic", "gradient_boosted_trees")
    }
    by_candidates = {
        str(size): {
            name: ranking_metrics(
                [o for o, e in zip(value, test) if len(e.features) == size],
                [e.chosen_index for e in test if len(e.features) == size],
                [e.site_id for e in test if len(e.features) == size],
            ).top1
            for name, value in orders.items()
        }
        for size in sorted({len(e.features) for e in test})
    }
    top = [linear.probabilities(e.features) or [] for e in test]
    right = [o[0] == c for o, c in zip(orders["pairwise_logistic"], chosen)]
    threshold = linear.auto_threshold
    learned_status = [
        DecisionStatus.CONFIRMED
        if threshold is not None and max(p) >= threshold
        else DecisionStatus.NEEDS_CONFIRMATION
        for p in top
    ]
    base_status = [by_group[e.group_id].decision.status for e in test]
    base_right = [o[0] == c for o, c in zip(base, chosen)]
    return {
        "examples": {
            "simulated_deliveries": len(decisions),
            "single_reachable_gate": len(decisions) - len(pairs),
            "train": len(split.train),
            "calibration": len(split.calibration),
            "test": len(test),
            "dropped_by_site_and_time_holdout": split.dropped,
        },
        "test_ranking": report,
        "paired_top1_gain": gains,
        "test_top1_by_reachable_gates": by_candidates,
        "automatic_selection": {
            "target_wrong_rate": MAX_WRONG_RATE,
            "learned_threshold": threshold,
            "learned": selection_metrics(learned_status, right).as_dict(),
            "baseline_margin_rule": selection_metrics(base_status, base_right).as_dict(),
        },
        "learned_calibration_error": expected_calibration_error([max(p) for p in top], right),
        "learned_weights": linear.weights,
    }


def _gap(decision, index: int) -> float:
    """Pin proximity falls strictly with distance, so it orders gates by distance."""
    return -decision.decision.ranked[index].features["pin_proximity"]


def bench_pins(cases: int) -> dict[str, object]:
    """Pins inside a society versus pins displaced from its boundary."""
    rng = random.Random(SEED)
    address = AddressParts("", society="Example Society")
    labels, statuses, shifts, accuracies = [], [], [], []
    for _ in range(cases):
        half = rng.uniform(40, 150)
        ring = tuple(
            from_xy(x, y, ANCHOR)
            for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
        )
        place = GeocodeCandidate(
            "society", ResolutionLevel.SOCIETY, *ANCHOR, half, 0.9, ("society",), "synthetic",
            DEMO_NOW, footprint=ring,
        )
        accuracy = math.exp(rng.uniform(math.log(5), math.log(80)))
        x, y = rng.uniform(-half, half), rng.uniform(-half, half)
        wrong = rng.random() < 0.4
        shift = math.exp(rng.uniform(math.log(30), math.log(2000))) if wrong else 0.0
        if wrong:
            x = math.copysign(half + shift, x)
        sigma = accuracy / 1.51
        point = from_xy(x + rng.gauss(0, sigma), y + rng.gauss(0, sigma), ANCHOR)
        pin = LocationObservation(*point, accuracy, DEMO_NOW, ObservationSource.CUSTOMER_PIN)
        statuses.append(validate_pin(pin, address, [place], now=DEMO_NOW).status)
        labels.append(wrong)
        shifts.append(shift)
        accuracies.append(accuracy)

    def subset(keep) -> dict[str, object]:
        chosen = [i for i in range(cases) if keep(i)]
        return pin_metrics([labels[i] for i in chosen], [statuses[i] for i in chosen]).as_dict()

    return {
        "overall": subset(lambda i: True),
        "displaced_30_100_m": subset(lambda i: not labels[i] or 30 <= shifts[i] < 100),
        "displaced_100_300_m": subset(lambda i: not labels[i] or 100 <= shifts[i] < 300),
        "displaced_over_300_m": subset(lambda i: not labels[i] or shifts[i] >= 300),
        "accuracy_better_than_20_m": subset(lambda i: accuracies[i] < 20),
        "accuracy_20_to_80_m": subset(lambda i: accuracies[i] >= 20),
    }


def bench_routing(graphs: int) -> dict[str, object]:
    """Restricted routes on random grids, re-checked rule by rule."""
    rng = random.Random(SEED)
    found = violations = 0
    detours = []
    for _ in range(graphs):
        network = simulate_grid(7, rng)
        router = LastMileRouter(network, now=DEMO_NOW)
        nodes = sorted(network.nodes)
        start, end = rng.sample(nodes, 2)
        path = router.route(
            [NodePoint(start)], [NodePoint(end)], SCOOTER, depart_at=DEMO_NOW
        ).path
        if path is None:
            continue
        found += 1
        violations += len(router.check_path(path.portions, SCOOTER, depart_at=DEMO_NOW))
        unrestricted = network.road_network.node_distances(start, 1e6)[end]
        detours.append(path.distance_m - unrestricted)
    return {
        "graphs": graphs,
        "routes_found": found,
        "no_permitted_route": graphs - found,
        "prohibited_traversals": violations,
        "rules_forced_a_longer_route": sum(d > 1 for d in detours),
        "extra_distance_m": error_summary(detours),
    }


def _between(a: LocationObservation, position: tuple[float, float]) -> float:
    return haversine_distance_m(a.geo_point(), GeoPoint(position[0], position[1], 0))


def bench_tracking(trips: int) -> dict[str, object]:
    line = plan_last_mile(**build_scenario().arguments).geometry["delivery"]
    result: dict[str, object] = {}
    for noise in (3.0, 6.0, 12.0):
        filtered, raw, inside, recovery, moving = [], [], {5: [], 10: [], 14: []}, [], []
        for trip in range(trips):
            rng = random.Random(f"{SEED}:{noise}:{trip}")
            options = {"start": DEMO_NOW, "speed_m_s": 6.0, "interval_s": 1.0}
            truth = synthetic_fixes(line, **options)
            fixes = synthetic_fixes(
                line, noise_m=noise, accuracy_m=noise * 1.51, rng=rng, **options
            )
            cut = rng.randrange(25, 60)
            tracker = LiveTracker()
            for index in range(cut):
                estimate = tracker.update(fixes[index], received_at=fixes[index].observed_at)
                if index >= 5 and estimate.position is not None:
                    filtered.append(_between(truth[index], estimate.position))
                    raw.append(_between(truth[index], (fixes[index].latitude,
                                                       fixes[index].longitude)))
            for seconds, hits in inside.items():
                when = fixes[cut - 1].observed_at + timedelta(seconds=seconds)
                estimate = tracker.tick(when)
                gap = _between(truth[cut - 1 + seconds], estimate.position)
                hits.append(gap <= estimate.uncertainty_m)
            back = cut + 30
            for fix in fixes[back:]:
                if tracker.update(fix, received_at=fix.observed_at).state is TrackState.FRESH:
                    waited = fix.observed_at - fixes[back].observed_at
                    recovery.append(waited.total_seconds())
                    break
            still = LiveTracker()
            for second in range(0, 240, 2):
                point = from_xy(rng.gauss(0, noise), rng.gauss(0, noise), ANCHOR)
                when = DEMO_NOW + timedelta(seconds=second)
                fix = LocationObservation(*point, noise * 1.51, when, ObservationSource.SYNTHETIC)
                moving.append(still.update(fix, received_at=when).motion.value == "moving")
        result[f"noise_{noise:g}_m"] = {
            "trips": trips,
            "raw_error_m": error_summary(raw),
            "filtered_error_m": error_summary(filtered),
            "projection_inside_68pct_radius": {
                f"{s}_s": sum(h) / len(h) for s, h in inside.items()
            },
            "seconds_to_fresh_after_30_s_gap": {
                "recovered": len(recovery),
                "median": statistics.median(recovery) if recovery else None,
            },
            "standing_still_called_moving": sum(moving) / len(moving),
        }
    return result


def bench_audit(trips: int) -> dict[str, object]:
    line = plan_last_mile(**build_scenario().arguments).geometry["delivery"]
    true_length = sum(
        haversine_distance_m(GeoPoint(*a, 0), GeoPoint(*b, 0)) for a, b in pairwise(line)
    )
    network = build_network()
    result: dict[str, object] = {"true_distance_m": true_length}
    for noise in (3.0, 6.0):
        for interval in (2.0, 5.0):
            errors: dict[str, list[float]] = {"raw": [], "cleaned": [], "matched": []}
            covered = []
            still = {"raw": [], "cleaned": []}
            for trip in range(trips):
                rng = random.Random(f"{SEED}:{noise}:{interval}:{trip}")
                fixes = synthetic_fixes(
                    line, start=DEMO_NOW, speed_m_s=5.0, interval_s=interval, noise_m=noise,
                    accuracy_m=noise * 1.51, rng=rng,
                )
                audit = audit_distance(
                    fixes, trip_start=DEMO_NOW, trip_end=fixes[-1].observed_at, consent=CONSENT,
                    network=network,
                )
                errors["raw"].append(audit.raw_gps_m - true_length)
                errors["cleaned"].append(audit.cleaned_m - true_length)
                errors["matched"].append((audit.matched_m or 0) - true_length)
                covered.append(
                    abs(audit.cleaned_m - true_length) <= 2 * audit.uncertainty_m
                )
                waiting = [
                    LocationObservation(
                        *from_xy(rng.gauss(0, noise), rng.gauss(0, noise), ANCHOR), noise * 1.51,
                        DEMO_NOW + timedelta(seconds=interval * i), ObservationSource.SYNTHETIC,
                    )
                    for i in range(int(600 / interval))
                ]
                idle = audit_distance(
                    waiting, trip_start=DEMO_NOW, trip_end=waiting[-1].observed_at,
                    consent=CONSENT, config=AuditConfig(),
                )
                still["raw"].append(idle.raw_gps_m)
                still["cleaned"].append(idle.cleaned_m)
            result[f"noise_{noise:g}_m_every_{interval:g}_s"] = {
                "trips": trips,
                "mean_error_m": {k: statistics.mean(v) for k, v in errors.items()},
                "absolute_error_m": {k: error_summary(v) for k, v in errors.items()},
                "cleaned_within_two_uncertainties": sum(covered) / len(covered),
                "false_distance_in_10_min_stop_m": {k: statistics.mean(v)
                                                    for k, v in still.items()},
            }
    return result


def bench_latency(calls: int) -> dict[str, object]:
    """Run alone, after the other sections, so they do not disturb the timings."""

    def percentiles(function, count: int) -> dict[str, float]:
        function()
        samples = []
        for _ in range(count):
            begin = time.perf_counter()
            function()
            samples.append((time.perf_counter() - begin) * 1000)
        return {
            "calls": count,
            "p50_ms": float(np.quantile(samples, 0.5)),
            "p95_ms": float(np.quantile(samples, 0.95)),
        }

    arguments = build_scenario().arguments
    grid = simulate_grid(40, random.Random(SEED))
    router = LastMileRouter(grid, now=DEMO_NOW)
    ends = random.Random(SEED)
    nodes = sorted(grid.nodes)

    def route() -> None:
        a, b = ends.sample(nodes, 2)
        router.route([NodePoint(a)], [NodePoint(b)], SCOOTER, depart_at=DEMO_NOW)

    line = plan_last_mile(**arguments).geometry["delivery"]
    fixes = synthetic_fixes(line, start=DEMO_NOW, speed_m_s=5.0, interval_s=1.0)
    tracker = LiveTracker()
    feed = iter(fixes)

    def track() -> None:
        nonlocal tracker, feed
        fix = next(feed, None)
        if fix is None:
            tracker, feed = LiveTracker(), iter(fixes)
            fix = next(feed)
        tracker.update(fix, received_at=fix.observed_at)

    timings = {
        "plan_last_mile_fixture": percentiles(lambda: plan_last_mile(**arguments), calls),
        f"route_grid_{len(grid.edges)}_edges": percentiles(route, calls),
        "tracker_update": percentiles(track, calls * 10),
    }
    tracemalloc.start()
    plan_last_mile(**arguments)
    plan_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    route()
    route_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {
        "timings": timings,
        "peak_python_memory_kib": {
            "plan_last_mile_fixture": round(plan_peak / 1024),
            "route_grid": round(route_peak / 1024),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Small samples; a smoke test")
    args = parser.parse_args()
    small = args.quick
    with ProcessPoolExecutor() as pool:
        jobs = {
            "entrance_ranking": pool.submit(bench_ranking, *((160, 20) if small else (600, 20))),
            "pin_mismatch": pool.submit(bench_pins, 400 if small else 4000),
            "routing": pool.submit(bench_routing, 30 if small else 400),
            "tracking": pool.submit(bench_tracking, 5 if small else 60),
            "distance_audit": pool.submit(bench_audit, 5 if small else 60),
        }
        sections = {name: job.result() for name, job in jobs.items()}
    sections["performance"] = bench_latency(20 if small else 200)
    report = {
        "statement": (
            "Synthetic data only. Labels come from the simulator in "
            "opentrace_ml.lastmile.simulation. Field accuracy is unknown."
        ),
        "seed": SEED,
        "quick": small,
        "vehicles_evaluated": ["scooter", "pedestrian (walking legs)"],
        "environment": {
            "opentrace_ml": opentrace_ml.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "machine": platform.machine(),
        },
        **sections,
    }
    text = json.dumps(_rounded(report), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(text)


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return value


if __name__ == "__main__":
    main()
