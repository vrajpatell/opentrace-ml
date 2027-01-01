"""Reproduce the numbers in ``benchmarks/fieldkit/``.

    python scripts/fieldkit/benchmark.py synthetic --out benchmarks/fieldkit/synthetic.json
    python scripts/fieldkit/benchmark.py demo --out benchmarks/fieldkit/vadodara_demo.json
    python scripts/fieldkit/benchmark.py city --dataset vadodara_city \
        --out benchmarks/fieldkit/vadodara_city.json
    python scripts/fieldkit/benchmark.py addresses --raw raw/vadodara \
        --out benchmarks/fieldkit/addresses.json
    python scripts/fieldkit/benchmark.py field --out benchmarks/fieldkit/field.json

Each command writes one file for one kind of evidence. No file combines them. ``demo``
and ``synthetic`` need nothing but the package; ``city`` and ``addresses`` need data
from ``prepare.py``. Suites run in separate processes, so ``--jobs`` bounds memory.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import resource
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import opentrace_ml
from opentrace_ml.fieldkit import TripStore, load_dataset
from opentrace_ml.fieldkit import evaluation as ev
from opentrace_ml.lastmile import address as core_address

SEED = 2026
#: Seed of the pins that chose the default threshold; never reported as a result.
TUNING_SEED = 99
SIZES = {
    "synthetic": {"pins": 3000, "doors": 1000, "routing": 400, "traces": 60},
    "demo": {"pins": 6000, "models": 9000, "gates": 400, "doors": 1500, "routing": 300,
             "traces": 60},
    "city": {"pins": 6000, "models": 9000, "gates": 400, "doors": 1500, "routing": 120,
             "routing_local": 200, "routing_long": 60, "traces": 40},
}


def environment() -> dict[str, object]:
    versions = {"opentrace_ml": opentrace_ml.__version__, "python": platform.python_version(),
                "numpy": np.__version__, "machine": platform.machine()}
    for name in ("sklearn", "xgboost", "lightgbm"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = "not installed"
    return versions


def _suite(job: tuple[str, str, int]) -> tuple[str, dict]:
    dataset_id, suite, cases = job
    started = time.perf_counter()
    dataset = load_dataset(dataset_id)
    opened = time.perf_counter() - started
    started = time.perf_counter()
    if suite == "models":
        result = ev.compare_pin_models(dataset, cases, SEED)
    elif suite == "routing_local":
        result = ev.routing_suite(dataset, cases, SEED, low_m=300, high_m=3000)
    elif suite == "routing_long":
        result = ev.routing_suite(dataset, cases, SEED, low_m=5000, high_m=20000)
    elif suite == "routing":
        result = ev.routing_suite(dataset, cases, SEED, include_core=len(dataset.network.edges) < 9000)
    else:
        result = ev.run_suite(dataset, suite, cases=cases, seed=SEED)
    return suite, {
        **result, "requested_cases": cases,
        "resources": {
            "open_dataset_s": round(opened, 1),
            "suite_s": round(time.perf_counter() - started, 1),
            "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        },
    }


def run(dataset_id: str, sizes: dict[str, int], jobs: int) -> dict[str, dict]:
    work = [(dataset_id, suite, cases) for suite, cases in sizes.items()]
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        return dict(pool.map(_suite, work))


def society_pins(seed: int, cases: int = 4000) -> list[tuple[bool, float, float, float]]:
    """The square societies of ``examples/benchmark_last_mile.py``, scored by the new check."""
    from opentrace_ml.fieldkit.pins import wrong_place_probability
    from opentrace_ml.lastmile._geometry import from_xy

    rng, anchor, rows = random.Random(seed), (22.3, 73.2), []
    for _ in range(cases):
        half = rng.uniform(40, 150)
        ring = tuple(
            from_xy(x, y, anchor)
            for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
        )
        accuracy = math.exp(rng.uniform(math.log(5), math.log(80)))
        x, y = rng.uniform(-half, half), rng.uniform(-half, half)
        wrong = rng.random() < 0.4
        shift = math.exp(rng.uniform(math.log(30), math.log(2000))) if wrong else 0.0
        if wrong:
            x = math.copysign(half + shift, x)
        sigma = accuracy / 1.51
        point = from_xy(x + rng.gauss(0, sigma), y + rng.gauss(0, sigma), anchor)
        rows.append((wrong, shift, accuracy, wrong_place_probability(point, accuracy, (ring,))[0]))
    return rows


def score_societies(rows: list[tuple[bool, float, float, float]], limit: float) -> dict:
    right = [r for r in rows if not r[0]]
    result = {"false_positive_rate": ev.share(sum(r[3] >= limit for r in right), len(right))}
    for name, low, high in ev.RANGES:
        part = [r for r in rows if r[0] and low <= r[1] < high]
        result[f"recall_{name}"] = ev.share(sum(r[3] >= limit for r in part), len(part))
    return result


def existing_society_check() -> dict[str, object]:
    """The published result of the existing check on the same generator and seed."""
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "last_mile_synthetic.json"
    published = json.loads(path.read_text())["pin_mismatch"]
    return {
        "source": "benchmarks/last_mile_synthetic.json",
        **{k: published[k] for k in ("displaced_30_100_m", "displaced_100_300_m",
                                     "displaced_over_300_m")},
    }


def entrance_rankers() -> dict[str, object]:
    """The simulated gate choices of the core benchmark, with boosted trees added."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from opentrace_ml.lastmile.entrances import FEATURES, baseline_score
    from opentrace_ml.lastmile.evaluation import paired_top1_difference, ranking_metrics
    from opentrace_ml.lastmile.ranker import LearnedEntranceRanker, split_examples
    from opentrace_ml.lastmile.simulation import simulate_decisions

    start = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
    decisions = simulate_decisions(sites=400, deliveries=20, seed=SEED, start=start)
    examples = [x for x in (d.example() for d in decisions) if x is not None]
    split = split_examples(
        examples, calibration_from=start + timedelta(days=90),
        test_from=start + timedelta(days=130), seed=SEED,
    )

    def table(rows):
        x = [[f[n] for n in FEATURES] for e in rows for f in e.features]
        y = [i == e.chosen_index for e in rows for i in range(len(e.features))]
        return np.array(x), np.array(y)

    x, y = table(split.train)
    models = {
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, random_state=SEED
        ),
        **{k: v for k, v in ev._classifiers(SEED).items() if k in ("xgboost", "lightgbm")},
    }
    linear = LearnedEntranceRanker.fit(split.train)
    scorers = {
        "transparent_baseline": lambda e: [baseline_score(f) for f in e.features],
        "pairwise_logistic": lambda e: linear.scores(e.features),
    }
    for name, model in models.items():
        model.fit(x, y)
        scorers[name] = lambda e, m=model: m.predict_proba(
            np.array([[f[n] for n in FEATURES] for f in e.features])
        )[:, 1].tolist()
    chosen = [e.chosen_index for e in split.test]
    sites = [e.site_id for e in split.test]
    orders = {
        name: [sorted(range(len(s)), key=lambda i: (-s[i], i)) for s in map(score, split.test)]
        for name, score in scorers.items()
    }
    return {
        "split": {"train": len(split.train), "test": len(split.test),
                  "rule": "whole sites and later periods held out"},
        "ranking": {k: ranking_metrics(v, chosen, sites).as_dict() for k, v in orders.items()},
        "top1_gain_over_pairwise_logistic": {
            k: paired_top1_difference(v, orders["pairwise_logistic"], chosen, sites)
            for k, v in orders.items() if k in models
        },
    }


def payouts(cases: int = 400) -> dict[str, object]:
    """Invented rate cards and trips: are correct and altered payouts told apart?"""
    from opentrace_ml.lastmile import PayoutPolicy, ProcessingConsent, reconcile_payout
    from opentrace_ml.lastmile.contracts import LocationObservation, ObservationSource
    from opentrace_ml.lastmile.distance import TripLeg, audit_distance
    from opentrace_ml.lastmile.payout import calculate_payout
    from opentrace_ml.lastmile.synthetic import synthetic_fixes

    rng = random.Random(SEED)
    policy = PayoutPolicy.from_dict(json.loads(
        (Path(__file__).resolve().parents[2] / "spec/fieldkit/v1/examples/rate_card.json")
        .read_text()
    ))
    consent = ProcessingConsent(frozenset({"distance_audit"}), True)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for _ in range(cases):
        line, here = [(22.3, 73.2)], (22.3, 73.2)
        for _ in range(rng.randint(3, 9)):
            here = (here[0] + rng.choice((0, 0.004)), here[1] + rng.choice((0.003, 0.006)))
            line.append(here)
        fixes = [
            LocationObservation(
                f.latitude + rng.gauss(0, 2e-5), f.longitude + rng.gauss(0, 2e-5), 4.0,
                f.observed_at, ObservationSource.DEVICE_GPS,
            )
            for f in synthetic_fixes(line, start=ev.NOW, speed_m_s=7.0)
        ]
        true_m = sum(ev.distance_m(a, b) for a, b in pairwise(line))
        owed = sum(i.amount_minor for i in calculate_payout(policy, eligible_distance_m=round(true_m)))
        kind = rng.choice(("correct", "underpaid_20_percent"))
        reported = owed if kind == "correct" else round(owed * 0.8)
        audit = audit_distance(
            fixes, trip_start=ev.NOW, trip_end=fixes[-1].observed_at + timedelta(seconds=1),
            consent=consent,
            legs=(TripLeg("delivery", ev.NOW, fixes[-1].observed_at + timedelta(seconds=1)),),
        )
        answer = reconcile_payout(
            policy, completed_at=fixes[-1].observed_at, reported_minor=reported, audit=audit,
            waiting_s=0,
        )
        counts[kind][answer.status.value] += 1
    return {"cases": cases, "rate_card": "invented", "status_by_true_kind": counts}


# --- Addresses ------------------------------------------------------------------------


def addresses(raw: Path, queries: int = 500) -> dict[str, object]:
    """Locate real Vadodara listing addresses from their text alone.

    Listings within about 30 m of each other share a group, and a whole group is
    either indexed or queried, so no query can find itself or its own building.
    """
    from pyarrow import parquet

    from opentrace_ml.fieldkit.addresses import NameIndex
    from opentrace_ml.fieldkit.overture_layers import read_wkb
    from opentrace_ml.lastmile._geometry import distance_m

    rows = []
    table = parquet.read_table(raw / "place.parquet", columns=["id", "addresses", "geometry",
                                                               "confidence"])
    for row in table.to_pylist():
        first = (row["addresses"] or [{}])[0]
        text = first.get("freeform")
        if text and len(text) >= 15 and (row["confidence"] or 0) >= 0.6:
            rows.append((row["id"], text, read_wkb(row["geometry"])[1][0],
                         first.get("postcode") or ""))
    group = {r[0]: (round(r[2][0] / 0.0003), round(r[2][1] / 0.0003)) for r in rows}
    groups = sorted(set(group.values()))
    random.Random(SEED).shuffle(groups)
    held = set(groups[: len(groups) // 5])
    known = [r for r in rows if group[r[0]] not in held]
    texts = {r[1].casefold() for r in known}
    asked = [r for r in rows if group[r[0]] in held and r[1].casefold() not in texts]
    random.Random(SEED + 1).shuffle(asked)
    asked = asked[:queries]
    where = {r[0]: r[2] for r in known}
    by_code: dict[str, list] = defaultdict(list)
    for r in known:
        by_code[r[3]].append(r[2])
    middle = {
        code: (statistics.median(p[0] for p in ps), statistics.median(p[1] for p in ps))
        for code, ps in by_code.items() if len(ps) >= 5 and len(code) == 6
    }
    city = (statistics.median(p[0] for p in where.values()),
            statistics.median(p[1] for p in where.values()))
    index = NameIndex((r[0], r[1]) for r in known)

    words: dict[str, set[str]] = defaultdict(set)
    for r in known:
        for word in core_address.name_key(r[1]).split():
            words[word].add(r[0])

    def by_words(text: str) -> str | None:
        score: dict[str, float] = defaultdict(float)
        for word in set(core_address.name_key(text).split()):
            for item in words.get(word, ()):
                score[item] += 1 / len(words[word])
        return max(sorted(score), key=score.__getitem__) if score else None

    errors: dict[str, list[float]] = defaultdict(list)
    confident, times = [], []
    for _, text, truth, code in asked:
        errors["city_centre"].append(distance_m(truth, city))
        errors["postal_code_centre"].append(distance_m(truth, middle.get(code, city)))
        hit = by_words(text)
        errors["shared_words"].append(distance_m(truth, where[hit] if hit else city))
        started = time.perf_counter()
        found = index.search(text, 1)
        times.append((time.perf_counter() - started) * 1000)
        gap = distance_m(truth, where[found[0].item_id] if found else city)
        errors["sound_ngrams"].append(gap)
        if found and found[0].score >= 0.6:
            confident.append(gap)

    def summary(values: list[float]) -> dict[str, object]:
        return {**ev.quantiles(values),
                "within_300_m": ev.share(sum(v <= 300 for v in values), len(values)),
                "within_1_km": ev.share(sum(v <= 1000 for v in values), len(values))}

    return {
        "indexed": len(known), "queries": len(asked),
        "holdout": "groups of listings within about 30 m; identical texts removed",
        "truth": "listing position as published, itself unverified",
        "error_m": {k: summary(v) for k, v in errors.items()},
        "sound_ngrams_when_score_at_least_0_6": {
            "coverage": ev.share(len(confident), len(asked)), "error_m": summary(confident),
        },
        "search_latency_ms": ev.quantiles(times),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("evidence", choices=("synthetic", "demo", "city", "addresses", "field"))
    parser.add_argument("--dataset", default="vadodara_city")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--trips", type=Path, help="private trip store, for field evidence")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--quick", action="store_true", help="a tenth of the cases")
    parser.add_argument("--only", help="run one suite")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sizes = {
        k: max(20, v // 10) if args.quick else v
        for k, v in SIZES.get(args.evidence, {}).items() if args.only in (None, k)
    }
    report: dict[str, object] = {
        "report": "fieldkit-evaluation/v1", "seed": SEED, "quick": args.quick,
        "environment": environment(),
    }
    if args.evidence == "synthetic":
        from opentrace_ml.fieldkit.pins import PinModel

        report["evidence"] = "synthetic"
        report["statement"] = "Invented map and invented deliveries. Says nothing about a city."
        model = PinModel()
        limits = {"asks_customer": model.consistent_below, "firm_mismatch": model.mismatch_above}
        report["core_benchmark_pins"] = {
            "thresholds": limits,
            "tuning_seed": {k: score_societies(society_pins(TUNING_SEED), v)
                            for k, v in limits.items()},
            "result": {k: score_societies(society_pins(SEED), v) for k, v in limits.items()},
            "existing_check": existing_society_check(),
        }
        if not args.quick:
            report["entrance_rankers"] = entrance_rankers()
        report["payout_reconciliation"] = payouts(40 if args.quick else 400)
        report["suites"] = run("synthetic_town", sizes, args.jobs)
    elif args.evidence in ("demo", "city"):
        dataset_id = "vadodara_demo" if args.evidence == "demo" else args.dataset
        report["evidence"] = "real_map"
        report["statement"] = (
            "Real open map data with simulated deliveries. Pins, doors, habits and GPS errors"
            " are invented, so this is not field accuracy."
        )
        report["suites"] = run(dataset_id, sizes, args.jobs)
        from opentrace_ml.fieldkit.dataset import find_dataset
        from opentrace_ml.fieldkit.manifest import read_manifest

        folder = find_dataset(dataset_id)
        assert folder is not None
        manifest = read_manifest(folder)
        report["dataset"] = {
            **manifest.provenance(), "files": {k: v.sha256 for k, v in manifest.files.items()},
            "records": {k: v.records for k, v in manifest.files.items()},
        }
    elif args.evidence == "addresses":
        if args.raw is None:
            parser.error("addresses needs --raw")
        report["evidence"] = "real_map"
        report["statement"] = (
            "Real public listings. The published position is the reference and is unverified."
        )
        report["addresses"] = addresses(args.raw, 50 if args.quick else 500)
    else:
        report["evidence"] = "field"
        store = TripStore(args.trips) if args.trips else None
        report["field"] = ev.field_report(store, datetime.now(timezone.utc))
    text = json.dumps(report, indent=1) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
