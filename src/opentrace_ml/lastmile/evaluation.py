"""Metrics for last-mile components, usable with your own labelled data.

Nothing here contains or implies field results. Pass confirmed labels from
held-out sites and later dates (see :func:`split_examples`) to measure accuracy
where you operate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from .contracts import DecisionStatus
from .pins import PinStatus


@dataclass(frozen=True, slots=True)
class PinMetrics:
    """Mismatch detection. Undecided cases are neither positive nor negative calls."""

    cases: int
    precision: float | None
    recall: float | None
    undecided_rate: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def pin_metrics(is_mismatch: Sequence[bool], statuses: Sequence[PinStatus]) -> PinMetrics:
    """Precision and recall of ``likely_mismatch`` against confirmed labels."""
    if len(is_mismatch) != len(statuses) or not statuses:
        raise ValueError("Provide one status per label")
    called = [status is PinStatus.LIKELY_MISMATCH for status in statuses]
    hits = sum(1 for truth, call in zip(is_mismatch, called) if truth and call)
    undecided = sum(
        s in (PinStatus.AMBIGUOUS, PinStatus.INSUFFICIENT_EVIDENCE) for s in statuses
    )
    return PinMetrics(
        len(statuses),
        hits / sum(called) if any(called) else None,
        hits / sum(is_mismatch) if any(is_mismatch) else None,
        undecided / len(statuses),
    )


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    """Entrance ranking on one group of decisions.

    ``top1_interval`` is a 95 % interval from resampling whole sites, because
    decisions at one site are not independent.
    """

    decisions: int
    sites: int
    top1: float
    top3: float
    top1_interval: tuple[float, float]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def ranking_metrics(
    orders: Sequence[Sequence[int]],
    chosen: Sequence[int],
    sites: Sequence[str],
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> RankingMetrics:
    if not orders or not len(orders) == len(chosen) == len(sites):
        raise ValueError("Provide one order, chosen index and site per decision")
    first = np.array([order[0] == index for order, index in zip(orders, chosen)], dtype=float)
    three = [index in list(order)[:3] for order, index in zip(orders, chosen)]
    names = sorted(set(sites))
    hits = np.array([first[[s == n for s in sites]].sum() for n in names])
    sizes = np.array([sum(s == n for s in sites) for n in names], dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(names), (resamples, len(names)))
    means = hits[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return RankingMetrics(
        len(orders), len(names), float(first.mean()), sum(three) / len(three),
        (float(low), float(high)),
    )


def paired_top1_difference(
    first: Sequence[Sequence[int]],
    second: Sequence[Sequence[int]],
    chosen: Sequence[int],
    sites: Sequence[str],
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Top-1 accuracy of ``first`` minus ``second`` with a 95 % site-resampled interval."""
    if not first or not len(first) == len(second) == len(chosen) == len(sites):
        raise ValueError("Provide two orders, a chosen index and a site per decision")
    gain = np.array(
        [float(a[0] == c) - float(b[0] == c) for a, b, c in zip(first, second, chosen)]
    )
    names = sorted(set(sites))
    totals = np.array([gain[[s == n for s in sites]].sum() for n in names])
    sizes = np.array([sum(s == n for s in sites) for n in names], dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(names), (resamples, len(names)))
    means = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"difference": float(gain.mean()), "low": float(low), "high": float(high)}


@dataclass(frozen=True, slots=True)
class SelectionMetrics:
    """Automatic selection: how often it acts, and how often it is then wrong."""

    decisions: int
    coverage: float
    wrong_rate: float | None
    confirmation_rate: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def selection_metrics(
    statuses: Sequence[DecisionStatus], correct: Sequence[bool]
) -> SelectionMetrics:
    """``correct`` says whether the suggested entrance matched the confirmed one."""
    if len(statuses) != len(correct) or not statuses:
        raise ValueError("Provide one correctness flag per status")
    automatic = [ok for s, ok in zip(statuses, correct) if s is DecisionStatus.CONFIRMED]
    asked = sum(s is DecisionStatus.NEEDS_CONFIRMATION for s in statuses)
    return SelectionMetrics(
        len(statuses),
        len(automatic) / len(statuses),
        automatic.count(False) / len(automatic) if automatic else None,
        asked / len(statuses),
    )


def error_summary(errors: Sequence[float]) -> dict[str, float]:
    """Count, mean, median, 95th percentile and maximum of absolute errors."""
    values = np.abs(np.asarray(errors, dtype=float))
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Errors must be a non-empty finite sequence")
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.quantile(values, 0.5)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def expected_calibration_error(
    probabilities: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> float:
    """Mean gap between stated top probability and observed accuracy, by bin."""
    if len(probabilities) != len(correct) or not probabilities:
        raise ValueError("Provide one correctness flag per probability")
    total = 0.0
    for index in range(bins):
        members = [
            (p, ok)
            for p, ok in zip(probabilities, correct)
            if min(bins - 1, math.floor(p * bins)) == index
        ]
        if members:
            stated = sum(p for p, _ in members) / len(members)
            actual = sum(ok for _, ok in members) / len(members)
            total += len(members) / len(probabilities) * abs(stated - actual)
    return total
