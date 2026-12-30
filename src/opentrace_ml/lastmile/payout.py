"""Exact payout arithmetic for a policy the caller supplies.

OpenTrace ships no company's rates and never infers one. Money is integer paise;
intermediate values are exact fractions, rounded only where the policy says so. A
result compares numbers. It does not say why they differ, assign blame, or change
any payment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction

from .access import _zone
from .contracts import (
    CONTRACT_VERSION,
    Code,
    ReasonCode,
    aware,
    identifier,
)
from .distance import DistanceAudit, LegKind


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")
    return value


def _day(value: object) -> date:
    # date.fromisoformat() also takes week dates and compact forms, from Python 3.11.
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value, re.ASCII):
        raise ValueError("Effective dates must be YYYY-MM-DD")
    return date.fromisoformat(value)


class Rounding(Code):
    HALF_UP = "half_up"
    HALF_EVEN = "half_even"
    DOWN = "down"
    UP = "up"


class DistanceBasis(Code):
    """Which distance the policy pays for."""

    CLEANED_GPS = "cleaned_gps"
    MATCHED_NETWORK = "matched_network"
    PLANNED_ROUTE = "planned_route"
    DISPLAYED = "displayed"


@dataclass(frozen=True, slots=True)
class DistanceSlab:
    """Marginal rate for eligible metres up to ``up_to_m`` (``None`` = no limit)."""

    up_to_m: int | None
    paise_per_km: int

    def __post_init__(self) -> None:
        if self.up_to_m is not None and _whole(self.up_to_m, "up_to_m") == 0:
            raise ValueError("up_to_m must be positive")
        _whole(self.paise_per_km, "paise_per_km")


@dataclass(frozen=True, slots=True)
class WaitingCharge:
    free_seconds: int
    paise_per_minute: int
    cap_paise: int | None = None

    def __post_init__(self) -> None:
        _whole(self.free_seconds, "free_seconds")
        _whole(self.paise_per_minute, "paise_per_minute")
        if self.cap_paise is not None:
            _whole(self.cap_paise, "cap_paise")


@dataclass(frozen=True, slots=True)
class Incentive:
    """Fixed amount paid when eligible distance reaches ``min_eligible_m``."""

    incentive_id: str
    amount_paise: int
    min_eligible_m: int = 0

    def __post_init__(self) -> None:
        identifier(self.incentive_id, "incentive_id")
        _whole(self.amount_paise, "amount_paise")
        _whole(self.min_eligible_m, "min_eligible_m")


@dataclass(frozen=True, slots=True)
class PayoutPolicy:
    """A versioned rate card supplied by the caller.

    ``base_fee_paise`` covers the first ``included_distance_m``. Slabs price the
    metres beyond that, prorated to the metre, and their limits count from zero.
    Each item is rounded to a multiple of ``rounding_unit_paise``.
    """

    policy_id: str
    version: str
    effective_from: date
    base_fee_paise: int
    included_distance_m: int
    slabs: tuple[DistanceSlab, ...]
    eligible_legs: frozenset[LegKind]
    distance_basis: DistanceBasis
    effective_to: date | None = None
    currency: str = "INR"
    timezone: str = "Asia/Kolkata"
    distance_cap_paise: int | None = None
    waiting: WaitingCharge | None = None
    incentives: tuple[Incentive, ...] = ()
    rounding: Rounding = Rounding.HALF_UP
    rounding_unit_paise: int = 1
    #: Observed share of eligible time needed to audit a GPS-based distance.
    minimum_coverage: float = 0.95

    def __post_init__(self) -> None:
        identifier(self.policy_id, "policy_id")
        identifier(self.version, "version")
        if self.currency != "INR":
            raise ValueError("Only INR (paise) policies are supported")
        _zone(self.timezone)
        for value in (self.effective_from, self.effective_to):
            if value is not None and (isinstance(value, datetime) or not isinstance(value, date)):
                raise TypeError("Effective dates must be dates")
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError("effective_to cannot precede effective_from")
        _whole(self.base_fee_paise, "base_fee_paise")
        _whole(self.included_distance_m, "included_distance_m")
        if self.distance_cap_paise is not None:
            _whole(self.distance_cap_paise, "distance_cap_paise")
        if _whole(self.rounding_unit_paise, "rounding_unit_paise") == 0:
            raise ValueError("rounding_unit_paise must be positive")
        object.__setattr__(self, "slabs", tuple(self.slabs))
        object.__setattr__(self, "incentives", tuple(self.incentives))
        object.__setattr__(self, "rounding", Rounding(self.rounding))
        object.__setattr__(self, "distance_basis", DistanceBasis(self.distance_basis))
        object.__setattr__(self, "eligible_legs", frozenset(map(LegKind, self.eligible_legs)))
        if not self.slabs or self.slabs[-1].up_to_m is not None:
            raise ValueError("The last distance slab must be open-ended")
        limits = [s.up_to_m for s in self.slabs[:-1]]
        if any(limit is None for limit in limits) or limits != sorted(set(limits)):  # type: ignore
            raise ValueError("Distance slab limits must increase")
        if not self.eligible_legs:
            raise ValueError("eligible_legs cannot be empty")
        if len({i.incentive_id for i in self.incentives}) != len(self.incentives):
            raise ValueError("incentive_id values must be unique")
        if isinstance(self.minimum_coverage, bool) or not 0 < self.minimum_coverage <= 1:
            raise ValueError("minimum_coverage must be in (0, 1]")

    def effective_on(self, day: date) -> bool:
        return self.effective_from <= day and (self.effective_to is None or day <= self.effective_to)

    def to_dict(self) -> dict[str, object]:
        """Versioned JSON document shared with the Go implementation."""
        return {
            "contract": CONTRACT_VERSION,
            "policy_id": self.policy_id,
            "version": self.version,
            "effective_from": self.effective_from.isoformat(),
            "effective_to": None if self.effective_to is None else self.effective_to.isoformat(),
            "currency": self.currency,
            "timezone": self.timezone,
            "base_fee_paise": self.base_fee_paise,
            "included_distance_m": self.included_distance_m,
            "slabs": [
                {"up_to_m": s.up_to_m, "paise_per_km": s.paise_per_km} for s in self.slabs
            ],
            "distance_cap_paise": self.distance_cap_paise,
            "waiting": None if self.waiting is None else {
                "free_seconds": self.waiting.free_seconds,
                "paise_per_minute": self.waiting.paise_per_minute,
                "cap_paise": self.waiting.cap_paise,
            },
            "incentives": [
                {
                    "incentive_id": i.incentive_id,
                    "amount_paise": i.amount_paise,
                    "min_eligible_m": i.min_eligible_m,
                }
                for i in self.incentives
            ],
            "rounding": self.rounding.value,
            "rounding_unit_paise": self.rounding_unit_paise,
            "eligible_legs": sorted(leg.value for leg in self.eligible_legs),
            "distance_basis": self.distance_basis.value,
            "minimum_coverage": self.minimum_coverage,
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> PayoutPolicy:
        if not isinstance(document, Mapping) or document.get("contract") != CONTRACT_VERSION:
            raise ValueError(f"Payout policies must declare contract '{CONTRACT_VERSION}'")
        values = {k: v for k, v in document.items() if k != "contract"}
        try:
            values["effective_from"] = _day(values["effective_from"])
            if values.get("effective_to") is not None:
                values["effective_to"] = _day(values["effective_to"])
            values["slabs"] = tuple(DistanceSlab(**s) for s in values["slabs"])  # type: ignore
            waiting = values.get("waiting")
            values["waiting"] = None if waiting is None else WaitingCharge(**waiting)  # type: ignore
            values["incentives"] = tuple(
                Incentive(**i) for i in values.get("incentives", ())  # type: ignore
            )
            return cls(**values)  # type: ignore[arg-type]
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed payout policy document") from error


@dataclass(frozen=True, slots=True)
class PayoutItem:
    """One line of the calculation. ``quantity`` is metres or seconds."""

    item: str
    amount_paise: int
    quantity: int
    detail: str


def _round(value: Fraction, policy: PayoutPolicy) -> int:
    units = value / policy.rounding_unit_paise
    whole = units.numerator // units.denominator
    rest = units - whole
    up = {
        Rounding.DOWN: False,
        Rounding.UP: rest > 0,
        Rounding.HALF_UP: rest >= Fraction(1, 2),
        Rounding.HALF_EVEN: rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2 == 1),
    }[policy.rounding]
    return (whole + int(up)) * policy.rounding_unit_paise


def calculate_payout(
    policy: PayoutPolicy, *, eligible_distance_m: int, waiting_s: int = 0
) -> tuple[PayoutItem, ...]:
    """Itemize the payout for whole metres and seconds; sum the items for the total."""
    metres = _whole(eligible_distance_m, "eligible_distance_m")
    seconds = _whole(waiting_s, "waiting_s")
    items = [
        PayoutItem(
            "base_fee", policy.base_fee_paise, min(metres, policy.included_distance_m),
            f"covers first {policy.included_distance_m} m",
        )
    ]
    distance_total = 0
    start = policy.included_distance_m
    for slab in policy.slabs:
        end = metres if slab.up_to_m is None else min(metres, slab.up_to_m)
        if end > start:
            amount = _round(Fraction((end - start) * slab.paise_per_km, 1000), policy)
            distance_total += amount
            items.append(
                PayoutItem("distance", amount, end - start, f"{slab.paise_per_km} paise/km")
            )
            start = end
    cap = policy.distance_cap_paise
    if cap is not None and distance_total > cap:
        items.append(PayoutItem("distance_cap", cap - distance_total, 0, f"capped at {cap} paise"))
    if policy.waiting is not None:
        charge = policy.waiting
        billable = max(0, seconds - charge.free_seconds)
        amount = _round(Fraction(billable * charge.paise_per_minute, 60), policy)
        if charge.cap_paise is not None:
            amount = min(amount, charge.cap_paise)
        if amount:
            items.append(
                PayoutItem("waiting", amount, billable, f"{charge.paise_per_minute} paise/min")
            )
    for incentive in policy.incentives:
        if metres >= incentive.min_eligible_m:
            items.append(
                PayoutItem(
                    f"incentive:{incentive.incentive_id}", incentive.amount_paise, 0,
                    f"eligible from {incentive.min_eligible_m} m",
                )
            )
    return tuple(items)


class PayoutStatus(Code):
    MATCHES = "matches"
    DIFFERS = "differs"
    #: The reported amount fits the payout range that distance uncertainty allows.
    WITHIN_UNCERTAINTY = "within_uncertainty"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class PayoutReconciliation:
    """``difference_paise`` is expected minus reported; positive means less was reported.

    ``expected_range_paise`` spans the distance uncertainty when an audit supplied
    the distance. All amounts are ``None`` when indeterminate.
    """

    status: PayoutStatus
    policy_id: str | None
    policy_version: str | None
    eligible_distance_m: int | None
    expected_paise: int | None
    reported_paise: int | None
    difference_paise: int | None
    expected_range_paise: tuple[int, int] | None
    items: tuple[PayoutItem, ...]
    reasons: tuple[ReasonCode, ...]


def _nearest_metre(value: float) -> int:
    return int(value + 0.5)


def reconcile_payout(
    policy: PayoutPolicy | None,
    *,
    completed_at: datetime,
    reported_paise: int | None,
    eligible_distance_m: int | None = None,
    audit: DistanceAudit | None = None,
    waiting_s: int | None = None,
) -> PayoutReconciliation:
    """Compare a reported payout with what ``policy`` gives for the trip.

    Pass either ``eligible_distance_m``, a distance both sides already accept, or a
    :class:`DistanceAudit`. With an audit, the policy's distance basis picks the
    figure, and GPS-based figures need ``minimum_coverage``. Missing or
    insufficient evidence gives ``indeterminate`` with reasons, never an estimate.
    """
    aware(completed_at, "completed_at")
    if reported_paise is not None:
        _whole(reported_paise, "reported_paise")
    if waiting_s is not None:
        _whole(waiting_s, "waiting_s")
    if eligible_distance_m is not None and audit is not None:
        raise ValueError("Pass eligible_distance_m or audit, not both")
    reasons: list[ReasonCode] = []
    distance: int | None = None
    margin = 0.0
    if policy is None:
        reasons.append(ReasonCode.POLICY_MISSING)
    else:
        if not policy.effective_on(completed_at.astimezone(_zone(policy.timezone)).date()):
            reasons.append(ReasonCode.POLICY_NOT_EFFECTIVE)
        if policy.waiting is not None and waiting_s is None:
            reasons.append(ReasonCode.WAITING_TIME_MISSING)
        if eligible_distance_m is not None:
            distance = _whole(eligible_distance_m, "eligible_distance_m")
        elif audit is not None:
            value, margin, problems = _audited_distance(policy, audit)
            reasons.extend(problems)
            distance = None if value is None else _nearest_metre(value)
        else:
            reasons.append(ReasonCode.DISTANCE_MISSING)
    if reported_paise is None:
        reasons.append(ReasonCode.REPORTED_PAYOUT_MISSING)
    if policy is None or reasons or distance is None or reported_paise is None:
        return PayoutReconciliation(
            PayoutStatus.INDETERMINATE,
            None if policy is None else policy.policy_id,
            None if policy is None else policy.version,
            distance, None, reported_paise, None, None, (), tuple(dict.fromkeys(reasons)),
        )

    def total(metres: int) -> int:
        items = calculate_payout(policy, eligible_distance_m=metres, waiting_s=waiting_s or 0)
        return sum(item.amount_paise for item in items)

    items = calculate_payout(policy, eligible_distance_m=distance, waiting_s=waiting_s or 0)
    expected = total(distance)
    span = None
    status = PayoutStatus.MATCHES if expected == reported_paise else PayoutStatus.DIFFERS
    if audit is not None:
        # Totals never fall as distance grows, so the ends bound the range.
        low = total(_nearest_metre(max(0.0, distance - margin)))
        high = total(_nearest_metre(distance + margin))
        span = (low, high)
        if status is PayoutStatus.DIFFERS and low <= reported_paise <= high:
            status = PayoutStatus.WITHIN_UNCERTAINTY
            reasons.append(ReasonCode.DISTANCE_UNCERTAINTY)
    return PayoutReconciliation(
        status, policy.policy_id, policy.version, distance, expected, reported_paise,
        expected - reported_paise, span, items, tuple(reasons),
    )


def _audited_distance(
    policy: PayoutPolicy, audit: DistanceAudit
) -> tuple[float | None, float, list[ReasonCode]]:
    """Distance on the policy's basis, its margin, and what prevents using it."""
    if policy.distance_basis is DistanceBasis.DISPLAYED:
        value = audit.displayed_m
        return value, 0.0, [] if value is not None else [ReasonCode.DISTANCE_MISSING]
    if policy.distance_basis is DistanceBasis.PLANNED_ROUTE:
        value = audit.planned_m
        return value, 0.0, [] if value is not None else [ReasonCode.DISTANCE_MISSING]
    problems: list[ReasonCode] = []
    legs = [leg for leg in audit.legs if leg.kind in policy.eligible_legs]
    if audit.unclassified_s > 0:
        problems.append(ReasonCode.LEG_UNCLASSIFIED)
    if not legs:
        problems.append(ReasonCode.DISTANCE_MISSING)
        return None, 0.0, problems
    duration = sum(leg.duration_s for leg in legs)
    observed = sum(leg.observed_s for leg in legs)
    if duration <= 0 or observed / duration < policy.minimum_coverage:
        problems.append(ReasonCode.COVERAGE_INSUFFICIENT)
    if policy.distance_basis is DistanceBasis.MATCHED_NETWORK:
        # Travel off the network is unknown distance, not zero. A recording gap has its
        # own reason, so then judge matching by the part that was recorded.
        enough = ReasonCode.COVERAGE_INSUFFICIENT not in problems
        matched = sum(leg.matched_s for leg in legs)
        if (
            ReasonCode.MATCHING_INCOMPLETE in audit.reasons
            and matched < policy.minimum_coverage * (duration if enough else observed)
        ):
            problems.append(ReasonCode.MATCHING_INCOMPLETE)
        if all(leg.matched_m is None for leg in legs):
            problems.append(ReasonCode.DISTANCE_MISSING)
            return None, 0.0, problems
        value = sum(leg.matched_m or 0.0 for leg in legs)
    else:
        value = sum(leg.cleaned_m for leg in legs)
    return value, sum(leg.uncertainty_m**2 for leg in legs) ** 0.5, problems
