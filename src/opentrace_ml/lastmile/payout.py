"""Exact payout arithmetic for a policy the caller supplies.

OpenTrace ships no company's rates and never infers one. Money is a whole number
of the currency's minor unit: cents, pence, paise, fils, or yen, which has none.
Intermediate values are exact fractions, rounded only where the policy says so. A
result compares numbers. It does not say why they differ, assign blame, or change
any payment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction

from ..world import format_money, minor_units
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


class DistanceUnit(Code):
    """What a rate is quoted per. Distances themselves are always metres."""

    KILOMETRE = "km"
    MILE = "mi"


_METRES = {DistanceUnit.KILOMETRE: Fraction(1000), DistanceUnit.MILE: Fraction(1609344, 1000)}


@dataclass(frozen=True, slots=True)
class DistanceSlab:
    """Marginal rate for eligible metres up to ``up_to_m`` (``None`` = no limit).

    ``rate_minor`` is per kilometre or mile, as the policy's ``distance_unit`` says.
    """

    up_to_m: int | None
    rate_minor: int

    def __post_init__(self) -> None:
        if self.up_to_m is not None and _whole(self.up_to_m, "up_to_m") == 0:
            raise ValueError("up_to_m must be positive")
        _whole(self.rate_minor, "rate_minor")


@dataclass(frozen=True, slots=True)
class WaitingCharge:
    free_seconds: int
    minor_per_minute: int
    cap_minor: int | None = None

    def __post_init__(self) -> None:
        _whole(self.free_seconds, "free_seconds")
        _whole(self.minor_per_minute, "minor_per_minute")
        if self.cap_minor is not None:
            _whole(self.cap_minor, "cap_minor")


@dataclass(frozen=True, slots=True)
class Incentive:
    """Fixed amount paid when eligible distance reaches ``min_eligible_m``."""

    incentive_id: str
    amount_minor: int
    min_eligible_m: int = 0

    def __post_init__(self) -> None:
        identifier(self.incentive_id, "incentive_id")
        _whole(self.amount_minor, "amount_minor")
        _whole(self.min_eligible_m, "min_eligible_m")


@dataclass(frozen=True, slots=True)
class PayoutPolicy:
    """A versioned rate card supplied by the caller.

    ``currency`` is an ISO 4217 code and ``timezone`` an IANA name; neither has a
    default, because a wrong guess would price the trip or its date wrongly. Every
    ``*_minor`` amount is in that currency's minor unit.

    ``base_fee_minor`` covers the first ``included_distance_m``. Slabs price the
    metres beyond that, prorated to the metre, and their limits count from zero.
    Each item is rounded to a multiple of ``rounding_unit_minor``.
    """

    policy_id: str
    version: str
    effective_from: date
    base_fee_minor: int
    included_distance_m: int
    slabs: tuple[DistanceSlab, ...]
    eligible_legs: frozenset[LegKind]
    distance_basis: DistanceBasis
    currency: str
    timezone: str
    effective_to: date | None = None
    distance_unit: DistanceUnit = DistanceUnit.KILOMETRE
    distance_cap_minor: int | None = None
    waiting: WaitingCharge | None = None
    incentives: tuple[Incentive, ...] = ()
    rounding: Rounding = Rounding.HALF_UP
    rounding_unit_minor: int = 1
    #: Observed share of eligible time needed to audit a GPS-based distance.
    minimum_coverage: float = 0.95

    def __post_init__(self) -> None:
        identifier(self.policy_id, "policy_id")
        identifier(self.version, "version")
        minor_units(self.currency)
        _zone(self.timezone)
        for value in (self.effective_from, self.effective_to):
            if value is not None and (isinstance(value, datetime) or not isinstance(value, date)):
                raise TypeError("Effective dates must be dates")
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError("effective_to cannot precede effective_from")
        _whole(self.base_fee_minor, "base_fee_minor")
        _whole(self.included_distance_m, "included_distance_m")
        if self.distance_cap_minor is not None:
            _whole(self.distance_cap_minor, "distance_cap_minor")
        if _whole(self.rounding_unit_minor, "rounding_unit_minor") == 0:
            raise ValueError("rounding_unit_minor must be positive")
        object.__setattr__(self, "slabs", tuple(self.slabs))
        object.__setattr__(self, "incentives", tuple(self.incentives))
        object.__setattr__(self, "rounding", Rounding(self.rounding))
        object.__setattr__(self, "distance_basis", DistanceBasis(self.distance_basis))
        object.__setattr__(self, "distance_unit", DistanceUnit(self.distance_unit))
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
            "distance_unit": self.distance_unit.value,
            "base_fee_minor": self.base_fee_minor,
            "included_distance_m": self.included_distance_m,
            "slabs": [
                {"up_to_m": s.up_to_m, "rate_minor": s.rate_minor} for s in self.slabs
            ],
            "distance_cap_minor": self.distance_cap_minor,
            "waiting": None if self.waiting is None else {
                "free_seconds": self.waiting.free_seconds,
                "minor_per_minute": self.waiting.minor_per_minute,
                "cap_minor": self.waiting.cap_minor,
            },
            "incentives": [
                {
                    "incentive_id": i.incentive_id,
                    "amount_minor": i.amount_minor,
                    "min_eligible_m": i.min_eligible_m,
                }
                for i in self.incentives
            ],
            "rounding": self.rounding.value,
            "rounding_unit_minor": self.rounding_unit_minor,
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
    amount_minor: int
    quantity: int
    detail: str


def _round(value: Fraction, policy: PayoutPolicy) -> int:
    units = value / policy.rounding_unit_minor
    whole = units.numerator // units.denominator
    rest = units - whole
    up = {
        Rounding.DOWN: False,
        Rounding.UP: rest > 0,
        Rounding.HALF_UP: rest >= Fraction(1, 2),
        Rounding.HALF_EVEN: rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2 == 1),
    }[policy.rounding]
    return (whole + int(up)) * policy.rounding_unit_minor


def calculate_payout(
    policy: PayoutPolicy, *, eligible_distance_m: int, waiting_s: int = 0
) -> tuple[PayoutItem, ...]:
    """Itemize the payout for whole metres and seconds; sum the items for the total."""
    metres = _whole(eligible_distance_m, "eligible_distance_m")
    seconds = _whole(waiting_s, "waiting_s")
    items = [
        PayoutItem(
            "base_fee", policy.base_fee_minor, min(metres, policy.included_distance_m),
            f"covers first {policy.included_distance_m} m",
        )
    ]
    distance_total = 0
    unit, metres_per_unit = policy.distance_unit.value, _METRES[policy.distance_unit]

    def money(amount: int) -> str:
        return format_money(amount, policy.currency)

    start = policy.included_distance_m
    for slab in policy.slabs:
        end = metres if slab.up_to_m is None else min(metres, slab.up_to_m)
        if end > start:
            amount = _round((end - start) * slab.rate_minor / metres_per_unit, policy)
            distance_total += amount
            items.append(
                PayoutItem("distance", amount, end - start, f"{money(slab.rate_minor)}/{unit}")
            )
            start = end
    cap = policy.distance_cap_minor
    if cap is not None and distance_total > cap:
        items.append(PayoutItem("distance_cap", cap - distance_total, 0, f"capped at {money(cap)}"))
    if policy.waiting is not None:
        charge = policy.waiting
        billable = max(0, seconds - charge.free_seconds)
        amount = _round(Fraction(billable * charge.minor_per_minute, 60), policy)
        if charge.cap_minor is not None:
            amount = min(amount, charge.cap_minor)
        if amount:
            items.append(
                PayoutItem("waiting", amount, billable, f"{money(charge.minor_per_minute)}/min")
            )
    for incentive in policy.incentives:
        if metres >= incentive.min_eligible_m:
            items.append(
                PayoutItem(
                    f"incentive:{incentive.incentive_id}", incentive.amount_minor, 0,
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
    """``difference_minor`` is expected minus reported; positive means less was reported.

    ``expected_range_minor`` spans the distance uncertainty when an audit supplied
    the distance. All amounts are ``None`` when indeterminate. They are in the minor
    unit of ``currency``, the policy's own; nothing is ever converted.
    """

    status: PayoutStatus
    policy_id: str | None
    policy_version: str | None
    eligible_distance_m: int | None
    expected_minor: int | None
    reported_minor: int | None
    difference_minor: int | None
    expected_range_minor: tuple[int, int] | None
    items: tuple[PayoutItem, ...]
    reasons: tuple[ReasonCode, ...]
    currency: str | None = None


def _nearest_metre(value: float) -> int:
    return int(value + 0.5)


def reconcile_payout(
    policy: PayoutPolicy | None,
    *,
    completed_at: datetime,
    reported_minor: int | None,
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
    if reported_minor is not None:
        _whole(reported_minor, "reported_minor")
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
    if reported_minor is None:
        reasons.append(ReasonCode.REPORTED_PAYOUT_MISSING)
    if policy is None or reasons or distance is None or reported_minor is None:
        return PayoutReconciliation(
            PayoutStatus.INDETERMINATE,
            None if policy is None else policy.policy_id,
            None if policy is None else policy.version,
            distance, None, reported_minor, None, None, (), tuple(dict.fromkeys(reasons)),
            None if policy is None else policy.currency,
        )

    def total(metres: int) -> int:
        items = calculate_payout(policy, eligible_distance_m=metres, waiting_s=waiting_s or 0)
        return sum(item.amount_minor for item in items)

    items = calculate_payout(policy, eligible_distance_m=distance, waiting_s=waiting_s or 0)
    expected = total(distance)
    span = None
    status = PayoutStatus.MATCHES if expected == reported_minor else PayoutStatus.DIFFERS
    if audit is not None:
        # Totals never fall as distance grows, so the ends bound the range.
        low = total(_nearest_metre(max(0.0, distance - margin)))
        high = total(_nearest_metre(distance + margin))
        span = (low, high)
        if status is PayoutStatus.DIFFERS and low <= reported_minor <= high:
            status = PayoutStatus.WITHIN_UNCERTAINTY
            reasons.append(ReasonCode.DISTANCE_UNCERTAINTY)
    return PayoutReconciliation(
        status, policy.policy_id, policy.version, distance, expected, reported_minor,
        expected - reported_minor, span, items, tuple(reasons), policy.currency,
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
