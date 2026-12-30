"""Gate schedules, dated reports and the rules that turn them into an access state.

Precedence, highest first:

1. active reports from a verified source (authority, society, merchant); the
   newest wins, but opposite claims from different reporters inside the conflict
   window give ``unknown``;
2. a closure repeated by enough distinct riders;
3. the recurring schedule;
4. the standing evidence recorded with the target.

A lone rider's closure never closes a gate, but it downgrades it to ``unknown``.
A rider's "open" claim never overrides a closed schedule. An expired closure is
never treated as evidence that a gate is open.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .contracts import (
    Access,
    Code,
    ReasonCode,
    VehicleClass,
    aware,
    identifier,
    non_negative,
    timestamp,
)


class ReportSource(Code):
    AUTHORITY = "authority"
    SOCIETY = "society"
    MERCHANT = "merchant"
    RIDER = "rider"


@lru_cache(maxsize=64)
def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError("Unknown time zone name") from error


def _clock(value: str) -> int:
    """Minutes after midnight for ``HH:MM``; ``24:00`` is the end of the day."""
    if not isinstance(value, str):
        raise TypeError("Clock times must be HH:MM strings")
    if value == "24:00":
        return 1440
    try:
        parsed = time.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Clock times must be HH:MM") from error
    if len(value) != 5:
        raise ValueError("Clock times must be HH:MM")
    return parsed.hour * 60 + parsed.minute


@dataclass(frozen=True, slots=True)
class OpenWindow:
    """Open from ``opens`` to ``closes`` on each weekday (0 = Monday).

    A closing time at or before the opening time runs past midnight. The window
    belongs to the day it opens.
    """

    days: frozenset[int]
    opens: str
    closes: str

    def __post_init__(self) -> None:
        days = frozenset(self.days)
        if not days or any(isinstance(d, bool) or d not in range(7) for d in days):
            raise ValueError("days must contain weekday numbers 0-6")
        object.__setattr__(self, "days", days)
        if _clock(self.opens) == 1440:
            raise ValueError("A window cannot open at 24:00")
        _clock(self.closes)


@dataclass(frozen=True, slots=True)
class WeeklySchedule:
    """Recurring opening hours in a named time zone; closed outside every window."""

    windows: tuple[OpenWindow, ...]
    timezone: str = "Asia/Kolkata"

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", tuple(self.windows))
        _zone(self.timezone)

    def is_open(self, at: datetime) -> bool:
        local = aware(at, "at").astimezone(_zone(self.timezone))
        minute = local.hour * 60 + local.minute + (local.second + local.microsecond / 1e6) / 60
        day = local.weekday()
        for window in self.windows:
            opens, closes = _clock(window.opens), _clock(window.closes)
            if closes > opens:
                if day in window.days and opens <= minute < closes:
                    return True
            elif (day in window.days and minute >= opens) or (
                (day - 1) % 7 in window.days and minute < closes
            ):
                return True
        return False


@dataclass(frozen=True, slots=True, repr=False)
class AccessReport:
    """A dated claim that an edge or barrier is open or closed.

    ``target_id`` is a barrier ID or a directed edge ID, so a report on an edge
    is direction-specific. ``reporter_id`` is a trip-scoped pseudonym; distinct
    pseudonyms are not proof of distinct people.
    """

    report_id: str
    target_id: str
    is_open: bool
    observed_at: datetime
    expires_at: datetime
    source: ReportSource
    reporter_id: str
    effective_from: datetime | None = None
    vehicles: frozenset[VehicleClass] | None = None

    _private_fields = ("reporter_id",)

    def __post_init__(self) -> None:
        for name in ("report_id", "target_id", "reporter_id"):
            identifier(getattr(self, name), name)
        if not isinstance(self.is_open, bool):
            raise TypeError("is_open must be a bool")
        object.__setattr__(self, "source", ReportSource(self.source))
        start = aware(self.effective_from or aware(self.observed_at, "observed_at"),
                      "effective_from")
        if aware(self.expires_at, "expires_at") <= start:
            raise ValueError("expires_at must be after the report takes effect")
        if self.vehicles is not None:
            object.__setattr__(
                self, "vehicles", frozenset(VehicleClass(v) for v in self.vehicles)
            )

    def __repr__(self) -> str:
        return f"AccessReport(source={self.source}, is_open={self.is_open}, target=redacted)"

    def to_dict(self) -> dict[str, object]:
        """Plain document for storage or transport. It contains the pseudonym."""
        return {
            "report_id": self.report_id,
            "target_id": self.target_id,
            "is_open": self.is_open,
            "observed_at": self.observed_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "source": self.source.value,
            "reporter_id": self.reporter_id,
            "effective_from": (
                None if self.effective_from is None else self.effective_from.isoformat()
            ),
            "vehicles": None if self.vehicles is None else sorted(v.value for v in self.vehicles),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> AccessReport:
        """Read :meth:`to_dict` output."""
        values = dict(document)
        try:
            for name in ("observed_at", "expires_at", "effective_from"):
                if values.get(name) is not None:
                    values[name] = timestamp(values[name], name)
            return cls(**values)  # type: ignore[arg-type]
        except TypeError as error:
            raise ValueError("Malformed access report") from error

    def active(self, at: datetime) -> bool:
        return (self.effective_from or self.observed_at) <= at < self.expires_at


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    """Thresholds for :func:`resolve_access`."""

    min_rider_reports: int = 2
    conflict_window_s: float = 900.0
    #: Access must hold from arrival until this long after leaving the edge.
    arrival_margin_s: float = 120.0

    def __post_init__(self) -> None:
        if isinstance(self.min_rider_reports, bool) or not isinstance(self.min_rider_reports, int):
            raise TypeError("min_rider_reports must be an integer")
        if self.min_rider_reports < 2:
            raise ValueError("min_rider_reports must be at least 2")
        non_negative(self.conflict_window_s, "conflict_window_s")
        non_negative(self.arrival_margin_s, "arrival_margin_s")


@dataclass(frozen=True, slots=True)
class AccessDecision:
    access: Access
    reasons: tuple[ReasonCode, ...]
    report_ids: tuple[str, ...] = ()


def _latest_per_reporter(reports: Iterable[AccessReport]) -> list[AccessReport]:
    """One claim per reporter: repeated submissions never add weight."""
    latest: dict[str, AccessReport] = {}
    for report in sorted(reports, key=lambda r: (r.observed_at, r.is_open, r.report_id)):
        latest[report.reporter_id] = report
    return sorted(latest.values(), key=lambda r: (r.observed_at, r.report_id))


def resolve_access(
    target_id: str,
    *,
    at: datetime,
    now: datetime,
    vehicle: VehicleClass,
    reports: Iterable[AccessReport] = (),
    schedule: WeeklySchedule | None = None,
    standing: Access = Access.UNKNOWN,
    policy: AccessPolicy | None = None,
) -> AccessDecision:
    """Decide whether ``target_id`` is usable at the expected traversal time ``at``.

    Only reports observed by ``now`` count, so replaying a past decision cannot
    see later reports.
    """
    policy = policy or AccessPolicy()
    aware(at, "at")
    aware(now, "now")
    relevant = [
        r
        for r in reports
        if r.target_id == target_id
        and r.observed_at <= now
        and (r.vehicles is None or vehicle in r.vehicles)
    ]
    active = [r for r in relevant if r.active(at)]
    trusted = _latest_per_reporter(r for r in active if r.source is not ReportSource.RIDER)
    if trusted:
        newest = trusted[-1]
        window = timedelta(seconds=policy.conflict_window_s)
        opposed = [
            r
            for r in trusted
            if r.is_open != newest.is_open and newest.observed_at - r.observed_at <= window
        ]
        if opposed:
            ids = tuple(sorted(r.report_id for r in [newest, *opposed]))
            return AccessDecision(Access.UNKNOWN, (ReasonCode.CONFLICTING_REPORTS,), ids)
        if newest.is_open:
            return AccessDecision(
                Access.ALLOWED, (ReasonCode.REPORTED_OPEN,), (newest.report_id,)
            )
        return AccessDecision(
            Access.PROHIBITED, (ReasonCode.REPORTED_CLOSED,), (newest.report_id,)
        )

    if schedule is not None:
        is_open = schedule.is_open(at)
        base = Access.ALLOWED if is_open else Access.PROHIBITED
        reasons = [ReasonCode.SCHEDULED_OPEN if is_open else ReasonCode.SCHEDULED_CLOSED]
    else:
        base = standing
        reasons = [
            {
                Access.ALLOWED: ReasonCode.MAPPED_PERMISSION,
                Access.PROHIBITED: ReasonCode.MAPPED_PROHIBITION,
                Access.UNKNOWN: ReasonCode.ACCESS_NOT_RECORDED,
            }[standing]
        ]
    if any(not r.is_open and r.expires_at <= at for r in relevant):
        reasons.append(ReasonCode.CLOSURE_REPORT_EXPIRED)

    riders = _latest_per_reporter(r for r in active if r.source is ReportSource.RIDER)
    closed = [r for r in riders if not r.is_open]
    if closed and base is not Access.PROHIBITED:
        ids = tuple(sorted(r.report_id for r in riders))
        if len(closed) < len(riders):
            return AccessDecision(Access.UNKNOWN, (ReasonCode.CONFLICTING_REPORTS,), ids)
        if len(closed) >= policy.min_rider_reports:
            return AccessDecision(Access.PROHIBITED, (ReasonCode.REPORTED_CLOSED,), ids)
        return AccessDecision(Access.UNKNOWN, (ReasonCode.REPORT_UNCONFIRMED,), ids)
    return AccessDecision(base, tuple(reasons))
