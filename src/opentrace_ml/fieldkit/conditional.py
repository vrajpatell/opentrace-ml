"""Time-dependent access rules, such as ``no @ (Mo-Sa 08:00-20:00)``.

Only plain weekday and clock-time windows are understood. Anything else (public
holidays, months, sunrise, weights) is reported as unsupported, which makes the
road *unknown* instead of open.
"""

from __future__ import annotations

import re

from ..lastmile.access import OpenWindow, WeeklySchedule
from ..lastmile.contracts import Access

_DAYS = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
_ALL = frozenset(range(7))
_CLAUSE = re.compile(r"\s*([a-z_]+)\s*@\s*(\([^()]*\)|[^;()]+)\s*")
_HOURS = re.compile(r"([01]\d|2[0-4]):([0-5]\d)\s*-\s*([01]\d|2[0-4]):([0-5]\d)")
_DAY_PART = re.compile(r"(Mo|Tu|We|Th|Fr|Sa|Su)(?:\s*-\s*(Mo|Tu|We|Th|Fr|Sa|Su))?")
_ACCESS = {
    "yes": Access.ALLOWED, "designated": Access.ALLOWED, "permissive": Access.ALLOWED,
    "no": Access.PROHIBITED,
}
_WEEK = 7 * 1440


def parse_windows(text: str) -> list[tuple[int, int]] | None:
    """Minutes of the week covered by a simple opening-hours text, or ``None``.

    Intervals are half-open and may run past the end of the week.
    """
    text = text.strip()
    if text == "24/7":
        return [(0, _WEEK)]
    found: list[tuple[int, int]] = []
    for rule in text.split(";"):
        rule = rule.strip()
        if not rule:
            continue
        hours = _HOURS.search(rule)
        day_text = (rule[: hours.start()] if hours else rule).strip().rstrip(",")
        time_text = rule[hours.start():] if hours else "00:00-24:00"
        days = _ALL if not day_text else _parse_days(day_text)
        if days is None:
            return None
        for part in time_text.split(","):
            match = _HOURS.fullmatch(part.strip())
            if match is None:
                return None
            h1, m1, h2, m2 = map(int, match.groups())
            start, stop = h1 * 60 + m1, h2 * 60 + m2
            if start >= 1440 or stop > 1440:
                return None
            if stop <= start:
                stop += 1440
            found.extend((d * 1440 + start, d * 1440 + stop) for d in days)
    return found or None


def _parse_days(text: str) -> frozenset[int] | None:
    days: set[int] = set()
    for part in text.split(","):
        match = _DAY_PART.fullmatch(part.strip())
        if match is None:
            return None
        first = _DAYS.index(match.group(1))
        last = _DAYS.index(match.group(2) or match.group(1))
        days.update((first + i) % 7 for i in range((last - first) % 7 + 1))
    return frozenset(days)


def _minutes(intervals: list[tuple[int, int]]) -> bytearray:
    week = bytearray(_WEEK)
    for start, stop in intervals:
        for minute in range(start, stop):
            week[minute % _WEEK] = 1
    return week


def _clock(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def open_outside(closed: list[tuple[int, int]], timezone: str = "Asia/Kolkata") -> WeeklySchedule:
    """The weekly schedule that is open exactly when none of ``closed`` applies."""
    week = _minutes(closed)
    windows: dict[tuple[int, int], set[int]] = {}
    for day in range(7):
        start = None
        for minute in range(1441):
            is_open = minute < 1440 and not week[day * 1440 + minute]
            if is_open and start is None:
                start = minute
            elif not is_open and start is not None:
                windows.setdefault((start, minute), set()).add(day)
                start = None
    if not windows:
        raise ValueError("The rule never opens; use a permanent prohibition")
    return WeeklySchedule(
        tuple(
            OpenWindow(frozenset(days), _clock(start), "24:00" if stop == 1440 else _clock(stop))
            for (start, stop), days in sorted(windows.items())
        ),
        timezone,
    )


def parse_conditional(
    value: str, default: Access
) -> tuple[Access, list[tuple[int, int]] | None] | None:
    """Read a ``*:conditional`` tag as ``(standing access, closed windows)``.

    Returns ``None`` when any clause is not understood. Clauses that merely repeat
    the default change nothing.
    """
    closed: list[tuple[int, int]] = []
    opened: list[tuple[int, int]] = []
    for clause in re.split(r";(?![^()]*\))", value):
        if not clause.strip():
            continue
        match = _CLAUSE.fullmatch(clause)
        if match is None or match.group(1) not in _ACCESS:
            return None
        windows = parse_windows(match.group(2).strip().strip("()"))
        if windows is None:
            return None
        (closed if _ACCESS[match.group(1)] is Access.PROHIBITED else opened).extend(windows)
    if opened and closed:
        return None
    if closed:
        return (default, closed) if default is Access.ALLOWED else (default, None)
    if opened and default is Access.PROHIBITED:
        covered = _minutes(opened)
        gaps = [(m, m + 1) for m in range(_WEEK) if not covered[m]]
        return (Access.ALLOWED, gaps) if gaps else (Access.ALLOWED, None)
    return default, None
