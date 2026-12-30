"""A bounded queue for trip events recorded while the phone is offline.

Delivery is at-least-once: :meth:`OfflineEventQueue.replay` resends anything not
acknowledged, and :class:`IdempotentReceiver` drops what it has already applied.
Events lost to overflow are counted and reported as sequence gaps, never hidden.

Storage is in memory unless the host supplies a :class:`QueueStorage`. A host that
persists events must encrypt them, and its ``clear`` must really delete them.
"""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from .contracts import Code, aware, identifier, positive


class OverflowPolicy(Code):
    REJECT_NEW = "reject_new"
    DROP_OLDEST = "drop_oldest"


class EnqueueStatus(Code):
    STORED = "stored"
    DUPLICATE = "duplicate"
    REJECTED_FULL = "rejected_full"
    STORED_DROPPED_OLDEST = "stored_dropped_oldest"


@dataclass(frozen=True, slots=True, repr=False)
class QueuedEvent:
    """One event. ``payload`` may hold private trip data."""

    stream_id: str
    sequence: int
    event_id: str
    kind: str
    recorded_at: datetime
    payload: dict[str, object]

    def __repr__(self) -> str:
        return f"QueuedEvent(sequence={self.sequence}, kind={self.kind}, payload=redacted)"


@dataclass(frozen=True, slots=True)
class EnqueueResult:
    status: EnqueueStatus
    sequence: int | None
    dropped_sequence: int | None = None


@dataclass(frozen=True, slots=True)
class ReplayResult:
    delivered: int
    remaining: int
    completed: bool


class QueueStorage(Protocol):
    """Host-provided persistence. ``save`` must replace the stored list atomically."""

    def load(self) -> tuple[int, list[QueuedEvent]]:
        """Return the next sequence number and the stored events."""

    def save(self, next_sequence: int, events: list[QueuedEvent]) -> None:
        """Persist the full queue."""

    def clear(self) -> None:
        """Irrecoverably delete everything stored."""


class InMemoryStorage:
    """Default storage; its contents vanish with the process."""

    def __init__(self) -> None:
        self._next = 1
        self._events: list[QueuedEvent] = []

    def load(self) -> tuple[int, list[QueuedEvent]]:
        return self._next, list(self._events)

    def save(self, next_sequence: int, events: list[QueuedEvent]) -> None:
        self._next, self._events = next_sequence, list(events)

    def clear(self) -> None:
        self._events = []


class OfflineEventQueue:
    """FIFO queue for one trip stream with sequence IDs and explicit overflow."""

    def __init__(
        self,
        stream_id: str,
        *,
        capacity: int = 1000,
        overflow: OverflowPolicy = OverflowPolicy.REJECT_NEW,
        retention_s: float = 86_400.0,
        storage: QueueStorage | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.stream_id = identifier(stream_id, "stream_id")
        self.capacity = capacity
        self.overflow = OverflowPolicy(overflow)
        self.retention_s = positive(retention_s, "retention_s")
        self._storage: QueueStorage = InMemoryStorage() if storage is None else storage
        self._next, events = self._storage.load()
        self._events = OrderedDict((e.sequence, e) for e in events)
        self._ids = {e.event_id for e in events}
        # Recently acknowledged IDs, so a late retry is still recognised.
        self._acknowledged: OrderedDict[str, None] = OrderedDict()
        self.dropped = 0
        self.consent_withdrawn = False

    def __repr__(self) -> str:
        return f"OfflineEventQueue(pending={len(self._events)}, dropped={self.dropped})"

    def __len__(self) -> int:
        return len(self._events)

    def _save(self) -> None:
        self._storage.save(self._next, list(self._events.values()))

    def enqueue(
        self, kind: str, payload: dict[str, object], *, recorded_at: datetime, event_id: str
    ) -> EnqueueResult:
        """Store a JSON-compatible event. A repeated ``event_id`` is ignored.

        IDs are remembered while pending and for the last ``capacity`` acknowledgements.
        """
        if self.consent_withdrawn:
            raise PermissionError("Consent was withdrawn; the queue no longer records events")
        identifier(kind, "kind")
        identifier(event_id, "event_id")
        aware(recorded_at, "recorded_at")
        try:
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError("Event payloads must be JSON-compatible") from None
        if event_id in self._ids or event_id in self._acknowledged:
            return EnqueueResult(EnqueueStatus.DUPLICATE, None)
        status, dropped = EnqueueStatus.STORED, None
        if len(self._events) >= self.capacity:
            self.dropped += 1
            if self.overflow is OverflowPolicy.REJECT_NEW:
                return EnqueueResult(EnqueueStatus.REJECTED_FULL, None)
            dropped, oldest = self._events.popitem(last=False)
            self._ids.discard(oldest.event_id)
            status = EnqueueStatus.STORED_DROPPED_OLDEST
        event = QueuedEvent(
            self.stream_id, self._next, event_id, kind, recorded_at, copy.deepcopy(payload)
        )
        self._events[event.sequence] = event
        self._ids.add(event_id)
        self._next += 1
        self._save()
        return EnqueueResult(status, event.sequence, dropped)

    def pending(self) -> tuple[QueuedEvent, ...]:
        return tuple(self._events.values())

    def acknowledge(self, sequences: Iterable[int]) -> int:
        """Remove delivered events; unknown sequence numbers are ignored."""
        removed = 0
        for sequence in sequences:
            event = self._events.pop(sequence, None)
            if event is not None:
                self._ids.discard(event.event_id)
                self._acknowledged[event.event_id] = None
                while len(self._acknowledged) > self.capacity:
                    self._acknowledged.popitem(last=False)
                removed += 1
        if removed:
            self._save()
        return removed

    def replay(self, send: Callable[[QueuedEvent], bool]) -> ReplayResult:
        """Send pending events in order; stop at the first one not acknowledged.

        ``send`` returns ``True`` once the receiver has the event. Exceptions
        propagate after earlier acknowledgements have been stored.
        """
        delivered = 0
        for event in self.pending():
            if send(event) is not True:
                return ReplayResult(delivered, len(self._events), False)
            self.acknowledge([event.sequence])
            delivered += 1
        return ReplayResult(delivered, len(self._events), True)

    def purge_expired(self, now: datetime) -> int:
        """Delete events older than the retention period."""
        limit = aware(now, "now") - timedelta(seconds=self.retention_s)
        expired = [e.sequence for e in self._events.values() if e.recorded_at < limit]
        self.dropped += len(expired)
        return self.acknowledge(expired)

    def withdraw_consent(self) -> None:
        """Delete all stored events and refuse new ones."""
        self._events.clear()
        self._ids.clear()
        self._acknowledged.clear()
        self._storage.clear()
        self.consent_withdrawn = True


class IdempotentReceiver:
    """Applies each (stream, sequence) once and reports gaps.

    Memory is bounded: at most ``window`` out-of-order sequences are held per
    stream; past that the oldest missing range is declared a permanent gap.
    """

    def __init__(self, *, window: int = 1024) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer")
        self.window = window
        self._contiguous: dict[str, int] = {}
        self._ahead: dict[str, set[int]] = {}
        self.lost: dict[str, int] = {}

    def accept(self, event: QueuedEvent) -> bool:
        """``True`` if the event is new and should be applied."""
        stream = event.stream_id
        done = self._contiguous.get(stream, 0)
        ahead = self._ahead.setdefault(stream, set())
        if event.sequence <= done or event.sequence in ahead:
            return False
        ahead.add(event.sequence)
        if len(ahead) > self.window:
            first = min(ahead)
            self.lost[stream] = self.lost.get(stream, 0) + first - done - 1
            done = first - 1
        while done + 1 in ahead:
            done += 1
            ahead.discard(done)
        self._contiguous[stream] = done
        return True

    def missing(self, stream_id: str) -> tuple[int, ...]:
        """Sequences not yet seen below the newest one received."""
        ahead = self._ahead.get(stream_id, set())
        if not ahead:
            return ()
        start = self._contiguous.get(stream_id, 0) + 1
        return tuple(n for n in range(start, max(ahead)) if n not in ahead)

    def forget(self, stream_id: str) -> None:
        self._contiguous.pop(stream_id, None)
        self._ahead.pop(stream_id, None)
        self.lost.pop(stream_id, None)
