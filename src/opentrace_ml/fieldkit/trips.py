"""A small private store for consented field trips.

Field trips are personal data. Each trip names what its rider agreed to and when it
must be gone; the store refuses to read a trip for another purpose or after that date.
Trips live in one folder outside the repository, one file each, readable by the owner
only. Nothing here uploads or shares anything.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from ..lastmile.contracts import LocationObservation, ProcessingConsent, aware, timestamp

TRIP_CONTRACT = "fieldkit-trip/v1"
PURPOSES = frozenset(
    {"trace_processing", "distance_audit", "entrance_inference", "field_evaluation"}
)
MAX_RETENTION_DAYS = 365
MAX_FIXES = 50_000
_TRIP_ID = re.compile(r"trip-[0-9a-f]{32}")
_FIELDS = {
    "contract", "trip_id", "consent", "recorded_from", "recorded_to", "delete_by", "fixes",
    "labels",
}
#: Who produced a label decides whether it may score a model.
LABEL_SOURCES = frozenset({"independent_observer", "rider", "customer", "model_suggestion"})
_LABEL_FIELDS = {"kind", "value", "source", "labelled_at"}


class ConsentError(PermissionError):
    """The trip may not be used this way, or no longer."""


def new_trip_id() -> str:
    """A random pseudonym. It never derives from a rider, phone or order."""
    return f"trip-{secrets.token_hex(16)}"


@dataclass(frozen=True, slots=True, repr=False)
class FieldTrip:
    trip_id: str
    purposes: frozenset[str]
    recorded_from: datetime
    recorded_to: datetime
    delete_by: datetime
    fixes: tuple[LocationObservation, ...]
    labels: tuple[Mapping[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trip_id, str) or not _TRIP_ID.fullmatch(self.trip_id):
            raise ValueError("trip_id must come from new_trip_id()")
        object.__setattr__(self, "purposes", frozenset(self.purposes))
        if not self.purposes or not self.purposes <= PURPOSES:
            raise ConsentError("A trip needs at least one known consent purpose")
        for name in ("recorded_from", "recorded_to", "delete_by"):
            aware(getattr(self, name), name)
        if self.recorded_to < self.recorded_from:
            raise ValueError("recorded_to cannot be before recorded_from")
        if not timedelta(0) < self.delete_by - self.recorded_to <= timedelta(
            days=MAX_RETENTION_DAYS
        ):
            raise ConsentError(f"Trips are kept for at most {MAX_RETENTION_DAYS} days")
        if len(self.fixes) > MAX_FIXES:
            raise ValueError(f"A trip may hold at most {MAX_FIXES} fixes")
        if any(not self.recorded_from <= f.observed_at <= self.recorded_to for f in self.fixes):
            raise ValueError("Every fix must lie inside the recorded period")
        for label in self.labels:
            if set(label) != _LABEL_FIELDS or label["source"] not in LABEL_SOURCES:
                raise ValueError("Labels need a kind, a value, a known source and a time")
            timestamp(label["labelled_at"], "labelled_at")

    def __repr__(self) -> str:
        return f"FieldTrip(fixes={len(self.fixes)}, location=redacted)"

    def consent(self, purpose: str, now: datetime) -> ProcessingConsent:
        """Consent for one purpose, or :class:`ConsentError`."""
        if aware(now, "now") >= self.delete_by:
            raise ConsentError("The trip is past its deletion date")
        if purpose not in self.purposes:
            raise ConsentError("The rider did not agree to this purpose")
        return ProcessingConsent(frozenset({purpose}), True)

    def independent_labels(self) -> list[Mapping[str, str]]:
        """Labels that may score a model: never the model's own suggestion."""
        return [x for x in self.labels if x["source"] == "independent_observer"]

    def to_dict(self) -> dict[str, object]:
        return {
            "contract": TRIP_CONTRACT,
            "trip_id": self.trip_id,
            "consent": sorted(self.purposes),
            "recorded_from": self.recorded_from.isoformat(),
            "recorded_to": self.recorded_to.isoformat(),
            "delete_by": self.delete_by.isoformat(),
            "fixes": [f.to_dict() for f in self.fixes],
            "labels": [dict(x) for x in self.labels],
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> FieldTrip:
        if not isinstance(document, Mapping) or document.get("contract") != TRIP_CONTRACT:
            raise ValueError(f"A trip must declare contract '{TRIP_CONTRACT}'")
        if set(document) != _FIELDS:
            raise ValueError("The trip has missing or unknown fields")
        fixes, labels, purposes = document["fixes"], document["labels"], document["consent"]
        if not all(isinstance(x, list) for x in (fixes, labels, purposes)):
            raise TypeError("consent, fixes and labels must be lists")
        return cls(
            document["trip_id"],  # type: ignore[arg-type]
            frozenset(purposes),  # type: ignore[call-overload]
            timestamp(document["recorded_from"], "recorded_from"),
            timestamp(document["recorded_to"], "recorded_to"),
            timestamp(document["delete_by"], "delete_by"),
            tuple(LocationObservation.from_dict(f) for f in fixes),  # type: ignore[attr-defined]
            tuple(labels),  # type: ignore[arg-type]
        )


class TripStore:
    """Trips in one private folder. Deleting is final; there is no archive."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for parent in (self.root.resolve(), *self.root.resolve().parents):
            if (parent / ".git").exists():
                raise ConsentError("Keep field trips outside every git repository")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _path(self, trip_id: str) -> Path:
        if not isinstance(trip_id, str) or not _TRIP_ID.fullmatch(trip_id):
            raise ValueError("Unknown trip ID format")
        return self.root / f"{trip_id}.json"

    def save(self, trip: FieldTrip) -> None:
        """Write atomically, readable by the owner only."""
        path = self._path(trip.trip_id)
        partial = path.with_suffix(".part")
        handle = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(trip.to_dict(), stream)
        os.replace(partial, path)

    def load(self, trip_id: str, purpose: str, now: datetime) -> FieldTrip:
        try:
            text = self._path(trip_id).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise KeyError("No such trip") from None
        trip = FieldTrip.from_dict(json.loads(text))
        trip.consent(purpose, now)
        return trip

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("trip-*.json"))

    def usable(self, purpose: str, now: datetime) -> Iterator[FieldTrip]:
        """Trips whose consent covers ``purpose`` and that have not expired."""
        for trip_id in self.ids():
            try:
                yield self.load(trip_id, purpose, now)
            except ConsentError:
                continue

    def delete(self, trip_ids: Iterable[str] | str) -> int:
        """Delete trips, for example when a rider withdraws. Returns how many existed."""
        names: Sequence[str] = [trip_ids] if isinstance(trip_ids, str) else list(trip_ids)
        removed = 0
        for name in names:
            path = self._path(name)
            path.with_suffix(".part").unlink(missing_ok=True)
            if path.exists():
                path.unlink()
                removed += 1
        return removed

    def purge(self, now: datetime) -> int:
        """Delete every trip past its deletion date. Run it daily."""
        aware(now, "now")
        expired = []
        for trip_id in self.ids():
            document = json.loads(self._path(trip_id).read_text(encoding="utf-8"))
            if now >= timestamp(document["delete_by"], "delete_by"):
                expired.append(trip_id)
        return self.delete(expired)
