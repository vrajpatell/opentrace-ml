"""Geocoder contract, an offline gazetteer and a guard for external providers.

No external provider is included or called. A host that adds one implements
:class:`Geocoder` and wraps it in :class:`GuardedGeocoder`, which stays disabled
until enabled, removes private fields from the query, and applies a timeout, a
minimum request interval and the provider's caching rule.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from .address import AddressParts, LandmarkRelation, name_key, name_similarity, postal_key
from .contracts import (
    Code,
    ReasonCode,
    aware,
    coordinate,
    finite,
    identifier,
    non_negative,
    positive,
)


class ResolutionLevel(Code):
    """How precise a place is. Only ``FINE_LEVELS`` can judge a doorstep pin."""

    ENTRANCE = "entrance"
    BUILDING = "building"
    SOCIETY = "society"
    LANDMARK = "landmark"
    STREET = "street"
    LOCALITY = "locality"
    POSTAL_CODE = "postal_code"
    CITY = "city"


FINE_LEVELS = frozenset(
    {ResolutionLevel.ENTRANCE, ResolutionLevel.BUILDING, ResolutionLevel.SOCIETY}
)


@dataclass(frozen=True, slots=True, repr=False)
class GeocodeQuery:
    """The only address content that may leave the host: no unit, house or raw text."""

    society: str | None = None
    street: str | None = None
    sector: str | None = None
    locality: str | None = None
    city: str | None = None
    state: str | None = None
    postal_code: str | None = None
    landmarks: tuple[tuple[LandmarkRelation, str], ...] = ()

    def __repr__(self) -> str:
        return "GeocodeQuery(text=redacted)"

    @classmethod
    def from_address(cls, address: AddressParts) -> GeocodeQuery:
        return cls(
            address.society,
            address.street,
            address.sector,
            address.locality,
            address.city,
            address.state,
            address.postal_code,
            tuple((item.relation, item.text) for item in address.landmarks),
        )


@dataclass(frozen=True, slots=True, repr=False)
class GeocodeCandidate:
    """One possible place. ``radius_m`` bounds the place around its point.

    ``footprint`` is an optional (latitude, longitude) polygon. ``match_score`` is
    a text-match score, not a probability.
    """

    place_id: str
    level: ResolutionLevel
    latitude: float
    longitude: float
    radius_m: float
    match_score: float
    matched_fields: tuple[str, ...]
    source: str
    observed_at: datetime
    footprint: tuple[tuple[float, float], ...] | None = None
    postal_code: str | None = None
    street: str | None = None
    conflicts: tuple[str, ...] = ()
    fuzzy: bool = False

    _private_fields = ("latitude", "longitude", "footprint")

    def __post_init__(self) -> None:
        identifier(self.place_id, "place_id")
        identifier(self.source, "source")
        coordinate(self.latitude, self.longitude)
        positive(self.radius_m, "radius_m")
        if not 0 <= finite(self.match_score, "match_score") <= 1:
            raise ValueError("match_score must be between 0 and 1")
        object.__setattr__(self, "level", ResolutionLevel(self.level))
        aware(self.observed_at, "observed_at")
        if self.footprint is not None:
            ring = tuple(coordinate(lat, lon) for lat, lon in self.footprint)
            if len(ring) < 3:
                raise ValueError("A footprint needs at least three vertices")
            object.__setattr__(self, "footprint", ring)

    def __repr__(self) -> str:
        return f"GeocodeCandidate(level={self.level}, place=redacted)"


@runtime_checkable
class Geocoder(Protocol):
    """Returns every plausible place, best first; an empty result is a valid answer."""

    attribution: str

    def geocode(self, query: GeocodeQuery) -> Sequence[GeocodeCandidate]:
        """Look up ``query`` without retaining it."""


@dataclass(frozen=True, slots=True, repr=False)
class PlaceRecord:
    """One gazetteer entry supplied by the host application."""

    place_id: str
    name: str
    level: ResolutionLevel
    latitude: float
    longitude: float
    radius_m: float
    source: str
    observed_at: datetime
    aliases: tuple[str, ...] = ()
    footprint: tuple[tuple[float, float], ...] | None = None
    street: str | None = None
    locality: str | None = None
    city: str | None = None
    postal_code: str | None = None

    def __repr__(self) -> str:
        return f"PlaceRecord(level={ResolutionLevel(self.level)}, place=redacted)"


class LocalGazetteer:
    """Offline geocoder over a small in-memory list of places.

    A named society or landmark is matched on its name. Street, locality, city and
    postal code then raise or lower the score, and disagreements are reported in
    ``conflicts`` instead of being hidden.
    """

    def __init__(
        self,
        records: Iterable[PlaceRecord],
        *,
        attribution: str,
        min_similarity: float = 0.86,
    ) -> None:
        self.records = tuple(sorted(records, key=lambda r: r.place_id))
        if len({r.place_id for r in self.records}) != len(self.records):
            raise ValueError("place_id values must be unique")
        self.attribution = identifier(attribution, "attribution")
        self.min_similarity = min_similarity

    def __repr__(self) -> str:
        return f"LocalGazetteer(records={len(self.records)})"

    @property
    def localities(self) -> dict[str, str]:
        """Locality names and aliases for :func:`parse_address`."""
        return {
            name_key(name): record.name
            for record in self.records
            if ResolutionLevel(record.level) is ResolutionLevel.LOCALITY
            for name in (record.name, *record.aliases)
        }

    def _name_score(self, record: PlaceRecord, text: str) -> float:
        return max(name_similarity(text, name) for name in (record.name, *record.aliases))

    def geocode(self, query: GeocodeQuery) -> list[GeocodeCandidate]:
        wanted: list[tuple[str, str, frozenset[ResolutionLevel]]] = []
        if query.society:
            wanted.append(
                (
                    "society",
                    query.society,
                    frozenset({ResolutionLevel.SOCIETY, ResolutionLevel.BUILDING}),
                )
            )
        for name, level in (
            ("street", ResolutionLevel.STREET),
            ("locality", ResolutionLevel.LOCALITY),
            ("postal_code", ResolutionLevel.POSTAL_CODE),
            ("city", ResolutionLevel.CITY),
        ):
            value = getattr(query, name)
            if value:
                wanted.append((name, value, frozenset({level})))
        wanted.extend(
            ("landmark", text, frozenset({ResolutionLevel.LANDMARK}))
            for _, text in query.landmarks
        )
        found = []
        for field, text, levels in wanted:
            for record in self.records:
                if ResolutionLevel(record.level) not in levels:
                    continue
                similarity = self._name_score(record, text)
                if similarity < self.min_similarity:
                    continue
                found.append(self._candidate(record, field, similarity, query))
        order = {level: index for index, level in enumerate(ResolutionLevel)}
        found.sort(key=lambda c: (order[c.level], -c.match_score, c.place_id))
        return found

    @staticmethod
    def _candidate(
        record: PlaceRecord, field: str, similarity: float, query: GeocodeQuery
    ) -> GeocodeCandidate:
        matched = [field]
        conflicts: list[str] = []
        for name in ("street", "locality", "city", "postal_code"):
            asked, known = getattr(query, name), getattr(record, name)
            if name == field or not asked or not known:
                continue
            same = (
                postal_key(asked) == postal_key(known) if name == "postal_code"
                else name_similarity(asked, known) >= 0.86
            )
            (matched if same else conflicts).append(name)
        score = similarity * (0.7 + 0.1 * min(3, len(matched) - 1)) - 0.15 * len(conflicts)
        return GeocodeCandidate(
            record.place_id,
            record.level,
            record.latitude,
            record.longitude,
            record.radius_m,
            max(0.0, min(1.0, score)),
            tuple(matched),
            record.source,
            record.observed_at,
            record.footprint,
            record.postal_code,
            record.street,
            tuple(conflicts),
            similarity < 1.0,
        )


class GeocodeStatus(Code):
    OK = "ok"
    DISABLED = "disabled"
    RATE_LIMITED = "rate_limited"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class GeocodeOutcome:
    status: GeocodeStatus
    candidates: tuple[GeocodeCandidate, ...] = ()
    attribution: str = ""
    from_cache: bool = False

    @property
    def reasons(self) -> tuple[ReasonCode, ...]:
        if self.status is GeocodeStatus.OK:
            return ()
        return (ReasonCode.GEOCODER_UNAVAILABLE,)


class GuardedGeocoder:
    """Opt-in wrapper that keeps an external provider within declared limits.

    ``cache_ttl_s=None`` disables caching, which some providers' terms require.
    A provider call that exceeds ``timeout_s`` is abandoned on a daemon thread;
    providers should also set their own network timeout.
    """

    def __init__(
        self,
        provider: Geocoder,
        *,
        enabled: bool = False,
        timeout_s: float = 2.0,
        min_interval_s: float = 1.0,
        cache_ttl_s: float | None = None,
        cache_size: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.enabled = enabled is True
        self.timeout_s = positive(timeout_s, "timeout_s")
        self.min_interval_s = non_negative(min_interval_s, "min_interval_s")
        self.cache_ttl_s = None if cache_ttl_s is None else positive(cache_ttl_s, "cache_ttl_s")
        if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 1:
            raise ValueError("cache_size must be a positive integer")
        self.cache_size = cache_size
        self._clock = clock
        self._last_call: float | None = None
        self._cache: OrderedDict[GeocodeQuery, tuple[float, tuple[GeocodeCandidate, ...]]]
        self._cache = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def lookup(self, address: AddressParts | GeocodeQuery) -> GeocodeOutcome:
        """Query the provider; unit numbers and raw text are never passed on."""
        query = address if isinstance(address, GeocodeQuery) else GeocodeQuery.from_address(address)
        if not self.enabled:
            return GeocodeOutcome(GeocodeStatus.DISABLED)
        now = self._clock()
        cached = self._cache.get(query)
        if cached is not None and self.cache_ttl_s is not None:
            if now - cached[0] < self.cache_ttl_s:
                return GeocodeOutcome(
                    GeocodeStatus.OK, cached[1], self.provider.attribution, from_cache=True
                )
            del self._cache[query]
        if self._last_call is not None and now - self._last_call < self.min_interval_s:
            return GeocodeOutcome(GeocodeStatus.RATE_LIMITED)
        self._last_call = now
        results: queue.Queue[tuple[GeocodeCandidate, ...] | None] = queue.Queue(maxsize=1)

        def call() -> None:
            # Provider errors may quote the query, so only the failure is kept.
            try:
                results.put(tuple(self.provider.geocode(query)))
            except Exception:  # noqa: BLE001
                results.put(None)

        threading.Thread(target=call, daemon=True).start()
        try:
            candidates = results.get(timeout=self.timeout_s)
        except queue.Empty:
            return GeocodeOutcome(GeocodeStatus.TIMED_OUT)
        if candidates is None:
            return GeocodeOutcome(GeocodeStatus.FAILED)
        if self.cache_ttl_s is not None:
            self._cache[query] = (now, candidates)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return GeocodeOutcome(GeocodeStatus.OK, candidates, self.provider.attribution)
