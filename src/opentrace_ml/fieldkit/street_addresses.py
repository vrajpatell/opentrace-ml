"""Street addresses learned from public business listings.

Openly licensed address registers cover few cities, but shops publish where they are.
When at least two listings give the same number and street and stand close together,
their median is kept as one address point. Nothing else of a listing is kept, and an
address that only one listing gives is dropped, as it may be somebody's home.

Agreement is not accuracy: two listings may have copied the same wrong position. Answers
built on these points therefore say that the position comes from listings.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from ..lastmile._geometry import LatLon, distance_m
from ..lastmile.address import name_key, normalize_text, postal_key
from ..lastmile.contracts import coordinate

_ORDINALS = {
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th",
    "sixth": "6th", "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th",
    "eleventh": "11th", "twelfth": "12th", "w": "west", "e": "east", "n": "north", "s": "south",
}
_UNIT = re.compile(
    r"(?:[#,]|\s(?:ste|suite|fl|flr|floor|rm|room|unit|apt|level|lvl|\d+(?:st|nd|rd|th)?\s"
    r"(?:fl|floor))\b).*$", re.IGNORECASE,
)
_NUMBER = r"\d+[a-z]?(?:-\d+[a-z]?)?"
_NUMBER_FIRST = re.compile(rf"({_NUMBER})\s+(.+)", re.IGNORECASE)
_NUMBER_LAST = re.compile(rf"(.+?)\s+({_NUMBER})", re.IGNORECASE)
#: "3/56 Clarence St" and "Level 3/56 Clarence St": a unit before the house number.
_UNIT_SLASH = re.compile(r"^[^/]*/\s*(?=\d)")
#: "Jalan Thamrin No. 1" and "Rua Augusta nº 20": a word before the number.
_NUMBER_WORD = re.compile(r"\b(?:no\.?|n[º°]|num\.?)\s*(?=\d)", re.IGNORECASE)
#: Colombia: "Calle 26 # 59-41" is on Calle 26, past the corner with 59, at 41 m.
_CROSS_STREET = re.compile(
    r"(.+?\d+\s*[a-z]?(?:\s*bis)?)\s*(?:#|no\.?)\s*(\d+\s*[a-z]?)\s*-\s*(\d+).*", re.IGNORECASE
)
_NOT_STREETS = frozenset(
    ["flat", "unit", "floor", "room", "apartment", "suite", "level", "office", "shop", "sala", "conjunto", "conj", "andar", "loja", "box"]
)
#: Short street words that mean something else in another country.
_LOCAL_WORDS = {
    "BR": {"r": "rua", "al": "alameda", "avenida": "avenue", "pca": "praca"},
    "PT": {"r": "rua", "avenida": "avenue", "pca": "praca"},
    "FR": {"r": "rue", "bd": "boulevard", "pl": "place"},
    "ES": {"c": "calle", "avenida": "avenue", "avda": "avenue"},
    "CO": {"cl": "calle", "cll": "calle", "cra": "carrera", "kr": "carrera", "cr": "carrera"},
    "ID": {"jl": "jalan", "jln": "jalan"},
    "MX": {"avenida": "avenue"},
    "IT": {"v": "via", "p": "piazza"},
}
#: A Japanese block address such as 銀座4丁目12-15: town, chome, block and house.
_BLOCK = re.compile(
    r"(?P<town>[^\d\s,、〒-]+?)(?P<a>\d+)(?:丁目|-)(?P<b>\d+)(?:番地?|-)?(?:の)?(?P<c>\d+)?"
)
_WIDER = re.compile(r"^(?:.{2,3}?[都道府県])?(?:.{1,5}?[市郡])?(?:.{1,4}?区)?")
_DASHES = re.compile("[‐‑‒–—−ー]")


def street_key(text: str, country: str | None) -> str | None:
    """``"350 Fifth Avenue"`` and ``"350 5th Ave Ste 300"`` both give ``350|5th avenue``.

    ``text`` is one address line without its city. Returns None unless it holds exactly
    a house number and a street. India is not covered: its addresses name societies.
    """
    text = normalize_text(text)
    if country == "IN":
        return None
    if country == "JP":
        found = _BLOCK.search(_DASHES.sub("-", text))
        if found is None or found["c"] is None:
            return None
        town = _WIDER.sub("", found["town"])
        return f"{town}|{found['a']}-{found['b']}-{found['c']}" if town else None
    if country in ("AU", "NZ"):
        text = _UNIT_SLASH.sub("", text)
    if country == "CO" and (crossing := _CROSS_STREET.fullmatch(text)) is not None:
        corner = crossing[2].replace(" ", "").casefold()
        return f"{corner}-{crossing[3]}|{name_key(crossing[1], _LOCAL_WORDS['CO'])}"
    line = _UNIT.sub("", _NUMBER_WORD.sub("", text)).strip()
    first, last = _NUMBER_FIRST.fullmatch(line), _NUMBER_LAST.fullmatch(line)
    if first is not None:
        number, street = first[1], first[2]
    elif last is not None:
        number, street = last[2], last[1]
    else:
        return None
    words = [
        _ORDINALS.get(w, w) for w in name_key(street, _LOCAL_WORDS.get(country or "")).split()
    ]
    if sum(c.isalpha() for c in "".join(words)) < 3 or _NOT_STREETS & set(words):
        return None
    return f"{number.casefold()}|{' '.join(words)}"


def address_keys(text: str, country: str | None) -> list[str]:
    """Keys of every comma-separated part that looks like a street address."""
    parts = [p.strip() for p in re.split(r"[,\n;、]|\s[-–]\s", text)]
    # "Avenida Paulista, 1578" keeps its number in a part of its own.
    parts += [f"{a} {b}" for a, b in pairwise(parts) if b.isdigit() and not a[:1].isdigit()]
    found = [street_key(p, country) for p in parts if p]
    return list(dict.fromkeys(k for k in found if k is not None))


def _area(postal: str | None, country: str | None) -> str:
    """The part of a postal code that listings usually get right."""
    if not postal:
        return ""
    if country == "GB":
        return postal_key(postal.split()[0]) if " " in postal.strip() else postal_key(postal)[:-3]
    return postal_key(postal)[:5] if country == "US" else postal_key(postal)


@dataclass(frozen=True, slots=True)
class AddressPoint:
    """One address on which several listings agree."""

    key: str
    #: Postal area, or an empty string when the listings gave none.
    area: str
    latitude: float
    longitude: float
    listings: int

    def __post_init__(self) -> None:
        coordinate(self.latitude, self.longitude)

    @property
    def address_id(self) -> str:
        """Opaque, so that logs and responses do not repeat the address."""
        text = f"{self.key}|{self.area}".encode()
        return f"address:{hashlib.sha256(text).hexdigest()[:16]}"


def from_listings(
    listings: Iterable[tuple[str, str | None, LatLon]], country: str | None,
    *, min_listings: int = 2, max_spread_m: float = 100.0,
) -> list[AddressPoint]:
    """Group ``(address line, postal code, position)`` into agreed address points."""
    groups: dict[tuple[str, str], list[LatLon]] = {}
    for line, postal, position in listings:
        for key in address_keys(line, country):
            groups.setdefault((key, _area(postal, country)), []).append(position)
    found = []
    for (key, area), positions in sorted(groups.items()):
        middle = (
            statistics.median(p[0] for p in positions), statistics.median(p[1] for p in positions)
        )
        close = sum(distance_m(p, middle) <= max_spread_m for p in positions)
        # One stray listing among many is noise; a split group is no agreement.
        if close >= min_listings and close >= 0.8 * len(positions):
            found.append(AddressPoint(key, area, *middle, close))
    return found


class StreetIndex:
    """Find the one address point that a written address means."""

    def __init__(self, points: Iterable[AddressPoint], country: str | None) -> None:
        self._country = country
        self._by_key: dict[str, list[AddressPoint]] = {}
        for point in points:
            self._by_key.setdefault(point.key, []).append(point)

    def find(self, text: str, postal_code: str | None) -> AddressPoint | None:
        """The agreed point, or None when there is none or several differ."""
        area = _area(postal_code, self._country)
        found = [
            p for key in address_keys(text, self._country) for p in self._by_key.get(key, ())
            if not area or p.area in (area, "")
        ]
        if not found:
            return None
        best = max(found, key=lambda p: (p.area == area, p.listings, p.address_id))
        here = (best.latitude, best.longitude)
        apart = any(distance_m(here, (p.latitude, p.longitude)) > 150 for p in found)
        return None if apart else best


__all__ = ["AddressPoint", "StreetIndex", "address_keys", "from_listings", "street_key"]
