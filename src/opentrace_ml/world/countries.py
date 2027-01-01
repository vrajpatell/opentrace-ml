"""The table behind :mod:`opentrace_ml.world`."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

#: Names people write in addresses, next to the English name in the table.
_OTHER_NAMES = {
    "usa": "US", "u.s.a.": "US", "united states of america": "US", "uk": "GB", "u.k.": "GB",
    "great britain": "GB", "england": "GB", "scotland": "GB", "wales": "GB", "uae": "AE",
    "united arab emirates": "AE", "भारत": "IN", "ભારત": "IN", "日本": "JP", "대한민국": "KR",
    "korea": "KR", "republic of korea": "KR", "deutschland": "DE", "españa": "ES",
    "brasil": "BR", "italia": "IT", "méxico": "MX", "colombia": "CO", "türkiye": "TR",
    "turkey": "TR", "ประเทศไทย": "TH", "中国": "CN", "hong kong": "HK", "macau": "MO",
    "côte d'ivoire": "CI", "ivory coast": "CI", "viet nam": "VN", "czech republic": "CZ",
    "السعودية": "SA", "الإمارات": "AE",
}


class CurrencyError(ValueError):
    """Not a current ISO 4217 code."""


@dataclass(frozen=True, slots=True)
class Country:
    """One country or territory. ``None`` and empty tuples mean *not known*.

    ``timezones`` holds one name when the whole country shares a clock, else all of them.
    """

    code: str
    name: str
    currencies: tuple[str, ...]
    timezones: tuple[str, ...]
    languages: tuple[str, ...]
    postal_pattern: str | None
    drives_on_left: bool
    road_unit: str

    @property
    def timezone(self) -> str | None:
        """The country's clock, or ``None`` when it depends on where you are."""
        return self.timezones[0] if len(self.timezones) == 1 else None

    @property
    def currency(self) -> str | None:
        return self.currencies[0] if self.currencies else None

    def is_postal_code(self, text: str) -> bool:
        """Whether ``text`` has this country's format. It may still not exist."""
        pattern = self.postal_pattern
        return (
            pattern is not None and isinstance(text, str) and text.isascii()
            and re.fullmatch(pattern, text.strip().upper()) is not None
        )


@lru_cache(maxsize=1)
def _tables() -> dict:
    return json.loads(Path(__file__).with_name("countries.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def countries() -> MappingProxyType[str, Country]:
    """Every known country by ISO 3166-1 alpha-2 code."""
    return MappingProxyType({
        code: Country(
            code, item["name"], tuple(item["currencies"]), tuple(item["timezones"]),
            tuple(item["languages"]), item["postal"], item["left"],
            "mi" if item["miles"] else "km",
        )
        for code, item in _tables()["countries"].items()
    })


def country(code: str) -> Country:
    """Look up a two-letter country code, such as ``"JP"``."""
    found = countries().get(code.upper()) if isinstance(code, str) else None
    if found is None:
        raise ValueError("country must be a two-letter ISO 3166-1 code, such as 'JP'")
    return found


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    return {**{c.name.casefold(): code for code, c in countries().items()}, **_OTHER_NAMES}


def country_named_in(address: str) -> str | None:
    """The country written at the very end of an address, if there is one.

    Only the last line or comma-separated part counts: "Georgia" and "Jordan" are also
    a state and a name. "Georgia" is not read as a country for that reason.
    """
    last = re.split(r"[,;\n،、]+", address.strip(" .,;\n"))[-1].strip(" .").casefold()
    return None if last == "georgia" else _names().get(last)


def minor_units(currency: str) -> int:
    """Digits after the decimal point: 2 for USD and INR, 0 for JPY, 3 for KWD."""
    digits = _tables()["currencies"].get(currency) if isinstance(currency, str) else None
    if digits is None:
        raise CurrencyError("currency must be a current ISO 4217 code, such as 'USD'")
    return digits


def format_money(amount_minor: int, currency: str) -> str:
    """Exact text with the ISO code, as in ``USD 12.50``, ``JPY 500`` or ``KWD 1.250``."""
    digits = minor_units(currency)
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise TypeError("amount_minor must be an integer")
    whole, rest = divmod(abs(amount_minor), 10**digits)
    sign = "-" if amount_minor < 0 else ""
    return f"{currency} {sign}{whole}" + (f".{rest:0{digits}d}" if digits else "")


def utm_epsg(latitude: float, longitude: float) -> int:
    """EPSG code of the WGS84 UTM zone for a place, anywhere between 80° S and 84° N."""
    if not (math.isfinite(latitude) and math.isfinite(longitude) and -180 <= longitude <= 180):
        raise ValueError("latitude and longitude must be degrees")
    if not -80 <= latitude <= 84:
        raise ValueError("UTM does not cover the polar regions")
    zone = min(60, int((longitude + 180) // 6) + 1)
    return (32600 if latitude >= 0 else 32700) + zone
