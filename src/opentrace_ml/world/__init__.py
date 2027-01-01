"""Country facts that the rest of the library used to assume.

Postal-code formats, currencies with their minor units, time zones, driving side and
road units for 247 countries and territories, in one small offline table built from
Unicode CLDR and the IANA time-zone database by ``scripts/world/build_countries.py``.

Nothing here guesses. A country with several clocks has no single time zone, and an
unknown country has no defaults at all.
"""

from .countries import (
    Country,
    CurrencyError,
    countries,
    country,
    country_named_in,
    format_money,
    minor_units,
    utm_epsg,
)

__all__ = [
    "Country", "CurrencyError", "countries", "country", "country_named_in", "format_money",
    "minor_units", "utm_epsg",
]
