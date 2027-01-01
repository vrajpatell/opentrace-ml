"""Conversions between WGS84 and the metric systems map data commonly uses.

Everything in fieldkit stores WGS84. UTM (Krüger series, sub-millimetre inside a
zone) and Web Mercator (EPSG:3857) are supported so inputs can be converted once,
at the edge. Web Mercator metres are stretched and must not be used as distances.
"""

from __future__ import annotations

import math

from ..lastmile.contracts import coordinate, finite

_A = 6_378_137.0
_F = 1 / 298.257223563
_K0 = 0.9996
_N = _F / (2 - _F)
_RADIUS = _A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16,
    13 * _N**2 / 48 - 3 * _N**3 / 5,
    61 * _N**3 / 240,
)
_BETA = (
    _N / 2 - 2 * _N**2 / 3 + 37 * _N**3 / 96,
    _N**2 / 48 + _N**3 / 15,
    17 * _N**3 / 480,
)
_DELTA = (
    2 * _N - 2 * _N**2 / 3 - 2 * _N**3,
    7 * _N**2 / 3 - 8 * _N**3 / 5,
    56 * _N**3 / 15,
)
_MERCATOR_LIMIT = math.degrees(2 * math.atan(math.exp(math.pi)) - math.pi / 2)


def _zone(epsg: int) -> tuple[float, float]:
    """Central meridian in degrees and false northing of a WGS84 UTM zone."""
    zone, south = epsg % 100, epsg // 100 == 327
    if epsg // 100 not in (326, 327) or not 1 <= zone <= 60:
        raise ValueError("Only EPSG:4326, EPSG:3857 and WGS84 UTM zones are supported")
    return zone * 6.0 - 183.0, 10_000_000.0 if south else 0.0


def from_wgs84(latitude: float, longitude: float, epsg: int) -> tuple[float, float]:
    """Easting and northing (or longitude and latitude for EPSG:4326)."""
    lat, lon = coordinate(latitude, longitude)
    if epsg == 4326:
        return lon, lat
    if epsg == 3857:
        if abs(lat) > _MERCATOR_LIMIT:
            raise ValueError("Web Mercator does not cover the poles")
        return (
            _A * math.radians(lon),
            _A * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)),
        )
    meridian, false_northing = _zone(epsg)
    phi, away = math.radians(lat), math.radians(math.remainder(lon - meridian, 360))
    if abs(away) > math.radians(10):
        raise ValueError("The point is too far from this UTM zone")
    c = 2 * math.sqrt(_N) / (1 + _N)
    t = math.sinh(math.atanh(math.sin(phi)) - c * math.atanh(c * math.sin(phi)))
    xi = math.atan2(t, math.cos(away))
    eta = math.atanh(math.sin(away) / math.hypot(1, t))
    east = eta + sum(
        a * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, a in enumerate(_ALPHA, 1)
    )
    north = xi + sum(
        a * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, a in enumerate(_ALPHA, 1)
    )
    return 500_000.0 + _K0 * _RADIUS * east, false_northing + _K0 * _RADIUS * north


def to_wgs84(x: float, y: float, epsg: int) -> tuple[float, float]:
    """Latitude and longitude of a point in ``epsg``."""
    finite(x, "x")
    finite(y, "y")
    if epsg == 4326:
        return coordinate(y, x)
    if epsg == 3857:
        return coordinate(
            math.degrees(2 * math.atan(math.exp(y / _A)) - math.pi / 2), math.degrees(x / _A)
        )
    meridian, false_northing = _zone(epsg)
    xi = (y - false_northing) / (_K0 * _RADIUS)
    eta = (x - 500_000.0) / (_K0 * _RADIUS)
    xi_, eta_ = xi, eta
    for j, b in enumerate(_BETA, 1):
        xi_ -= b * math.sin(2 * j * xi) * math.cosh(2 * j * eta)
        eta_ -= b * math.cos(2 * j * xi) * math.sinh(2 * j * eta)
    chi = math.asin(math.sin(xi_) / math.cosh(eta_))
    phi = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
    away = math.atan2(math.sinh(eta_), math.cos(xi_))
    return coordinate(math.degrees(phi), math.remainder(meridian + math.degrees(away), 360))
