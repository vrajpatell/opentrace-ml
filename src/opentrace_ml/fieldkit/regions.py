"""Areas of interest. Boxes are planning extents, not administrative boundaries."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..lastmile.contracts import coordinate, identifier
from ..world import utm_epsg


@dataclass(frozen=True, slots=True)
class GeoBox:
    """WGS84 box in GeoJSON order: west, south, east, north.

    It may not cross 180°. Cover Fiji or Chukotka with one box on each side.
    """

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        coordinate(self.south, self.west)
        coordinate(self.north, self.east)
        if self.west >= self.east or self.south >= self.north:
            raise ValueError("A box needs west < east and south < north")

    @classmethod
    def parse(cls, text: str) -> GeoBox:
        """Read ``west,south,east,north``."""
        parts = text.split(",")
        if len(parts) != 4:
            raise ValueError("A box is written west,south,east,north")
        try:
            west, south, east, north = (float(p) for p in parts)
        except ValueError:
            raise ValueError("A box is written west,south,east,north") from None
        return cls(west, south, east, north)

    def contains(self, latitude: float, longitude: float) -> bool:
        return self.south <= latitude <= self.north and self.west <= longitude <= self.east

    def intersects(self, other: GeoBox) -> bool:
        return (
            self.west <= other.east and other.west <= self.east
            and self.south <= other.north and other.south <= self.north
        )

    def as_list(self) -> list[float]:
        return [self.west, self.south, self.east, self.north]

    def tiles(self, rows: int, columns: int) -> Iterator[GeoBox]:
        """Split into equal parts, for bounded-memory work."""
        if rows < 1 or columns < 1:
            raise ValueError("rows and columns must be positive")
        height, width = (self.north - self.south) / rows, (self.east - self.west) / columns
        for r in range(rows):
            for c in range(columns):
                yield GeoBox(
                    self.west + c * width, self.south + r * height,
                    self.west + (c + 1) * width, self.south + (r + 1) * height,
                )


@dataclass(frozen=True, slots=True)
class Region:
    """A named city extent with its country and local clock."""

    region_id: str
    name: str
    box: GeoBox
    country: str
    timezone: str

    def __post_init__(self) -> None:
        identifier(self.region_id, "region_id")

    @property
    def utm_epsg(self) -> int:
        """The metric system used for checks, from the middle of the box."""
        return utm_epsg(
            (self.box.south + self.box.north) / 2, (self.box.west + self.box.east) / 2
        )


#: Shortcuts only: any place works with a box, a country and a time zone. The list
#: holds the first test cities and the cities proposed for a worldwide benchmark.
REGIONS: dict[str, Region] = {
    key: Region(key, name, GeoBox(*box), country, timezone)
    for key, name, country, timezone, box in (
        ("ahmedabad", "Ahmedabad", "IN", "Asia/Kolkata", (72.46, 22.92, 72.71, 23.14)),
        ("auckland", "Auckland", "NZ", "Pacific/Auckland", (174.70, -36.93, 174.84, -36.81)),
        ("bangkok", "Bangkok", "TH", "Asia/Bangkok", (100.44, 13.68, 100.62, 13.82)),
        ("bengaluru", "Bengaluru", "IN", "Asia/Kolkata", (77.46, 12.83, 77.78, 13.14)),
        ("bogota", "Bogotá", "CO", "America/Bogota", (-74.15, 4.56, -74.02, 4.75)),
        ("delhi", "Delhi", "IN", "Asia/Kolkata", (76.83, 28.40, 77.35, 28.89)),
        ("dubai", "Dubai", "AE", "Asia/Dubai", (55.12, 25.05, 55.38, 25.30)),
        ("hyderabad", "Hyderabad", "IN", "Asia/Kolkata", (78.24, 17.20, 78.65, 17.60)),
        ("jakarta", "Jakarta", "ID", "Asia/Jakarta", (106.75, -6.28, 106.92, -6.10)),
        ("lagos", "Lagos", "NG", "Africa/Lagos", (3.30, 6.40, 3.50, 6.62)),
        ("london", "London", "GB", "Europe/London", (-0.24, 51.45, 0.02, 51.57)),
        ("mumbai", "Mumbai", "IN", "Asia/Kolkata", (72.77, 18.89, 73.00, 19.28)),
        ("nairobi", "Nairobi", "KE", "Africa/Nairobi", (36.72, -1.36, 36.92, -1.21)),
        ("new_york", "New York", "US", "America/New_York", (-74.03, 40.68, -73.90, 40.83)),
        ("paris", "Paris", "FR", "Europe/Paris", (2.25, 48.81, 2.42, 48.91)),
        ("phoenix", "Phoenix", "US", "America/Phoenix", (-112.15, 33.40, -111.95, 33.55)),
        ("pune", "Pune", "IN", "Asia/Kolkata", (73.72, 18.41, 73.99, 18.64)),
        ("riyadh", "Riyadh", "SA", "Asia/Riyadh", (46.60, 24.60, 46.80, 24.80)),
        ("sao_paulo", "São Paulo", "BR", "America/Sao_Paulo", (-46.72, -23.62, -46.58, -23.51)),
        ("seoul", "Seoul", "KR", "Asia/Seoul", (126.92, 37.48, 127.08, 37.60)),
        ("sydney", "Sydney", "AU", "Australia/Sydney", (151.15, -33.94, 151.28, -33.82)),
        ("tokyo", "Tokyo", "JP", "Asia/Tokyo", (139.68, 35.63, 139.82, 35.74)),
        ("vadodara", "Vadodara", "IN", "Asia/Kolkata", (73.10, 22.23, 73.27, 22.38)),
    )
}


def region(region_id: str) -> Region:
    try:
        return REGIONS[region_id]
    except KeyError:
        raise ValueError(f"Unknown region; choose one of {', '.join(sorted(REGIONS))}") from None
