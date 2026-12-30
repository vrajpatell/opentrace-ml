"""Areas of interest. Boxes are planning extents, not administrative boundaries."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..lastmile.contracts import coordinate, identifier


@dataclass(frozen=True, slots=True)
class GeoBox:
    """WGS84 box in GeoJSON order: west, south, east, north. It may not cross 180°."""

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
    """A named city extent. ``utm_epsg`` is the metric system used for checks."""

    region_id: str
    name: str
    box: GeoBox
    utm_epsg: int

    def __post_init__(self) -> None:
        identifier(self.region_id, "region_id")


REGIONS: dict[str, Region] = {
    r.region_id: r
    for r in (
        Region("vadodara", "Vadodara, Gujarat", GeoBox(73.10, 22.23, 73.27, 22.38), 32643),
        Region("ahmedabad", "Ahmedabad, Gujarat", GeoBox(72.46, 22.92, 72.71, 23.14), 32643),
        Region("bengaluru", "Bengaluru, Karnataka", GeoBox(77.46, 12.83, 77.78, 13.14), 32643),
        Region("mumbai", "Mumbai, Maharashtra", GeoBox(72.77, 18.89, 73.00, 19.28), 32643),
        Region("hyderabad", "Hyderabad, Telangana", GeoBox(78.24, 17.20, 78.65, 17.60), 32644),
        Region("pune", "Pune, Maharashtra", GeoBox(73.72, 18.41, 73.99, 18.64), 32643),
        Region("delhi", "Delhi", GeoBox(76.83, 28.40, 77.35, 28.89), 32643),
    )
}


def region(region_id: str) -> Region:
    try:
        return REGIONS[region_id]
    except KeyError:
        raise ValueError(f"Unknown region; choose one of {', '.join(sorted(REGIONS))}") from None
