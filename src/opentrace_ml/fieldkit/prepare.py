"""Turn raw layers into a versioned dataset. Everything here runs offline."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from datetime import timezone as tz
from pathlib import Path

from ..lastmile._geometry import LatLon, point_in_polygon
from ..world import country as country_facts
from . import overture_layers
from .builder import RoadRecord, build_network, find_compounds
from .dataset import Dataset
from .google_buildings import DetectedBuilding
from .layers import Building, BuildingLayer, Compound, MapArea, MapPlace
from .manifest import DatasetManifest, Source
from .osm import read_osm, to_layers
from .regions import GeoBox
from .street_addresses import from_listings

PIPELINE_VERSION = "1"
ODBL = ("ODbL-1.0", "https://opendatacommons.org/licenses/odbl/1-0/")
_LIMITS = (
    "Turn restrictions are sparse, so no route through this data can be confirmed as legal",
    "Compounds are inferred from access tags and gates, not surveyed",
    "Divided roads are inferred from parallel one-way carriageways",
)


def merge_buildings(
    mapped: Iterable[Building], detected: Iterable[Building], *, min_confidence: float = 0.65
) -> list[Building]:
    """Add detections that no mapped outline already covers.

    Both outlines keep their own source, so a result can say which it used. Two
    outlines are the same building when either centre lies inside the other.
    """
    base = list(mapped)
    index = BuildingLayer.build(base)
    added = []
    for item in detected:
        if item.confidence is not None and item.confidence < min_confidence:
            continue
        centre = item.centre
        near = index.within(*centre, 25.0)
        if any(gap == 0 or point_in_polygon(b.centre, item.ring) for b, gap in near):
            continue
        added.append(item)
    return base + added


def from_detections(items: Iterable[DetectedBuilding]) -> list[Building]:
    """Google detections keyed by plus code, which is unique per building."""
    found: dict[str, Building] = {}
    for item in items:
        for number, ring in enumerate(item.rings):
            key = f"google:{item.plus_code}" + (f"#{number}" if number else "")
            points = tuple((lat, lon) for lon, lat in ring)
            if points[0] == points[-1]:
                points = points[:-1]
            if len(points) >= 3 and key not in found:
                found[key] = Building(key, points, "Google Open Buildings", item.confidence)
    return list(found.values())


def _named(compounds: Sequence[Compound], areas: Sequence[MapArea], centres: Mapping[str, LatLon]
           ) -> list[Compound]:
    """Name a compound after the named area that holds most of its buildings."""
    named = [a for a in areas if a.name and a.kind == "residential"]
    result = []
    for compound in compounds:
        votes = Counter(
            area.name for area in named for b in compound.building_ids
            if area.contains(*centres[b])
        )
        top = votes.most_common(1)
        good = top and top[0][1] * 2 > len(compound.building_ids)
        result.append(replace(compound, name=top[0][0]) if good else compound)
    return result


def _clip_roads(records: Iterable[RoadRecord], box: GeoBox) -> list[RoadRecord]:
    """Roads with any vertex inside; they keep their full length and end nodes."""
    return [r for r in records if any(box.contains(*p) for p in r.line)]


def _version(paths: Sequence[Path], box: GeoBox) -> str:
    digest = hashlib.sha256(f"{PIPELINE_VERSION}|{box.as_list()}".encode())
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:12]


def overture_source(release: str, retrieved_at: str) -> Source:
    return Source(
        "Overture Maps (transportation, buildings, base)", release, *ODBL,
        "© OpenStreetMap contributors, Overture Maps Foundation",
        "https://docs.overturemaps.org/attribution/", retrieved_at,
        "Buildings include Google Open Buildings and Microsoft detections, released under ODbL",
    )


def places_source(release: str, retrieved_at: str) -> Source:
    return Source(
        "Overture Maps (places)", release, "CDLA-Permissive-2.0 AND Apache-2.0 AND CC0-1.0",
        "https://docs.overturemaps.org/attribution/",
        "Overture Maps Foundation; Meta, Microsoft, Foursquare, AllThePlaces",
        "https://docs.overturemaps.org/guides/places/", retrieved_at,
        "Phone numbers and emails are left out. Street addresses are kept only as the "
        "median position of two or more listings that agree",
    )


def _other_names(
    raw: Path, code: str | None, buildings: Container[str], places: Sequence[MapPlace]
) -> dict[str, tuple[str, ...]]:
    languages = () if code is None else country_facts(code).languages
    found = {
        k: v for k, v in
        overture_layers.read_other_names(raw / "building.parquet", languages).items()
        if k in buildings
    }
    if places:
        kept = {p.place_id for p in places}
        found.update({
            f"place:{k}": v for k, v in
            overture_layers.read_other_names(raw / "place.parquet", languages).items()
            if f"place:{k}" in kept
        })
    return found


def from_overture(
    raw: Path, dataset_id: str, box: GeoBox, *, release: str, retrieved_at: datetime,
    detections: Iterable[DetectedBuilding] | None = None,
    detection_source: Source | None = None,
    with_places: bool = True, country: str | None = None, timezone: str | None = None,
) -> Dataset:
    """Build a dataset from the parquet extracts that :func:`overture.extract` wrote."""
    records, turns = overture_layers.read_roads(raw / "segment.parquet")
    gates, walls = overture_layers.read_infrastructure(raw / "infrastructure.parquet")
    areas = overture_layers.read_areas(raw / "land_use.parquet")
    buildings = [
        b for b in overture_layers.read_buildings(raw / "building.parquet")
        if box.contains(*b.centre)
    ]
    places: list[MapPlace] = []
    if with_places and (raw / "place.parquet").is_file():
        places = [
            p for p in overture_layers.read_places(raw / "place.parquet")
            if box.contains(p.latitude, p.longitude)
        ]
    addresses = []
    if places:
        addresses = [
            a for a in from_listings(
                overture_layers.read_listing_addresses(raw / "place.parquet"), country
            ) if box.contains(a.latitude, a.longitude)
        ]
    when = retrieved_at.astimezone(tz.utc).isoformat()
    sources = [overture_source(release, when)]
    if places:
        sources.append(places_source(release, when))
    if detections is not None:
        if detection_source is None:
            raise ValueError("Name the source of the detections")
        extra = [b for b in from_detections(detections) if box.contains(*b.centre)]
        buildings = merge_buildings(buildings, extra)
        sources.append(detection_source)
    roads = _clip_roads(records, box)
    built = build_network(
        roads, gates=[g for g in gates if box.contains(g.latitude, g.longitude)], turns=turns,
        graph_version=f"{dataset_id}/{release}", provenance=f"Overture {release}",
        country=country, timezone=timezone,
    )
    compounds, owned = find_compounds(built.network, built.gates, buildings)
    centres = {b.building_id: b.centre for b in buildings}
    inputs = sorted(p for p in raw.glob("*.parquet") if with_places or p.name != "place.parquet")
    manifest = DatasetManifest(
        dataset_id, f"{release}+{_version(inputs, box)}", when, "public", "real_map",
        tuple(box.as_list()), tuple(sources), {},  # type: ignore[arg-type]
        processing={"pipeline": PIPELINE_VERSION, **built.report.as_dict()}, limitations=_LIMITS,
        country=country, timezone=timezone,
    )
    return Dataset(
        manifest, built.network, BuildingLayer.build(buildings), tuple(owned),
        tuple(_named(compounds, areas, centres)), tuple(sorted(places, key=lambda p: p.place_id)),
        tuple(sorted((a for a in areas if any(box.contains(*p) for p in a.ring)),
                     key=lambda a: a.area_id)),
        tuple(w for w in walls if any(box.contains(*p) for p in w.line)),
        building_names={
            k: v for k, v in
            overture_layers.read_building_names(raw / "building.parquet").items() if k in centres
        },
        other_names=_other_names(raw, country, centres, places),
        addresses=tuple(addresses),
    )


def from_osm(
    path: Path, dataset_id: str, box: GeoBox, *, version: str, retrieved_at: datetime,
    url: str = "", country: str | None = None, timezone: str | None = None,
) -> Dataset:
    """Build a dataset from a raw OSM extract, with its turn-restriction relations."""
    layers = to_layers(read_osm(path, box=box), country)
    built = build_network(
        layers.roads, gates=layers.gates, turns=layers.turns,
        graph_version=f"{dataset_id}/{version}", provenance=f"OpenStreetMap {version}",
        country=country, timezone=timezone,
    )
    compounds, owned = find_compounds(built.network, built.gates, layers.buildings)
    centres = {b.building_id: b.centre for b in layers.buildings}
    when = retrieved_at.astimezone(tz.utc).isoformat()
    source = Source(
        "OpenStreetMap", version, *ODBL, "© OpenStreetMap contributors",
        url or "https://www.openstreetmap.org/copyright", when,
    )
    manifest = DatasetManifest(
        dataset_id, f"{version}+{_version([path], box)}", when, "public", "real_map",
        tuple(box.as_list()), (source,), {},  # type: ignore[arg-type]
        processing={"pipeline": PIPELINE_VERSION, **built.report.as_dict(),
                    **{f"osm_{k}": v for k, v in sorted(layers.report.items())}},
        limitations=_LIMITS, country=country, timezone=timezone,
    )
    return Dataset(
        manifest, built.network, BuildingLayer.build(layers.buildings), tuple(owned),
        tuple(_named(compounds, layers.areas, centres)), (), layers.areas, layers.walls,
        layers.entrances, layers.house_numbers, layers.building_names,
        layers.other_names,
    )
