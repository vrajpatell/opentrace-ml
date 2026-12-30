"""What was checked about each candidate dataset, and why some are not used.

Checked in December 2026. ``integrated`` means this package reads the data. A
``None`` answers a question the source did not settle; treat it as "not allowed".
"""

from __future__ import annotations

from dataclasses import dataclass

CHECKED_ON = "2026-12-30"


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    key: str
    name: str
    url: str
    licence: str
    commercial_use: bool | None
    redistribution: str
    covers_vadodara: bool | None
    holds: str
    does_not_hold: str
    integrated: bool
    decision: str


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        "openstreetmap", "OpenStreetMap extracts (Geofabrik and others)",
        "https://www.openstreetmap.org/copyright", "ODbL-1.0", True,
        "Share-alike for derived databases; attribution required", True,
        "Roads, one-ways, turn-restriction relations, gates, access tags, some entrances",
        "Guaranteed complete turn bans, entrances or addresses", True,
        "Read from .osm, .osm.gz or .osm.pbf files",
    ),
    CatalogEntry(
        "overture", "Overture Maps",
        "https://docs.overturemaps.org/attribution/",
        "ODbL-1.0 (transportation, buildings, base); CDLA-Permissive-2.0, Apache-2.0 and CC0-1.0"
        " (places)", True,
        "ODbL themes are share-alike; places are permissive; attribution required", True,
        "Roads with access rules, buildings, places, gates, land use",
        "Vadodara addresses (0 rows) and more than 3 turn bans in the city", True,
        "Default source: a city can be cut out without a full download",
    ),
    CatalogEntry(
        "google_open_buildings", "Google Open Buildings v3",
        "https://sites.research.google/gr/open-buildings/", "CC-BY-4.0 or ODbL-1.0", True,
        "Allowed with attribution under either licence", True,
        "Building outlines with area and confidence, detected from satellite images",
        "Building use, names, addresses, floors or doors", True,
        "Optional extra outlines; used under ODbL so they can be merged with OSM",
    ),
    CatalogEntry(
        "lade", "LaDe last-mile delivery dataset (Cainiao)",
        "https://huggingface.co/datasets/Cainiao-AI/LaDe",
        "Conflicting: Apache-2.0 on the dataset card, CC BY-NC 4.0 in the paper", None,
        "Unresolved because of the licence conflict", False,
        "Delivery events and courier positions in five Chinese cities",
        "Any Indian delivery, verified entrances or independent GPS truth", False,
        "Not used until the publisher settles the licence; it could test arrival clustering",
    ),
    CatalogEntry(
        "iitj_rtk_gps", "RTK-GPS dataset, IIT Jodhpur",
        "https://ieee-dataport.org/documents/rtk-gps-dataset", "CC-BY-4.0", True,
        "Allowed with attribution", False,
        "33 Indian two-wheeler and walking tracks with survey-grade positions",
        "Deliveries, entrances or Vadodara streets", False,
        "Best public candidate for real GPS error in India; its host was not reachable here",
    ),
    CatalogEntry(
        "indigo", "IndiGo e-scooter trajectories, Bhubaneswar",
        "https://link.springer.com/article/10.1007/s44430-025-00013-1", "Not confirmed", None,
        "Not confirmed", False, "E-scooter GPS trajectories in Bhubaneswar",
        "Deliveries, entrances or surveyed positions", False,
        "Not used: terms and download were not confirmed",
    ),
    CatalogEntry(
        "motor", "MOTOR two-wheeler rider dataset, IIIT Hyderabad",
        "https://voxel51.com/blog/motor-two-wheeler-rider-dataset-fiftyone", "Not confirmed",
        None, "Not confirmed", False, "Rider video with sensor data",
        "Deliveries or map-matching truth", False, "Not used: terms were not confirmed",
    ),
    CatalogEntry(
        "kubicka_map_matching", "Map-matching ground truth, Kubička et al.",
        "https://zenodo.org/records/57731", "CC-BY-SA-4.0", True,
        "Share-alike with attribution", False,
        "100 tracks worldwide with hand-corrected road matches",
        "Independent position truth; the tracks come from public OSM uploads", False,
        "Useful for matcher scores; its host was not reachable here",
    ),
    CatalogEntry(
        "newson_krumm", "Newson-Krumm Seattle map-matching data",
        "https://www.microsoft.com/en-us/research/publication/"
        "hidden-markov-map-matching-noise-sparseness/", "None stated", None,
        "No licence is stated, so none is assumed", False,
        "One long drive with its true route", "India or two-wheelers", False,
        "Not used: no licence",
    ),
)


def entry(key: str) -> CatalogEntry:
    for item in CATALOG:
        if item.key == key:
            return item
    raise KeyError(f"Unknown dataset; choose one of {', '.join(e.key for e in CATALOG)}")
