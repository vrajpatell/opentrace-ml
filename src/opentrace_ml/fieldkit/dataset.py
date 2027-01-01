"""Prepared, verified, offline datasets.

``python scripts/fieldkit/prepare.py`` writes a dataset folder; :func:`load_dataset`
reads it back without a network connection. Datasets are found by ID only, so a
request can never name a path. Search order: ``OPENTRACE_FIELDKIT_DATA``, the user
cache, then the small demo dataset inside the package.
"""

from __future__ import annotations

import gzip
import io
import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cached_property
from itertools import pairwise
from pathlib import Path

from ..lastmile._geometry import distance_m
from ..lastmile.contracts import Access, VehicleClass
from ..lastmile.network import RestrictedNetwork
from ..world import country
from .coverage import Coverage, coverage
from .layers import (
    Building,
    BuildingLayer,
    Compound,
    Gate,
    MapArea,
    MapPlace,
    PointIndex,
    Wall,
)
from .manifest import (
    MANIFEST_NAME,
    DatasetError,
    DatasetManifest,
    Source,
    dataset_name,
    describe_file,
    read_manifest,
)
from .osm import MappedEntrance
from .regions import GeoBox
from .routing import RoutingIndex
from .street_addresses import AddressPoint

DATA_ENV = "OPENTRACE_FIELDKIT_DATA"
LAYERS_CONTRACT = "fieldkit-layers/v1"
#: Refuse to expand a layer beyond this, so a crafted file cannot fill memory.
MAX_UNPACKED_BYTES = 1_500_000_000
_PACKAGED = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Dataset:
    """Every layer of one area plus its manifest. Treat it as read-only."""

    manifest: DatasetManifest
    network: RestrictedNetwork
    buildings: BuildingLayer
    gates: tuple[Gate, ...] = ()
    compounds: tuple[Compound, ...] = ()
    places: tuple[MapPlace, ...] = ()
    areas: tuple[MapArea, ...] = ()
    walls: tuple[Wall, ...] = ()
    doors: tuple[MappedEntrance, ...] = ()
    house_numbers: Mapping[str, str] = field(default_factory=dict)
    building_names: Mapping[str, str] = field(default_factory=dict)
    #: Further names of buildings and places: English, local languages, short forms.
    other_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    addresses: tuple[AddressPoint, ...] = ()

    @property
    def dataset_id(self) -> str:
        return self.manifest.dataset_id

    @property
    def country(self) -> str | None:
        return self.manifest.country

    @property
    def drives_on_left(self) -> bool | None:
        """Side of the road traffic keeps to; ``None`` when the country is unknown."""
        code = self.manifest.country
        return None if code is None else country(code).drives_on_left

    @property
    def box(self) -> GeoBox:
        return GeoBox(*self.manifest.box)

    @cached_property
    def coverage(self) -> Coverage:
        """What this map knows and lacks; see :mod:`.coverage`."""
        return coverage(self)

    @cached_property
    def routing(self) -> RoutingIndex:
        return RoutingIndex(self.network)

    @cached_property
    def gate(self) -> dict[str, Gate]:
        return {g.gate_id: g for g in self.gates}

    @cached_property
    def compound(self) -> dict[str, Compound]:
        return {c.compound_id: c for c in self.compounds}

    @cached_property
    def compound_of(self) -> dict[str, str]:
        return {b: c.compound_id for c in self.compounds for b in c.building_ids}

    @cached_property
    def place(self) -> dict[str, MapPlace]:
        return {p.place_id: p for p in self.places}

    @cached_property
    def area(self) -> dict[str, MapArea]:
        return {a.area_id: a for a in self.areas}

    @cached_property
    def address(self) -> dict[str, AddressPoint]:
        return {a.address_id: a for a in self.addresses}

    @cached_property
    def place_index(self) -> PointIndex:
        return PointIndex((p.place_id, p.latitude, p.longitude) for p in self.places)

    @cached_property
    def gate_index(self) -> PointIndex:
        return PointIndex((g.gate_id, g.latitude, g.longitude) for g in self.gates)

    @cached_property
    def wall_index(self) -> PointIndex:
        """Wall vertices and midpoints; good enough to find walls near a point."""
        points = []
        for wall in self.walls:
            for i, (a, b) in enumerate(zip(wall.line, wall.line[1:])):
                steps = max(1, int(distance_m(a, b) // 25))
                points += [
                    (
                        f"{wall.wall_id}|{i}|{s}",
                        a[0] + (b[0] - a[0]) * s / steps,
                        a[1] + (b[1] - a[1]) * s / steps,
                    )
                    for s in range(steps + 1)
                ]
        return PointIndex(points)

    @cached_property
    def wall(self) -> dict[str, Wall]:
        return {w.wall_id: w for w in self.walls}

    @cached_property
    def doors_of(self) -> dict[str, tuple[MappedEntrance, ...]]:
        found: dict[str, list[MappedEntrance]] = {}
        for door in self.doors:
            if door.building_id is not None:
                found.setdefault(door.building_id, []).append(door)
        return {k: tuple(v) for k, v in found.items()}


# --- Storage --------------------------------------------------------------------------


def _pack(document: object) -> bytes:
    text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
    buffer = io.BytesIO()
    # mtime=0 keeps the bytes, and so the checksum, the same on every run.
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as stream:
        stream.write(text.encode())
    return buffer.getvalue()


def _unpack(path: Path) -> dict:
    with gzip.open(path, "rb") as stream:
        data = stream.read(MAX_UNPACKED_BYTES + 1)
    if len(data) > MAX_UNPACKED_BYTES:
        raise DatasetError(f"Dataset file {path.name} is larger than allowed")
    return json.loads(data)


def _ring(points: Iterable[tuple[float, float]]) -> list[list[float]]:
    return [[round(lon, 7), round(lat, 7)] for lat, lon in points]


def _line(points: Iterable[Iterable[float]]) -> tuple[tuple[float, float], ...]:
    return tuple((lat, lon) for lon, lat in points)


def _layers(dataset: Dataset) -> dict[str, object]:
    """Small layers as one document; positions are ``[longitude, latitude]``."""
    return {
        "contract": LAYERS_CONTRACT,
        "gates": [
            {
                "id": g.gate_id, "at": _ring([(g.latitude, g.longitude)])[0], "kind": g.kind,
                "access": {k.value: v.value for k, v in sorted(g.access.items())},
                "name": g.name, "compound_id": g.compound_id, "stopping": g.stopping.value,
            }
            for g in dataset.gates
        ],
        "compounds": [
            {
                "id": c.compound_id, "gates": list(c.gate_ids), "buildings": list(c.building_ids),
                "edges": list(c.edge_ids), "name": c.name,
            }
            for c in dataset.compounds
        ],
        "places": [
            {
                "id": p.place_id, "name": p.name, "category": p.category,
                "at": _ring([(p.latitude, p.longitude)])[0], "confidence": p.confidence,
            }
            for p in dataset.places
        ],
        "areas": [
            {"id": a.area_id, "kind": a.kind, "ring": _ring(a.ring), "name": a.name}
            for a in dataset.areas
        ],
        "walls": [{"id": w.wall_id, "line": _ring(w.line)} for w in dataset.walls],
        "doors": [
            {
                "id": d.entrance_id, "at": _ring([(d.latitude, d.longitude)])[0], "kind": d.kind,
                "building_id": d.building_id, "house_number": d.house_number,
            }
            for d in dataset.doors
        ],
        "house_numbers": dict(sorted(dataset.house_numbers.items())),
        "building_names": dict(sorted(dataset.building_names.items())),
        "other_names": {k: list(v) for k, v in sorted(dataset.other_names.items())},
        "addresses": [
            [a.key, a.area, *_ring([(a.latitude, a.longitude)])[0], a.listings]
            for a in dataset.addresses
        ],
    }


def save_dataset(dataset: Dataset, directory: Path) -> Dataset:
    """Write every layer and a manifest with checksums. Returns the dataset with it."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    path = directory / "network.json.gz"
    path.write_bytes(_pack(dataset.network.to_dict()))
    files[path.name] = describe_file(path, len(dataset.network.edges))
    path = directory / "buildings.npz"
    dataset.buildings.save(path)
    files[path.name] = describe_file(path, len(dataset.buildings))
    path = directory / "layers.json.gz"
    layers = _layers(dataset)
    path.write_bytes(_pack(layers))
    count = sum(len(v) for v in layers.values() if isinstance(v, list))
    files[path.name] = describe_file(path, count)
    manifest = replace(dataset.manifest, files=files)
    (directory / MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")
    return replace(dataset, manifest=manifest)


def open_dataset(directory: Path) -> Dataset:
    """Verify and read a dataset folder."""
    manifest = read_manifest(directory)
    manifest.verify(directory)
    if not {"network.json.gz", "buildings.npz", "layers.json.gz"} <= set(manifest.files):
        raise DatasetError("The dataset lacks a required layer")
    layers = _unpack(directory / "layers.json.gz")
    if not isinstance(layers, dict) or layers.get("contract") != LAYERS_CONTRACT:
        raise DatasetError(f"Layers must declare contract '{LAYERS_CONTRACT}'")
    try:
        return _read_layers(directory, manifest, layers)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise DatasetError("A dataset layer is malformed; prepare the dataset again") from error


def _read_layers(directory: Path, manifest: DatasetManifest, layers: dict) -> Dataset:
    return Dataset(
        manifest,
        RestrictedNetwork.from_dict(_unpack(directory / "network.json.gz")),
        BuildingLayer.load(directory / "buildings.npz"),
        gates=tuple(
            Gate(g["id"], g["at"][1], g["at"][0], g["kind"], g["access"], g["name"],
                 g["compound_id"], g["stopping"])
            for g in layers["gates"]
        ),
        compounds=tuple(
            Compound(c["id"], tuple(c["gates"]), tuple(c["buildings"]), tuple(c["edges"]),
                     c["name"])
            for c in layers["compounds"]
        ),
        places=tuple(
            MapPlace(p["id"], p["name"], p["category"], p["at"][1], p["at"][0], p["confidence"])
            for p in layers["places"]
        ),
        areas=tuple(
            MapArea(a["id"], a["kind"], _line(a["ring"]), a["name"]) for a in layers["areas"]
        ),
        walls=tuple(Wall(w["id"], _line(w["line"])) for w in layers["walls"]),
        doors=tuple(
            MappedEntrance(d["id"], d["at"][1], d["at"][0], d["kind"], d["building_id"],
                           d["house_number"])
            for d in layers["doors"]
        ),
        house_numbers=layers["house_numbers"],
        building_names=layers.get("building_names", {}),
        other_names={k: tuple(v) for k, v in layers.get("other_names", {}).items()},
        addresses=tuple(
            AddressPoint(key, area, lat, lon, listings)
            for key, area, lon, lat, listings in layers.get("addresses", ())
        ),
    )


def data_roots() -> list[Path]:
    """Folders searched for datasets, in order."""
    configured = os.environ.get(DATA_ENV)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    roots = [Path(configured)] if configured else []
    return [*roots, cache / "opentrace-ml" / "fieldkit", _PACKAGED]


def find_dataset(dataset_id: str) -> Path | None:
    name = dataset_name(dataset_id)
    return next((r / name for r in data_roots() if (r / name / MANIFEST_NAME).is_file()), None)


_BUILT_IN: dict[str, Callable[[], Dataset]] = {}
_LOADED: dict[str, Dataset] = {}
#: City datasets take about a gigabyte of memory, so keep only the latest few.
_KEEP = 2


def load_dataset(dataset_id: str) -> Dataset:
    """Load a public dataset by ID, keeping recently used ones in memory."""
    name = dataset_name(dataset_id)
    if name in _LOADED:
        _LOADED[name] = _LOADED.pop(name)
        return _LOADED[name]
    if name in _BUILT_IN:
        dataset = _BUILT_IN[name]()
    else:
        directory = find_dataset(name)
        if directory is None:
            raise DatasetError(f"Dataset '{name}' is not installed; see docs/FIELDKIT.md")
        dataset = open_dataset(directory)
        if dataset.dataset_id != name:
            raise DatasetError("The dataset folder and its manifest disagree")
        if dataset.manifest.visibility != "public":
            raise DatasetError("Private datasets cannot be loaded through this interface")
    while len(_LOADED) >= _KEEP:
        _LOADED.pop(next(iter(_LOADED)))
    _LOADED[name] = dataset
    return dataset


def list_datasets() -> list[str]:
    """IDs that :func:`load_dataset` can open now."""
    found = set(_BUILT_IN)
    for root in data_roots():
        if root.is_dir():
            found.update(p.parent.name for p in root.glob(f"*/{MANIFEST_NAME}"))
    return sorted(found)


# --- A fully synthetic town -----------------------------------------------------------

SYNTHETIC_ID = "synthetic_town"
_TOWN_TIME = "2026-12-01T00:00:00+05:30"


def synthetic_town() -> Dataset:
    """An invented town that covers every rule on purpose. No real place is shown.

    It has a divided main road with openings, a flyover over a lane, two gated
    societies (one with a foot-only gate and one with gate hours), a wall, a narrow
    lane, a banned right turn and a restaurant.
    """
    from ..lastmile._geometry import from_xy
    from ..lastmile.network import RestrictionKind
    from .builder import (
        MOTOR_VEHICLES,
        AccessRule,
        Attribute,
        RoadRecord,
        TurnRecord,
        build_network,
        find_compounds,
    )

    origin = (22.3, 73.2)

    def at(x: float, y: float) -> tuple[float, float]:
        return from_xy(x, y, origin)

    roads: list[RoadRecord] = []

    def road(key: str, points: list[tuple[float, float]], kind: str = "residential",
             nodes: Mapping[tuple[float, float], str] | None = None, **values: object) -> None:
        """Points shared by two roads get the same node, unless ``nodes`` renames them."""
        marks = [0.0]
        for (x1, y1), (x2, y2) in pairwise(points):
            marks.append(marks[-1] + ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        places = tuple(
            ((nodes or {}).get(p, f"{p[0]:g}_{p[1]:g}"), m / marks[-1])
            for p, m in zip(points, marks)
        )
        roads.append(
            RoadRecord(key, tuple(at(*p) for p in points), places, kind, key, "synthetic",
                       **{"name": key.replace("-", " ").title(), **values})  # type: ignore
        )

    eastbound = AccessRule(Access.PROHIBITED, MOTOR_VEHICLES, forward=False)
    car, foot = VehicleClass.CAR, VehicleClass.PEDESTRIAN
    private = AccessRule(Access.UNKNOWN, frozenset({car}))
    road("station-road-east", [(0, 0), (300, 0), (600, 0), (900, 0)], "primary",
         rules=(eastbound,), name="Station Road")
    road("station-road-west", [(900, 14), (750, 14), (600, 14), (320, 14), (160, 14), (0, 14)],
         "primary", rules=(eastbound,), name="Station Road")
    for x in (0, 600, 900):
        road(f"opening-{x}", [(x, 0), (x, 14)], "primary", name=None)
    road("mill-lane", [(0, 14), (0, 300)])
    road("temple-lane", [(320, 14), (320, 150), (320, 300)])
    road("market-lane", [(600, 14), (600, 300)])
    road("ring-street", [(0, 300), (320, 300), (600, 300)], "tertiary")
    road("school-lane", [(300, 0), (300, -250)])
    road("canal-road", [(0, 0), (0, -120), (0, -250)], "tertiary")
    road("lake-road", [(0, -250), (300, -250), (450, -250), (900, -250)], "tertiary")
    road("east-road", [(900, 0), (900, -120), (900, -250)], "tertiary")
    road("flyover", [(0, -120), (900, -120)], "secondary", levels=(Attribute(1),),
         structures=(Attribute("bridge"),))
    road("potter-lane", [(750, 14), (750, 120)], widths=(Attribute(0.9),))
    road("sunrise-drive", [(160, 14), (160, 40), (160, 150)], "service", rules=(private,))
    road("sunrise-loop", [(80, 150), (160, 150), (240, 150)], "service", rules=(private,))
    road("sunrise-side-path", [(240, 150), (280, 150), (320, 150)], "service",
         rules=(private, AccessRule(Access.PROHIBITED, frozenset({VehicleClass.MOTORCYCLE}))))
    night = ((23 * 60, 24 * 60), (0, 6 * 60))
    closed = tuple((d * 1440 + a, d * 1440 + b) for d in range(7) for a, b in night)
    road("green-park-drive", [(450, -250), (450, -240), (450, -180)], "service",
         rules=(AccessRule(Access.ALLOWED, closed=closed), private))
    yes, no = Access.ALLOWED, Access.PROHIBITED
    bike = VehicleClass.MOTORCYCLE
    gates = [
        Gate("gate:sunrise-main", *at(160, 40), access={foot: yes, bike: yes, car: yes},
             name="Gate 1", stopping=yes),
        Gate("gate:sunrise-side", *at(280, 150), access={foot: yes, bike: no, car: no},
             name="Gate 2", stopping=yes),
        Gate("gate:green-park", *at(450, -240), access={foot: yes, bike: yes, car: yes},
             name="Main Gate", stopping=yes),
    ]
    turns = [
        TurnRecord("no-right-into-school-lane", RestrictionKind.NO, "station-road-east",
                   (("300_0", "school-lane"),), MOTOR_VEHICLES)
    ]

    def block(name: str, x: float, y: float, width: float = 36, depth: float = 22) -> Building:
        corners = ((0, 0), (width, 0), (width, depth), (0, depth))
        return Building(name, tuple(at(x + dx, y + dy) for dx, dy in corners), "synthetic")

    buildings = [
        block("sunrise-tower-a", 62, 165), block("sunrise-tower-b", 142, 165),
        block("sunrise-tower-c", 222, 165, 34), block("green-park-tower-1", 400, -210),
        block("green-park-tower-2", 465, -210), block("annapurna-kitchen", 700, 24, 24, 16),
        block("market-house", 612, 120, 20, 14), block("temple-lane-shop", 332, 100, 14, 10),
        block("mill-cottage", 8, 200, 12, 10), block("lake-house", 640, -240, 16, 12),
        block("ring-corner", 420, 306, 18, 12), block("school-hall", 200, -200, 60, 40),
    ]
    built = build_network(
        roads, gates=gates, turns=turns, graph_version="synthetic-town/1",
        provenance="synthetic", turn_data_complete=True, country="IN", timezone="Asia/Kolkata",
    )
    compounds, gates_ = find_compounds(built.network, built.gates, buildings)
    names = {"gate:sunrise-main": "Sunrise Residency", "gate:green-park": "Green Park Society"}
    compounds = [
        replace(c, name=next((names[g] for g in c.gate_ids if g in names), None))
        for c in compounds
    ]
    areas = [
        MapArea("area:sunrise", "residential",
                (at(40, 40), at(280, 40), at(280, 260), at(40, 260)), "Sunrise Residency"),
        MapArea("area:green-park", "residential",
                (at(340, -240), at(560, -240), at(560, -140), at(340, -140)),
                "Green Park Society"),
    ]
    walls = [
        Wall("wall:sunrise", tuple(at(*p) for p in
                                   ((40, 40), (280, 40), (280, 260), (40, 260), (40, 40))))
    ]
    places = [
        MapPlace("place:annapurna", "Annapurna Kitchen", "restaurant", *at(712, 24)),
        MapPlace("place:temple", "Hanuman Temple", "hindu_temple", *at(340, 200)),
        MapPlace("place:school", "Lake View School", "school", *at(230, -180)),
    ]
    when = datetime.fromisoformat(_TOWN_TIME)
    corner, far = at(-150, -400), at(1050, 450)
    manifest = DatasetManifest(
        SYNTHETIC_ID, "1.0.0", when.astimezone(timezone.utc).isoformat(), "public", "synthetic",
        (corner[1], corner[0], far[1], far[0]),
        (
            Source("OpenTrace ML synthetic town", "1", "Apache-2.0",
                   "https://www.apache.org/licenses/LICENSE-2.0", "OpenTrace ML contributors",
                   "", _TOWN_TIME, "Invented; no real place"),
        ),
        {}, limitations=("Invented layout; results say nothing about real streets",),
        country="IN", timezone="Asia/Kolkata",
    )
    return Dataset(
        manifest, built.network, BuildingLayer.build(buildings), tuple(gates_), tuple(compounds),
        tuple(places), tuple(areas), tuple(walls),
    )


_BUILT_IN[SYNTHETIC_ID] = synthetic_town
