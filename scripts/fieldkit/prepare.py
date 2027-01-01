r"""Download open map data for an area and build an offline fieldkit dataset.

Two steps, so the second can be repeated without a network:

    python scripts/fieldkit/prepare.py download --region vadodara --raw raw/vadodara
    python scripts/fieldkit/prepare.py build --raw raw/vadodara --dataset-id vadodara_city

Any other place works with a box and its country, and a time zone where the country has
several:

    ... download --box=-74.000,40.738,-73.972,40.760 --country US \\
        --timezone America/New_York --raw raw/midtown

``build`` writes to ``~/.cache/opentrace-ml/fieldkit`` unless ``--out`` names a folder.
Raw OpenStreetMap files (.osm, .osm.gz, .osm.pbf) work too, with ``build-osm``.
Needs ``pip install 'opentrace-ml[fieldkit]'``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from opentrace_ml.fieldkit import REGIONS, GeoBox, google_buildings, overture, region, save_dataset
from opentrace_ml.fieldkit._http import file_sha256
from opentrace_ml.fieldkit.dataset import data_roots
from opentrace_ml.fieldkit.manifest import Source
from opentrace_ml.fieldkit.prepare import ODBL, from_osm, from_overture
from opentrace_ml.world import country

LAYERS = ("segment", "infrastructure", "land_use", "building", "place")
RAW_MANIFEST = "raw.json"


def _box(args: argparse.Namespace) -> GeoBox:
    if args.box:
        return GeoBox.parse(args.box)
    if args.region:
        return region(args.region).box
    raise SystemExit("Give --region or --box west,south,east,north")


def _place(args: argparse.Namespace) -> tuple[str, str]:
    """Country and time zone: from the preset, or stated and checked."""
    known = region(args.region) if args.region and not args.box else None
    if known is None and not args.country:
        raise SystemExit("Give --country with --box; access rules and addresses depend on it")
    facts = country(args.country or known.country)
    zone = args.timezone or (known.timezone if known else facts.timezone)
    if zone is None:
        raise SystemExit(
            f"{facts.name} has several clocks. Add --timezone, one of: "
            + ", ".join(sorted(facts.timezones))
        )
    return facts.code, zone


def download(args: argparse.Namespace) -> None:
    box, raw = _box(args), Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)
    release = args.release or overture.list_releases()[-1]
    path = raw / RAW_MANIFEST
    known = json.loads(path.read_text()) if path.is_file() else {}
    if known and (known["release"], known["box"]) != (release, box.as_list()):
        raise SystemExit("This folder holds another release or area; use a new --raw folder")
    code, zone = _place(args)
    if known and (known.get("country", code), known.get("timezone", zone)) != (code, zone):
        raise SystemExit("This folder was downloaded for another country or time zone")
    record = {**known, "country": code, "timezone": zone} if known else {
        "country": code, "timezone": zone,
        "release": release, "box": box.as_list(), "files": {},
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for layer in LAYERS:
        name = f"{layer}.parquet"
        if name in record["files"] and (raw / name).is_file():
            print(f"{name}: already downloaded", flush=True)
            continue
        info = overture.extract(release, layer, box, raw / name, workers=args.workers)
        record["files"][name] = file_sha256(raw / name)
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"{name}: {info}", flush=True)
    if args.google and "google.jsonl.gz" not in record["files"]:
        items = (
            item for token in google_buildings.tile_tokens(box)
            for item in google_buildings.stream_tile(token, box)
        )
        count = google_buildings.save_detections(items, raw / "google.jsonl.gz")
        record["files"]["google.jsonl.gz"] = file_sha256(raw / "google.jsonl.gz")
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"google.jsonl.gz: {count} buildings", flush=True)


def _google_source(retrieved_at: datetime) -> Source:
    return Source(
        "Google Open Buildings", "v3", *ODBL, "Google Open Buildings",
        "https://sites.research.google/gr/open-buildings/", retrieved_at.isoformat(),
        "Offered under CC BY 4.0 or ODbL 1.0; used here under ODbL 1.0",
    )


def _save(dataset, out: str | None) -> None:
    folder = (Path(out) if out else data_roots()[-2]) / dataset.dataset_id
    saved = save_dataset(dataset, folder)
    print(json.dumps({
        "folder": str(folder), "version": saved.manifest.version,
        "files": {k: v.bytes for k, v in saved.manifest.files.items()},
        "edges": len(saved.network.edges), "buildings": len(saved.buildings),
        "gates": len(saved.gates), "compounds": len(saved.compounds),
        "places": len(saved.places),
    }, indent=2))


def build(args: argparse.Namespace) -> None:
    raw = Path(args.raw)
    record = json.loads((raw / RAW_MANIFEST).read_text())
    for name, digest in record["files"].items():
        if file_sha256(raw / name) != digest:
            raise SystemExit(f"{name} differs from its recorded checksum; download it again")
    when = datetime.fromisoformat(record["retrieved_at"])
    whole = GeoBox(*record["box"])
    box = GeoBox.parse(args.box) if args.box else whole
    if not (whole.contains(box.south, box.west) and whole.contains(box.north, box.east)):
        raise SystemExit("--box must lie inside the downloaded area")
    if "country" in record:
        code, zone = record["country"], record["timezone"]
    else:
        args.region = None
        code, zone = _place(args)
    google = "google.jsonl.gz" in record["files"] and args.google
    dataset = from_overture(
        raw, args.dataset_id, box, release=record["release"], retrieved_at=when,
        detections=google_buildings.load_detections(raw / "google.jsonl.gz") if google else None,
        detection_source=_google_source(when) if google else None,
        country=code, timezone=zone,
    )
    _save(dataset, args.out)


def build_osm(args: argparse.Namespace) -> None:
    path = Path(args.file)
    code, zone = _place(args)
    when = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    dataset = from_osm(
        path, args.dataset_id, _box(args), version=args.version, retrieved_at=when, url=args.url,
        country=code, timezone=zone,
    )
    _save(dataset, args.out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="fetch raw layers for a box")
    get.add_argument("--region", choices=sorted(REGIONS))
    get.add_argument("--release", help="Overture release; the latest when omitted")
    get.add_argument("--workers", type=int, default=8)
    make = commands.add_parser("build", help="build a dataset from raw layers, offline")
    make.add_argument("--dataset-id", required=True)
    for command in (get, make):
        command.add_argument("--raw", required=True)
        command.add_argument(
            "--google", action="store_true",
            help="also use Google Open Buildings (streams tiles of about 500 MB each)",
        )
    osm = commands.add_parser("build-osm", help="build a dataset from a raw OSM file, offline")
    osm.add_argument("--file", required=True)
    osm.add_argument("--dataset-id", required=True)
    osm.add_argument("--region", choices=sorted(REGIONS))
    osm.add_argument("--version", required=True, help="date of the OSM file, such as 2026-12-29")
    osm.add_argument("--url", default="", help="where the file came from")
    for command in (make, osm):
        command.add_argument("--out", help="folder that holds datasets")
    for command in (get, make, osm):
        command.add_argument("--box", help="west,south,east,north in degrees")
        command.add_argument("--country", help="two-letter code, such as JP; needed with --box")
        command.add_argument("--timezone", help="IANA name, for countries with several clocks")
    args = parser.parse_args()
    {"download": download, "build": build, "build-osm": build_osm}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
