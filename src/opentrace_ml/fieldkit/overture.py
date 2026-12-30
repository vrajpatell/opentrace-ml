"""Bounding-box extracts from Overture Maps GeoParquet, without a full download.

Overture publishes about 100 GB per theme. Its files are spatially sorted and carry
a box per row group, so reading the footers and a few row groups is enough for a
city. Needs ``pip install 'opentrace-ml[fieldkit]'`` (pyarrow) for preparation only.

Releases older than about 60 days are removed upstream. Keep the extract, whose
checksum the manifest records, rather than counting on repeating the download.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree

from defusedxml.ElementTree import fromstring

from ._http import RangeFile, open_url
from .regions import GeoBox

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
THEMES: dict[str, str] = {
    "segment": "transportation",
    "connector": "transportation",
    "building": "buildings",
    "place": "places",
    "address": "addresses",
    "infrastructure": "base",
    "land_use": "base",
}
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_FOOTER_GUESS = 3 << 20


@dataclass(frozen=True, slots=True)
class RemoteFile:
    key: str
    size: int


def _listing(prefix: str, delimiter: str = "") -> Iterable[ElementTree.Element]:
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        with open_url(f"{BUCKET}?{urlencode(query)}") as response:
            page = fromstring(response.read())
        yield page
        token = page.findtext("s3:NextContinuationToken", None, _NS)
        if not token:
            return


def list_releases() -> list[str]:
    """Release names that are still published, oldest first."""
    found = []
    for page in _listing("release/", "/"):
        for item in page.findall("s3:CommonPrefixes/s3:Prefix", _NS):
            found.append((item.text or "").split("/")[1])
    return sorted(found)


def list_files(release: str, feature_type: str) -> list[RemoteFile]:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}\.\d+", release):
        raise ValueError("A release looks like 2026-12-16.0")
    if feature_type not in THEMES:
        raise ValueError(f"feature_type must be one of {', '.join(sorted(THEMES))}")
    prefix = f"release/{release}/theme={THEMES[feature_type]}/type={feature_type}/"
    return [
        RemoteFile(item.findtext("s3:Key", "", _NS), int(item.findtext("s3:Size", "0", _NS)))
        for page in _listing(prefix)
        for item in page.findall("s3:Contents", _NS)
    ]


def _parquet():
    try:
        from pyarrow import parquet
    except ImportError:
        raise ImportError(
            "Reading Overture needs pyarrow: pip install 'opentrace-ml[fieldkit]'"
        ) from None
    return parquet


def _matching_groups(file: RemoteFile, box: GeoBox) -> tuple[RemoteFile, list[int], object]:
    """Row groups whose bounding-box statistics touch ``box``."""
    remote = RangeFile(BUCKET + file.key, file.size)
    remote.prefetch(file.size - _FOOTER_GUESS, file.size)
    metadata = _parquet().ParquetFile(remote).metadata
    columns = {metadata.schema.column(i).path: i for i in range(len(metadata.schema))}
    groups = []
    for number in range(metadata.num_row_groups):
        group = metadata.row_group(number)
        limits = {
            side: group.column(columns[f"bbox.{side}"]).statistics
            for side in ("xmin", "xmax", "ymin", "ymax")
        }
        if any(value is None for value in limits.values()) or (
            limits["xmin"].min <= box.east and limits["xmax"].max >= box.west
            and limits["ymin"].min <= box.north and limits["ymax"].max >= box.south
        ):
            groups.append(number)
    return file, groups, metadata if groups else None


def _read_group(file: RemoteFile, number: int, metadata, box: GeoBox):
    from pyarrow import compute

    group = metadata.row_group(number)
    starts, stops = [], []
    for index in range(group.num_columns):
        column = group.column(index)
        first = column.data_page_offset
        if column.dictionary_page_offset is not None:
            first = min(first, column.dictionary_page_offset)
        starts.append(first)
        stops.append(first + column.total_compressed_size)
    remote = RangeFile(BUCKET + file.key, file.size)
    remote.prefetch(min(starts), max(stops))
    table = _parquet().ParquetFile(remote, metadata=metadata).read_row_group(number)
    bounds = table["bbox"].combine_chunks()

    def side(name: str):
        return compute.struct_field(bounds, name)

    keep = compute.and_(
        compute.and_(
            compute.less_equal(side("xmin"), box.east), compute.greater_equal(side("xmax"), box.west)
        ),
        compute.and_(
            compute.less_equal(side("ymin"), box.north),
            compute.greater_equal(side("ymax"), box.south),
        ),
    )
    return table.filter(keep)


def extract(
    release: str, feature_type: str, box: GeoBox, destination: Path, *, workers: int = 8
) -> dict[str, object]:
    """Write features touching ``box`` to a Parquet file; return row and file counts.

    Rows are sorted by ``id``, so the same release and box give the same table.
    """
    if not 1 <= workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    import pyarrow

    parquet = _parquet()
    files = list_files(release, feature_type)
    if not files:
        raise ValueError("That release is no longer published; see list_releases()")
    with ThreadPoolExecutor(workers) as pool:
        found = [hit for hit in pool.map(lambda f: _matching_groups(f, box), files) if hit[1]]
        jobs = [(file, number, metadata) for file, groups, metadata in found for number in groups]
        tables = list(pool.map(lambda job: _read_group(job[0], job[1], job[2], box), jobs))
    if not tables:
        return {"rows": 0, "files_read": 0, "files_published": len(files)}
    table = pyarrow.concat_tables(tables, promote_options="default").sort_by("id")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(table, destination, compression="zstd")
    return {
        "rows": table.num_rows,
        "files_read": len(found),
        "files_published": len(files),
    }
