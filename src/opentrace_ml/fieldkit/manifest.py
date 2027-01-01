"""Versioned dataset manifests: what a dataset holds, where it came from, its terms.

A manifest lists every file with its SHA-256, every source with its licence, and the
settings that produced it. Loading checks the files first, so a changed or partial
dataset is refused instead of being used quietly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from ..lastmile.access import _zone
from ..lastmile.contracts import identifier, timestamp
from ..world import country
from ._http import file_sha256
from .regions import GeoBox

MANIFEST_CONTRACT = "fieldkit-dataset/v1"
MANIFEST_NAME = "manifest.json"
_DATASET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DatasetError(ValueError):
    """A dataset is missing, damaged or not usable for this purpose."""


def dataset_name(value: object) -> str:
    """Validate a dataset ID, which also becomes a directory name."""
    if not isinstance(value, str) or not _DATASET_ID.fullmatch(value):
        raise DatasetError("dataset_id may hold a-z, 0-9, '-' and '_' (at most 64)")
    return value


@dataclass(frozen=True, slots=True)
class Source:
    """One upstream dataset and the terms it was obtained under."""

    name: str
    version: str
    licence: str
    licence_url: str
    attribution: str
    url: str
    retrieved_at: str
    notes: str = ""

    def __post_init__(self) -> None:
        for name in ("name", "version", "licence", "attribution"):
            identifier(getattr(self, name), name)
        timestamp(self.retrieved_at, "retrieved_at")


@dataclass(frozen=True, slots=True)
class FileEntry:
    sha256: str
    bytes: int
    records: int

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
            raise DatasetError("sha256 must be 64 hexadecimal digits")


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """``visibility`` is ``public`` or ``private``.

    A private dataset holds field trips. It names the consent purposes it was
    collected for and the date it must be deleted by, and loads only on request.
    """

    dataset_id: str
    version: str
    created_at: str
    visibility: str
    evidence: str
    box: tuple[float, float, float, float]
    sources: tuple[Source, ...]
    files: Mapping[str, FileEntry]
    processing: Mapping[str, object] = field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    consent_purposes: tuple[str, ...] = ()
    delete_by: str | None = None
    #: ISO 3166-1 code and IANA zone of the area. Without them, rules that depend on
    #: the country or the local clock stay unknown.
    country: str | None = None
    timezone: str | None = None

    def __post_init__(self) -> None:
        dataset_name(self.dataset_id)
        identifier(self.version, "version")
        timestamp(self.created_at, "created_at")
        if self.visibility not in ("public", "private"):
            raise DatasetError("visibility must be public or private")
        if self.evidence not in ("synthetic", "real_map", "field"):
            raise DatasetError("evidence must be synthetic, real_map or field")
        if self.visibility == "private" and (not self.consent_purposes or self.delete_by is None):
            raise DatasetError("A private dataset needs consent purposes and a deletion date")
        if self.evidence == "field" and self.visibility != "private":
            raise DatasetError("Field trips are personal data and cannot be public")
        if self.delete_by is not None:
            timestamp(self.delete_by, "delete_by")
        if not self.sources:
            raise DatasetError("A dataset must name its sources")
        GeoBox(*self.box)
        if self.country is not None and country(self.country).code != self.country:
            raise DatasetError("country must be a two-letter code in capitals")
        if self.timezone is not None:
            _zone(self.timezone)
        for name in self.files:
            if not _FILE_NAME.fullmatch(name) or name == MANIFEST_NAME:
                raise DatasetError("File names must be plain names inside the dataset folder")

    @property
    def attribution(self) -> str:
        return "; ".join(dict.fromkeys(s.attribution for s in self.sources))

    def provenance(self) -> dict[str, object]:
        """Short form attached to every result computed from this dataset."""
        return {
            "dataset_id": self.dataset_id,
            "dataset_version": self.version,
            "evidence": self.evidence,
            "created_at": self.created_at,
            "attribution": self.attribution,
            "sources": [
                {"name": s.name, "version": s.version, "licence": s.licence} for s in self.sources
            ],
        }

    def to_json(self) -> str:
        document = {"contract": MANIFEST_CONTRACT, **asdict(self)}
        return json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> DatasetManifest:
        try:
            document = json.loads(text)
            if document.pop("contract", None) != MANIFEST_CONTRACT:
                raise DatasetError(f"The manifest must declare contract '{MANIFEST_CONTRACT}'")
            document["box"] = tuple(document["box"])
            document["sources"] = tuple(Source(**s) for s in document["sources"])
            document["files"] = {k: FileEntry(**v) for k, v in document["files"].items()}
            for name in ("limitations", "consent_purposes"):
                document[name] = tuple(document.get(name, ()))
            return cls(**document)
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise DatasetError("Malformed dataset manifest") from error

    def verify(self, directory: Path) -> None:
        """Check every listed file; raise :class:`DatasetError` on any difference."""
        for name, entry in self.files.items():
            path = directory / name
            if not path.is_file():
                raise DatasetError(f"Dataset file {name} is missing")
            if path.stat().st_size != entry.bytes or file_sha256(path) != entry.sha256:
                raise DatasetError(f"Dataset file {name} does not match its checksum")

    def expired(self, now: datetime) -> bool:
        return self.delete_by is not None and now >= timestamp(self.delete_by, "delete_by")


def describe_file(path: Path, records: int) -> FileEntry:
    return FileEntry(file_sha256(path), path.stat().st_size, records)


def read_manifest(directory: Path) -> DatasetManifest:
    try:
        text = (directory / MANIFEST_NAME).read_text(encoding="utf-8")
    except OSError:
        raise DatasetError("No dataset manifest was found") from None
    return DatasetManifest.from_json(text)
