"""One object for the common questions, anywhere a map has been prepared.

    from opentrace_ml import OpenTrace

    engine = OpenTrace()
    result = engine.validate_pin(
        address="Empire State Building, 350 Fifth Avenue, New York, NY 10118",
        latitude=40.7484, longitude=-73.9857,
    )

It works offline on a CPU and uses only the map datasets installed on this computer
(``scripts/fieldkit/prepare.py`` builds one for any box). Where there is no dataset, or
the address is not found, the answer is ``unavailable``. It is never a guess.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .fieldkit.coverage import Coverage


@dataclass(frozen=True, slots=True)
class Entrance:
    """A place to offer instead of the pin."""

    latitude: float
    longitude: float
    #: ``mapped``, ``past_arrivals``, ``building_centre``, or ``street_side``: a street
    #: beside the building, which is a guess and not a door.
    source: str
    entrance_id: str | None = None

    def __repr__(self) -> str:
        return f"Entrance(source={self.source!r}, position=redacted)"


@dataclass(frozen=True, slots=True)
class PinCheck:
    """Answer of :meth:`OpenTrace.validate_pin`. The customer's pin is never moved."""

    #: ``ok``, ``needs_confirmation`` or ``unavailable``.
    status: str
    #: ``consistent``, ``ambiguous``, ``likely_mismatch``, ``insufficient_evidence`` or None.
    verdict: str | None
    #: Modelled probability that the pin is at the named place; None when not known.
    #: The model was tuned on simulated pins in one Indian city. See ``limitations``.
    confidence: float | None
    alternative_entrances: tuple[Entrance, ...] = ()
    findings: tuple[str, ...] = ()
    #: Why there is no answer, when ``status`` is ``unavailable``.
    reason: str | None = None
    dataset_id: str | None = None
    #: What the answer could not take into account.
    limitations: tuple[str, ...] = ()
    #: The full response of :func:`opentrace_ml.fieldkit.run_case`.
    response: Mapping[str, object] | None = field(default=None, repr=False)

    @property
    def needs_confirmation(self) -> bool:
        """True unless the evidence agrees. A missing answer also needs a person."""
        return self.status != "ok"


def _source(alternative: Mapping[str, str | None]) -> str:
    """Name a guessed street side as one; the contract files it under ``historical``."""
    entrance_id = alternative["entrance_id"] or ""
    return "street_side" if entrance_id.startswith("side:") else str(alternative["source"])


class OpenTrace:
    """Offline last-mile questions over installed map datasets.

    ``region`` is ``"auto"``, which picks the dataset that contains the point, or the ID
    of one dataset. ``language`` and ``device`` accept only what exists today: addresses
    are read by rules for the dataset's country, and everything runs on the CPU.
    """

    def __init__(
        self, region: str = "auto", language: str = "auto", device: str = "cpu",
        *, vehicle: str = "scooter",
    ) -> None:
        from .fieldkit.manifest import dataset_name
        from .fieldkit.service import PROFILES

        if language != "auto":
            raise ValueError(
                "language must be 'auto': addresses are read by rules for the map's country, "
                "and no language model is included"
            )
        if device != "cpu":
            raise ValueError("device must be 'cpu': no part of this engine uses a GPU")
        if vehicle not in PROFILES:
            raise ValueError(f"vehicle must be one of: {', '.join(PROFILES)}")
        self.region = region if region == "auto" else dataset_name(region)
        self.vehicle = vehicle

    def __repr__(self) -> str:
        return f"OpenTrace(region={self.region!r}, vehicle={self.vehicle!r})"

    def dataset_for(self, latitude: float, longitude: float) -> str | None:
        """ID of the installed real map containing a point; the smallest wins."""
        from .fieldkit.dataset import find_dataset, list_datasets
        from .fieldkit.manifest import DatasetError, read_manifest
        from .fieldkit.regions import GeoBox
        from .lastmile.contracts import coordinate

        coordinate(latitude, longitude)
        found = []
        for name in list_datasets() if self.region == "auto" else [self.region]:
            folder = find_dataset(name)
            if folder is None:
                if self.region != "auto":
                    raise DatasetError(f"Dataset '{name}' is not installed")
                continue  # Invented towns are built in, and contain no real address.
            try:
                manifest = read_manifest(folder)
            except DatasetError:
                if self.region != "auto":
                    raise
                continue
            box = GeoBox(*manifest.box)
            if manifest.visibility == "public" and box.contains(latitude, longitude):
                found.append(((box.east - box.west) * (box.north - box.south), name))
        return min(found)[1] if found else None

    def coverage(self, latitude: float, longitude: float) -> Coverage | None:
        """Evidence available around a point; None where no map is installed."""
        from .fieldkit.dataset import load_dataset

        name = self.dataset_for(latitude, longitude)
        return None if name is None else load_dataset(name).coverage

    def validate_pin(
        self, address: str, latitude: float, longitude: float, *,
        accuracy_m: float | None = None, now: datetime | None = None,
    ) -> PinCheck:
        """Compare a customer's pin with the place their address names."""
        from .fieldkit.dataset import load_dataset
        from .fieldkit.service import run_case

        name = self.dataset_for(latitude, longitude)
        if name is None:
            return PinCheck(
                "unavailable", None, None, reason="no_map_here",
                limitations=("No installed map dataset contains this point",),
            )
        pin: dict[str, object] = {"position": [longitude, latitude]}
        if accuracy_m is not None:
            pin["accuracy_m"] = accuracy_m
        moment = datetime.now(timezone.utc) if now is None else now
        response = run_case({
            "schema_version": "1.0", "operation": "validate_pin", "dataset_id": name,
            "inputs": {"pin": pin, "address": address},
            "options": {"now": moment.isoformat(), "vehicle": self.vehicle},
        })
        data, status = response["data"], response["status"]
        if status == "error":
            raise ValueError(data["message"])
        limits = (*response["warnings"], *load_dataset(name).coverage.gaps)
        if status == "unavailable":
            return PinCheck(
                status, None, None, reason=data["code"], dataset_id=name, limitations=limits,
                response=response,
            )
        wrong = data["wrong_probability"]
        return PinCheck(
            status, data["verdict"], None if wrong is None else round(1 - wrong, 4),
            tuple(
                Entrance(a["position"][1], a["position"][0], _source(a), a["entrance_id"])
                for a in data["alternatives"]
            ),
            tuple(data["findings"]), None, name, limits, response,
        )


__all__ = ["Entrance", "OpenTrace", "PinCheck"]
