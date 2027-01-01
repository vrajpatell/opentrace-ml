"""What a dataset knows, and what it lacks.

Open maps are uneven: one district has every gate and house number, the next has
streets only. :func:`coverage` counts the evidence each answer depends on, so an
application can show the gaps. It cannot tell how much of the real world is missing,
because that needs a survey to compare with.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from .builder import TAGGED_ACCESS

if TYPE_CHECKING:
    from .dataset import Dataset


@dataclass(frozen=True, slots=True)
class Coverage:
    """Evidence counts of one dataset. ``gaps`` states the consequences in words."""

    dataset_id: str
    evidence: str
    country: str | None
    timezone: str | None
    road_km: float
    #: Share of road length whose permission comes from a map tag. The rest relies on
    #: what its road class normally allows.
    tagged_access_share: float
    counts: Mapping[str, int]
    gaps: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id, "evidence": self.evidence, "country": self.country,
            "timezone": self.timezone, "road_km": self.road_km,
            "tagged_access_share": self.tagged_access_share, "counts": dict(self.counts),
            "gaps": list(self.gaps),
        }


def coverage(dataset: Dataset) -> Coverage:
    """Count the evidence in ``dataset`` and name what is missing."""
    network = dataset.network
    total = tagged = 0.0
    ways: set[tuple[str, tuple[tuple[float, float], ...]]] = set()
    for edge_id, edge in network.edges.items():
        # Both directions of a street are one road on the ground.
        line = edge.coordinates
        key = (network.way_id(edge_id), min(line, line[::-1]))
        if key in ways:
            continue
        ways.add(key)
        total += edge.length_m
        if network.rules[edge_id].provenance.endswith(f"; {TAGGED_ACCESS}"):
            tagged += edge.length_m
    counts = {
        "buildings": len(dataset.buildings),
        "building_names": len(dataset.building_names),
        "house_numbers": len(dataset.house_numbers),
        "places": len(dataset.places),
        "listed_addresses": len(dataset.addresses),
        "entrances": len(dataset.doors),
        "gates": len(dataset.gates),
        "compounds": len(dataset.compounds),
        "turn_rules": len(network.restrictions),
        "edges_with_unreadable_rules": sum(
            bool(r.unsupported_restrictions) for r in network.rules.values()
        ),
    }
    share = tagged / total if total else 0.0
    gaps = []
    if dataset.country is None:
        gaps.append("Country unknown: postal codes, driving side and class defaults are not used")
    if dataset.manifest.timezone is None:
        gaps.append("Time zone unknown: roads with opening hours stay unknown")
    if not counts["house_numbers"]:
        gaps.append(
            "No address register: house numbers are known only where business listings agree"
            if counts["listed_addresses"] else
            "No house numbers: an address is found only by a building or place name"
        )
    if not counts["entrances"]:
        gaps.append("No building entrances: suggested entrances are street sides, not doors")
    if not counts["gates"]:
        gaps.append("No gates: closed compounds cannot be recognised")
    if not network.turn_data_complete:
        gaps.append("Turn bans may be missing: no route can be confirmed as legal")
    if share < 1:
        gaps.append(
            f"{1 - share:.0%} of road length has no access tag and relies on its road class"
        )
    if counts["edges_with_unreadable_rules"]:
        gaps.append("Some roads have rules that cannot be read; they stay unknown")
    return Coverage(
        dataset.dataset_id, dataset.manifest.evidence, dataset.country,
        dataset.manifest.timezone, round(total / 1000, 1), round(share, 3),
        MappingProxyType(counts), tuple(gaps),
    )
