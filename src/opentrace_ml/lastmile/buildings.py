"""Where a delivery may end inside a society or building.

Interior paths live in the same :class:`RestrictedNetwork` as streets: walkways,
stairs and lifts are pedestrian edges, and a lift outage is an ordinary access
report on the lift's barrier. This module only answers which node an address
refers to and how far the delivery rules allow a rider to go. Floors are never
derived from flat numbers: a unit is reachable only if the directory maps it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .address import AddressParts, name_key
from .contracts import Code, ReasonCode, identifier


class HandoffRule(Code):
    DOORSTEP = "doorstep"
    LOBBY = "lobby"
    GATE_ONLY = "gate_only"


@dataclass(frozen=True, slots=True, repr=False)
class BuildingRecord:
    """Authorized interior data for one tower or wing.

    ``authorized`` states that whoever controls the building supplied or approved
    the data and lets delivery riders inside.
    """

    building_id: str
    place_id: str
    tower: str
    rule: HandoffRule
    authorized: bool
    provenance: str
    lobby_node: str | None = None
    unit_nodes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("building_id", "place_id", "tower", "provenance"):
            identifier(getattr(self, name), name)
        object.__setattr__(self, "rule", HandoffRule(self.rule))
        object.__setattr__(self, "unit_nodes", dict(self.unit_nodes))

    def __repr__(self) -> str:
        return f"BuildingRecord(rule={self.rule}, units={len(self.unit_nodes)}, private=redacted)"


@dataclass(frozen=True, slots=True)
class FinalStop:
    """Permitted walking targets, deepest first. Empty means stop at the entrance."""

    building_id: str | None
    target_nodes: tuple[str, ...]
    reasons: tuple[ReasonCode, ...]
    #: Whether the first target is where the address and rules say to finish.
    complete: bool


class BuildingDirectory:
    """Lookup of :class:`BuildingRecord` by place and tower."""

    def __init__(self, records: Iterable[BuildingRecord]) -> None:
        self._records: dict[str, list[BuildingRecord]] = {}
        for record in sorted(records, key=lambda r: r.building_id):
            self._records.setdefault(record.place_id, []).append(record)

    def __repr__(self) -> str:
        return f"BuildingDirectory(places={len(self._records)})"

    def final_stop(self, place_id: str, address: AddressParts) -> FinalStop:
        """Resolve how far to walk; missing data or permission stops at the entrance."""
        records = self._records.get(place_id, [])
        wanted = address.tower or address.wing or address.tower_hint
        if wanted is not None:
            records = [r for r in records if name_key(r.tower) == name_key(wanted)]
        if len(records) != 1:
            return FinalStop(None, (), (ReasonCode.INTERIOR_NOT_MAPPED,), False)
        record = records[0]
        if not record.authorized:
            return FinalStop(
                record.building_id, (), (ReasonCode.INTERIOR_NOT_AUTHORIZED,), False
            )
        if record.rule is HandoffRule.GATE_ONLY:
            return FinalStop(record.building_id, (), (ReasonCode.HANDOFF_RULE,), True)
        if record.lobby_node is None:
            return FinalStop(record.building_id, (), (ReasonCode.INTERIOR_NOT_MAPPED,), False)
        if record.rule is HandoffRule.LOBBY:
            return FinalStop(
                record.building_id, (record.lobby_node,), (ReasonCode.HANDOFF_RULE,), True
            )
        unit = record.unit_nodes.get(_unit_key(address, record.tower))
        if unit is None:
            return FinalStop(
                record.building_id,
                (record.lobby_node,),
                (ReasonCode.INTERIOR_NOT_MAPPED,),
                False,
            )
        return FinalStop(record.building_id, (unit, record.lobby_node), (), True)


def _unit_key(address: AddressParts, tower: str) -> str:
    """The flat identifier without a repeated tower prefix (``B-402`` in tower B)."""
    flat = (address.flat or "").strip().upper()
    match = re.fullmatch(r"([A-Z]{1,2})\s*[-/]\s*(.+)", flat)
    return match.group(2) if match and match.group(1) == tower.strip().upper() else flat
