"""A fictional Vadodara neighbourhood for demos, tests and benchmarks.

Every name, coordinate, address, schedule and observation is invented. Nothing is
copied from OpenStreetMap or any delivery platform. The anchor point only places
the geometry at a realistic latitude.

Layout (metres east, north of the anchor; India drives on the left)::

      y=500  West Lane ---- Mill Road ----+==+---- Mill Road ---- Tamarind Lane
                |                         |  |                       | one-way
             west gate [Neelkamal]  east  |  |  footpath             v pickup door
      y=350     |      [Residency] gate   |  +<---- Kite Galli ------+
      y=300     +--[W]--towers--[E]-------+  |     (scooters only)   |
      y=200     +=========== flyover, no junction with arterial =====+
      y=100                               +<-+ legal U-turn
                                     northbound southbound
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise

from ..hmm_matching import RoadEdge
from ._geometry import LatLon, distance_m, from_xy
from .access import AccessReport, OpenWindow, ReportSource, WeeklySchedule
from .address import parse_address
from .buildings import BuildingDirectory, BuildingRecord, HandoffRule
from .contracts import (
    Access,
    LocationObservation,
    ObservationSource,
    Purpose,
    VehicleClass,
)
from .entrances import Entrance, EntranceSource
from .geocoding import LocalGazetteer, PlaceRecord, ResolutionLevel
from .network import Barrier, EdgeRules, RestrictedNetwork, RestrictionKind, TurnRestriction
from .planner import StopRequest
from .router import EdgePoint

ANCHOR: LatLon = (22.3000, 73.2000)
IST = timezone(timedelta(hours=5, minutes=30), "IST")
#: Monday 2 March 2026, 13:00 in Vadodara.
DEMO_NOW = datetime(2026, 3, 2, 13, 0, tzinfo=IST)
PROVENANCE = "fictional OpenTrace ML fixture, Apache-2.0"

M, C, P = VehicleClass.MOTORCYCLE, VehicleClass.CAR, VehicleClass.PEDESTRIAN
YES, NO = Access.ALLOWED, Access.PROHIBITED
_ROAD = {M: YES, C: YES, P: YES}
_VEHICLES = {M: YES, C: YES, P: NO}
_SCOOTER_LANE = {M: YES, C: NO, P: YES}
_WALK = {M: NO, C: NO, P: YES}


def at(x_m: float, y_m: float) -> LatLon:
    """Latitude and longitude of a point given in metres from the anchor."""
    return from_xy(x_m, y_m, ANCHOR)


_NODES: dict[str, tuple[float, float]] = {
    # Southbound carriageway (east side) and northbound carriageway (west side).
    "sb700": (6, 700), "sb500": (6, 500), "sb350": (6, 350), "sb260": (6, 260),
    "sb100": (6, 100), "sb-150": (6, -150),
    "nb-150": (-6, -150), "nb100": (-6, 100), "nb260": (-6, 260), "nb300": (-6, 300),
    "nb500": (-6, 500), "nb700": (-6, 700),
    "mill-mid": (60, 500), "mill-east": (150, 500),
    "lane350": (150, 350), "lane200": (150, 200), "path350": (60, 350),
    "west500": (-210, 500), "west300": (-210, 300), "west200": (-210, 200),
    "east-inside": (-25, 300), "west-inside": (-195, 300),
    "garden": (-90, 300), "tower-a": (-150, 330), "tower-b": (-90, 340), "tower-b-4": (-90, 340),
    "junction-a": (-150, 300), "tower-c": (-60, 270),
}

# edge_id, start, end, access, then rule overrides.
_EDGES: list[tuple[str, str, str, dict[VehicleClass, Access], dict[str, object]]] = []


def _one(edge_id: str, start: str, end: str, access: dict, **rules: object) -> None:
    _EDGES.append((edge_id, start, end, access, rules))


def _both(stem: str, start: str, end: str, access: dict, /, **rules: object) -> None:
    rules.setdefault("way_id", stem)
    _EDGES.append((f"{stem}-fwd", start, end, access, rules))
    _EDGES.append((f"{stem}-rev", end, start, access, rules))


_ARTERIAL = {"name": "Banyan Road", "road_class": "arterial", "divided": True, "width_m": 9.0}
_SB = {**_ARTERIAL, "way_id": "banyan-southbound"}
_NB = {**_ARTERIAL, "way_id": "banyan-northbound"}
_one("sb-1", "sb700", "sb500", _VEHICLES, **_SB)
_one("sb-2", "sb500", "sb350", _VEHICLES, **_SB)
_one("sb-3", "sb350", "sb260", _VEHICLES, **_SB)
_one("sb-4", "sb260", "sb100", _VEHICLES, **_SB)
_one("sb-5", "sb100", "sb-150", _VEHICLES, **_SB)
_one("nb-1", "nb-150", "nb100", _VEHICLES, **_NB)
_one("nb-2", "nb100", "nb260", _VEHICLES, **_NB)
_one("nb-3", "nb260", "nb300", _VEHICLES, **_NB)
_one("nb-4", "nb300", "nb500", _VEHICLES, **_NB)
_one("nb-5", "nb500", "nb700", _VEHICLES, **_NB)
_one("u-turn-south", "sb100", "nb100", _VEHICLES, road_class="median_opening", width_m=6.0)
# A gap people squeeze through: physically there, never permitted.
_one("broken-divider", "sb260", "nb260", {M: NO, C: NO, P: NO}, road_class="median_gap")
_both("mill-crossing", "sb500", "nb500", _VEHICLES, name="Mill Road", road_class="junction")
_both("mill-1", "sb500", "mill-mid", _ROAD, name="Mill Road", width_m=7.0)
_both("mill-2", "mill-mid", "mill-east", _ROAD, name="Mill Road", width_m=7.0)
_both("mill-west", "nb500", "west500", _ROAD, name="Mill Road", width_m=7.0)
_one("tamarind-1", "mill-east", "lane350", _ROAD, name="Tamarind Lane", width_m=4.0)
_one("tamarind-2", "lane350", "lane200", _ROAD, name="Tamarind Lane", width_m=4.0)
_both("kite-galli-east", "lane350", "path350", _SCOOTER_LANE, name="Kite Galli",
      road_class="galli", width_m=1.6)
_both("kite-galli-west", "path350", "sb350", _SCOOTER_LANE, name="Kite Galli",
      road_class="galli", width_m=1.6)
# Shorter than the lanes on the map, and foot-only whatever a rider would like.
_both("footpath", "mill-mid", "path350", {M: YES, C: NO, P: YES}, road_class="footpath",
      width_m=1.5)
_both("flyover", "lane200", "west200", _VEHICLES, name="Lotus Flyover", road_class="flyover",
      level=1, structure="bridge", width_m=7.0)
_both("west-lane-1", "west500", "west300", _ROAD, name="West Lane", width_m=4.0)
_both("west-lane-2", "west300", "west200", _ROAD, name="West Lane", width_m=4.0)
_both("west-gate-walk", "west300", "west-inside", _WALK, road_class="walkway")
_both("east-gate-walk", "nb300", "east-inside", _WALK, road_class="walkway")
_both("walk-a", "west-inside", "junction-a", _WALK, road_class="walkway")
_both("walk-tower-a", "junction-a", "tower-a", _WALK, road_class="walkway")
_both("walk-garden-west", "junction-a", "garden", _WALK, road_class="walkway")
_both("walk-garden-east", "garden", "east-inside", _WALK, road_class="walkway")
_both("walk-tower-b", "garden", "tower-b", _WALK, road_class="walkway")
_both("lift-b", "tower-b", "tower-b-4", _WALK, road_class="lift", structure="indoor",
      length_override_m=5.0)
_both("stairs-b", "tower-b", "tower-b-4", _WALK, road_class="stairs", structure="indoor",
      length_override_m=40.0)


def build_network(*, u_turn_open: bool = True) -> RestrictedNetwork:
    """The neighbourhood graph. ``u_turn_open=False`` removes the median permission."""
    edges, rules = [], []
    for edge_id, start, end, access, extra in _EDGES:
        edges.append(RoadEdge(edge_id, start, end, (at(*_NODES[start]), at(*_NODES[end]))))
        if edge_id == "u-turn-south" and not u_turn_open:
            access = {M: NO, C: NO, P: NO}
        rules.append(
            EdgeRules(edge_id, access, provenance=PROVENANCE, **extra)  # type: ignore[arg-type]
        )
    daytime = WeeklySchedule((OpenWindow(frozenset(range(7)), "06:00", "23:00"),), "Asia/Kolkata")
    return RestrictedNetwork(
        edges,
        rules,
        graph_version="neelkamal-fixture/1",
        provenance=PROVENANCE,
        turn_data_complete=True,
        restrictions=[
            # No U-turn at the Mill Road signal, in either direction (via the crossing).
            TurnRestriction("no-u-turn-sb", RestrictionKind.NO,
                            ("sb-1", "mill-crossing-fwd", "nb-5")),
            TurnRestriction("no-u-turn-nb", RestrictionKind.NO,
                            ("nb-4", "mill-crossing-rev", "sb-2")),
        ],
        barriers=[
            Barrier("east-gate", ("east-gate-walk-fwd", "east-gate-walk-rev"), daytime,
                    provenance=PROVENANCE),
            # No published hours, so without a fresh report its state is unknown.
            Barrier("west-gate", ("west-gate-walk-fwd", "west-gate-walk-rev"),
                    provenance=PROVENANCE),
            Barrier("lift-b", ("lift-b-fwd", "lift-b-rev"), standing=Access.ALLOWED,
                    provenance=PROVENANCE),
        ],
    )


def _box(x1: float, y1: float, x2: float, y2: float) -> tuple[LatLon, ...]:
    return at(x1, y1), at(x2, y1), at(x2, y2), at(x1, y2)


def build_gazetteer() -> LocalGazetteer:
    """Places, including a second society with the same name in another locality."""
    seen = DEMO_NOW - timedelta(days=30)

    def place(place_id: str, name: str, level: ResolutionLevel, x: float, y: float,
              radius: float, **extra: object) -> PlaceRecord:
        lat, lon = at(x, y)
        return PlaceRecord(
            place_id, name, level, lat, lon, radius, PROVENANCE, seen, **extra  # type: ignore
        )

    names = ("Neelkamal Soc", "Nilkamal Residency", "नीलकमल रेजीडेंसी", "નીલકમલ રેસિડેન્સી")
    return LocalGazetteer(
        [
            place("neelkamal-east", "Neelkamal Residency", ResolutionLevel.SOCIETY, -110, 320,
                  110, aliases=names, footprint=_box(-200, 250, -20, 400), street="Banyan Road",
                  locality="Kite Nagar", city="Vadodara", postal_code="390099"),
            place("neelkamal-south", "Neelkamal Residency", ResolutionLevel.SOCIETY, 900, -2600,
                  90, aliases=names, footprint=_box(820, -2680, 980, -2520), street="Harbour Road",
                  locality="Lotus Nagar", city="Vadodara", postal_code="390098"),
            place("hanuman-temple", "Hanuman Temple", ResolutionLevel.LANDMARK, 40, 420, 20,
                  aliases=("Hanuman Mandir", "हनुमान मंदिर", "હનુમાન મંદિર"), city="Vadodara"),
            place("kite-nagar", "Kite Nagar", ResolutionLevel.LOCALITY, 0, 300, 900,
                  aliases=("काइट नगर", "કાઇટ નગર"), city="Vadodara", postal_code="390099"),
            place("lotus-nagar", "Lotus Nagar", ResolutionLevel.LOCALITY, 900, -2600, 900,
                  city="Vadodara", postal_code="390098"),
        ],
        attribution=PROVENANCE,
    )


def build_directory() -> BuildingDirectory:
    """Tower A stops at the lobby, B allows doorstep, C has no approved interior data."""

    def tower(letter: str, rule: HandoffRule, authorized: bool, lobby: str,
              **units: str) -> BuildingRecord:
        return BuildingRecord(
            f"neelkamal-{letter.lower()}", "neelkamal-east", letter, rule, authorized, PROVENANCE,
            lobby, {key.removeprefix("u"): node for key, node in units.items()},
        )

    return BuildingDirectory(
        [
            tower("A", HandoffRule.LOBBY, True, "tower-a"),
            tower("B", HandoffRule.DOORSTEP, True, "tower-b", u402="tower-b-4"),
            tower("C", HandoffRule.DOORSTEP, False, "tower-c"),
        ]
    )


MERCHANT = "tawa-junction"


def build_pickup_entrances() -> tuple[Entrance, ...]:
    """A cloud kitchen's service door, its dining door and its previous premises."""
    recent, old = DEMO_NOW - timedelta(days=10), DEMO_NOW - timedelta(days=200)
    service, dining, former = at(147, 430), at(110, 497), at(-120, 503)
    return (
        Entrance("tawa-service-door", MERCHANT, *service, frozenset({Purpose.PICKUP}),
                 (EdgePoint("tamarind-1", 70.0),), EntranceSource.MERCHANT_CONFIRMED, recent,
                 stopping=YES, name="Service door", site_id="2026-premises"),
        Entrance("tawa-dining-door", MERCHANT, *dining, frozenset({Purpose.DELIVERY}),
                 (EdgePoint("mill-2-fwd", 50.0), EdgePoint("mill-2-rev", 40.0)),
                 EntranceSource.MERCHANT_CONFIRMED, recent, stopping=YES, name="Dining door",
                 site_id="2026-premises"),
        Entrance("tawa-old-kitchen", MERCHANT, *former, frozenset({Purpose.PICKUP}),
                 (EdgePoint("mill-west-fwd", 114.0), EdgePoint("mill-west-rev", 90.0)),
                 EntranceSource.MERCHANT_CONFIRMED, old, stopping=YES, name="Old counter",
                 site_id="2025-premises"),
    )


def build_gates(place_id: str = "neelkamal-east") -> tuple[Entrance, ...]:
    """The society's two gates."""
    seen = DEMO_NOW - timedelta(days=20)
    return (
        Entrance("west-gate", place_id, *at(-203, 300), frozenset({Purpose.DELIVERY}),
                 (EdgePoint("west-lane-1-fwd", 200.0), EdgePoint("west-lane-2-rev", 100.0)),
                 EntranceSource.AUTHORIZED, seen, stopping=YES, name="West Gate",
                 walk_node="west300", entry_edge_id="west-gate-walk-fwd", distinct_trips=14),
        Entrance("east-gate", place_id, *at(-16, 300), frozenset({Purpose.DELIVERY}),
                 (EdgePoint("nb-3", 40.0),), EntranceSource.AUTHORIZED, seen, stopping=YES,
                 name="East Gate", walk_node="nb300", entry_edge_id="east-gate-walk-fwd",
                 distinct_trips=9),
    )


def gate_report(
    report_id: str,
    target_id: str,
    is_open: bool,
    *,
    observed: datetime,
    hours: float = 4.0,
    source: ReportSource = ReportSource.SOCIETY,
    reporter: str = "desk",
) -> AccessReport:
    return AccessReport(
        report_id, target_id, is_open, observed, observed + timedelta(hours=hours), source, reporter
    )


ADDRESS = "Flat B-402, Tower B, Neelkamal Residency, Opp. Hanuman Mandir, Kite Nagar, Vadodara 390099"
#: Locality of one society, postal code of the other with the same name.
CONFLICTING_ADDRESS = "Flat B-402, Neelkamal Residency, Kite Nagar, Vadodara 390098"


@dataclass(frozen=True, slots=True, repr=False)
class Scenario:
    """Keyword arguments for :func:`plan_last_mile`, plus a name."""

    name: str
    arguments: dict[str, object]

    def __repr__(self) -> str:
        return f"Scenario({self.name})"


def build_scenario(name: str = "base") -> Scenario:
    """One of ``SCENARIOS``. All share the rider, pins and neighbourhood."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario; choose one of {', '.join(SCENARIOS)}")
    now = DEMO_NOW
    closed = gate_report("west-closed", "west-gate", False, observed=now - timedelta(minutes=30))
    expired = gate_report(
        "west-closed-old", "west-gate", False, observed=now - timedelta(days=1), hours=3
    )
    reports: list[AccessReport] = [closed]
    text, u_turn_open = ADDRESS, True
    if name in ("u_turn_blocked", "u_turn_blocked_expired_report"):
        u_turn_open = False
    if name in ("expired_gate_report", "u_turn_blocked_expired_report"):
        reports = [expired]
    if name == "conflicting_address":
        text = CONFLICTING_ADDRESS
    if name == "lift_outage":
        reports.append(gate_report("lift-out", "lift-b", False, observed=now - timedelta(hours=1)))
    if name == "tower_c":
        text = ADDRESS.replace("B-402, Tower B", "C-101, Tower C")
    rider = LocationObservation(
        *at(80, 497), 6.0, now - timedelta(seconds=3), ObservationSource.DEVICE_GPS,
        heading_deg=90.0, speed_m_s=5.0,
    )
    # The rear wall is nearer to the footpath than to the lane with the pickup door.
    merchant_pin = LocationObservation(
        *at(96, 430), 15.0, now - timedelta(days=60), ObservationSource.MERCHANT_PIN
    )
    # Inside the compound wall, a few steps from the west gate.
    customer_pin = LocationObservation(
        *at(-196, 306), 12.0, now - timedelta(minutes=20), ObservationSource.CUSTOMER_PIN
    )
    gazetteer = build_gazetteer()
    return Scenario(
        name,
        {
            "network": build_network(u_turn_open=u_turn_open),
            "rider": rider,
            "pickup": StopRequest(merchant_pin, build_pickup_entrances(), MERCHANT),
            "dropoff": StopRequest(
                customer_pin, build_gates(), address=parse_address(
                    text, country="IN", localities=gazetteer.localities
                )
            ),
            "now": now,
            "reports": tuple(reports),
            "geocoder": gazetteer,
            "directory": build_directory(),
        },
    )


SCENARIOS: tuple[str, ...] = (
    "base", "u_turn_blocked", "conflicting_address", "expired_gate_report",
    "u_turn_blocked_expired_report", "lift_outage", "tower_c",
)


def synthetic_fixes(
    line: Sequence[LatLon],
    *,
    start: datetime,
    speed_m_s: float,
    interval_s: float = 2.0,
    accuracy_m: float = 5.0,
    noise_m: float = 0.0,
    rng: object | None = None,
) -> list[LocationObservation]:
    """Fixes at a constant speed along a line, with optional Gaussian noise.

    ``noise_m`` is the per-axis standard deviation and needs a ``random.Random``.
    """
    lengths = [distance_m(a, b) for a, b in pairwise(line)]
    total, fixes, travelled = sum(lengths), [], 0.0
    step = 0
    while True:
        remaining, index = travelled, 0
        while index < len(lengths) - 1 and remaining > lengths[index]:
            remaining -= lengths[index]
            index += 1
        ratio = min(1.0, remaining / lengths[index]) if lengths and lengths[index] else 0.0
        a, b = line[index], line[min(index + 1, len(line) - 1)]
        point = (a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1]))
        if noise_m and rng is not None:
            east, north = rng.gauss(0, noise_m), rng.gauss(0, noise_m)  # type: ignore[attr-defined]
            point = from_xy(east, north, point)
        fixes.append(
            LocationObservation(
                *point, accuracy_m, start + timedelta(seconds=step * interval_s),
                ObservationSource.SYNTHETIC,
            )
        )
        if travelled >= total:
            return fixes
        step += 1
        travelled = min(total, step * interval_s * speed_m_s)


def shift(observation: LocationObservation, seconds: float) -> LocationObservation:
    """The same position measured ``seconds`` later."""
    return replace(observation, observed_at=observation.observed_at + timedelta(seconds=seconds))
