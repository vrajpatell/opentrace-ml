"""The library must not assume a country. Addresses here are of public places."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from opentrace_ml import OpenTrace, world
from opentrace_ml.fieldkit import REGIONS, conditional, coverage, run_case, save_dataset
from opentrace_ml.fieldkit import dataset as datasets
from opentrace_ml.fieldkit.addresses import AddressBook
from opentrace_ml.fieldkit.builder import RoadRecord, build_network, default_access
from opentrace_ml.fieldkit.dataset import Dataset
from opentrace_ml.fieldkit.doors import serving_points
from opentrace_ml.fieldkit.layers import Building, BuildingLayer, MapPlace
from opentrace_ml.fieldkit.manifest import DatasetError, DatasetManifest, Source
from opentrace_ml.fieldkit.osm import way_rules
from opentrace_ml.fieldkit.street_addresses import (
    AddressPoint,
    StreetIndex,
    address_keys,
    from_listings,
)
from opentrace_ml.lastmile import SCOOTER, Access, VehicleClass, parse_address
from opentrace_ml.lastmile._geometry import from_xy

ROOT = Path(__file__).parents[1]
NOW = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)
MOTORCYCLE, FOOT = VehicleClass.MOTORCYCLE, VehicleClass.PEDESTRIAN

# --- Countries and money ---


def test_every_country_has_usable_facts():
    found = world.countries()
    assert len(found) > 240
    for item in found.values():
        assert item.timezones and (item.currencies or item.code == "AQ"), item.code
        for zone in item.timezones:
            conditional.open_outside([(0, 60)], zone)
        assert item.postal_pattern is None or not item.is_postal_code("")
        assert item.road_unit in ("km", "mi")


@pytest.mark.parametrize(
    ("code", "left", "currency", "zone", "good", "bad"),
    [
        ("IN", True, "INR", "Asia/Kolkata", "390001", "090001"),
        ("US", False, "USD", None, "10118", "1011"),
        ("GB", True, "GBP", "Europe/London", "SW1A 2AA", "12345"),
        ("JP", True, "JPY", "Asia/Tokyo", "104-0061", "10400"),
        ("BR", False, "BRL", None, "01310-100", "0131"),
        ("AU", True, "AUD", None, "2000", "20000"),
        ("KE", True, "KES", "Africa/Nairobi", "00100", "1"),
    ],
)
def test_known_countries(code, left, currency, zone, good, bad):
    item = world.country(code)
    assert (item.drives_on_left, item.currency, item.timezone) == (left, currency, zone)
    assert item.is_postal_code(good) and not item.is_postal_code(bad)


def test_places_without_postal_codes_accept_none():
    assert world.country("AE").postal_pattern is None
    with pytest.raises(ValueError):
        world.country("XX")


def test_money_uses_each_currency_s_own_minor_unit():
    assert world.format_money(1250, "USD") == "USD 12.50"
    assert world.format_money(500, "JPY") == "JPY 500"
    assert world.format_money(1250, "KWD") == "KWD 1.250"
    with pytest.raises(world.CurrencyError):
        world.format_money(1, "ABC")


def test_go_and_python_share_one_currency_table():
    table = json.loads((ROOT / "go/currencies.json").read_text())
    assert len(table) > 150
    assert all(world.minor_units(code) == digits for code, digits in table.items())


def test_presets_cover_the_benchmark_cities():
    assert {r.country for r in REGIONS.values()} >= {
        "US", "GB", "FR", "JP", "KR", "TH", "ID", "IN", "AE", "SA", "KE", "NG", "BR", "CO", "AU",
        "NZ",
    }
    for item in REGIONS.values():
        assert item.timezone in world.country(item.country).timezones
    assert (REGIONS["sydney"].utm_epsg, REGIONS["new_york"].utm_epsg) == (32756, 32618)


# --- Addresses ---


@pytest.mark.parametrize(
    ("text", "country", "postal_code", "keys"),
    [
        ("350 Fifth Avenue, New York, NY 10118", "US", "10118", ["350|5th avenue"]),
        ("350 5th Ave Ste 300, New York, NY 10118-0110", "US", "10118-0110", ["350|5th avenue"]),
        ("48 POLAND STREET, London W1F 7ND", "GB", "W1F 7ND", ["48|poland street"]),
        ("10 Rue de Rivoli, 75004 Paris", "FR", "75004", ["10|rue de rivoli"]),
        ("東京都中央区銀座4丁目12-15 104-0061", "JP", "104-0061", ["銀座|4-12-15"]),
        ("銀座4-12-15", "JP", None, ["銀座|4-12-15"]),
        ("46 Kenyatta Avenue, Nairobi 00100", "KE", "00100", ["46|kenyatta avenue"]),
    ],
)
def test_addresses_are_read_by_country(text, country, postal_code, keys):
    assert parse_address(text, country=country).postal_code == postal_code
    assert address_keys(text, country)[:1] == keys


def test_numbers_after_the_street_and_indian_addresses():
    assert "1578|avenue paulista" in address_keys("Avenida Paulista, 1578, São Paulo", "BR")
    assert "1578|avenue paulista" in address_keys(
        "Av. Paulista, 1578 - Bela Vista, São Paulo - SP, 01310-200", "BR")
    assert "1|jalan m h thamrin" in address_keys("Jl. M.H. Thamrin No. 1, Jakarta", "ID")
    assert address_keys("Cra 7 # 71-21, Bogotá", "CO") == ["71-21|carrera 7"]
    assert "56|clarence street" in address_keys("Level 3/56 Clarence St, Sydney", "AU")
    assert address_keys("B-404 Sunrise Residency, 12 Station Road", "IN") == []


def test_an_address_without_a_country_gets_no_postal_code():
    parts = parse_address("350 Fifth Avenue, 10118")
    assert (parts.country, parts.postal_code) == (None, None)


def test_listings_must_agree_before_an_address_is_kept():
    here = (40.7484, -73.9857)
    near, far = from_xy(20, 5, here), from_xy(900, 0, here)
    agreed = [("350 5th Ave", "10118", here), ("350 Fifth Avenue, Fl 3", "10118-0001", near)]
    points = from_listings(agreed, "US")
    assert [(p.key, p.area, p.listings) for p in points] == [("350|5th avenue", "10118", 2)]
    assert "350" not in points[0].address_id and "avenue" not in points[0].address_id
    assert from_listings(agreed[:1], "US") == []  # One listing may be a home.
    assert from_listings([agreed[0], ("350 5th Ave", "10118", far)], "US") == []


def test_an_address_in_two_places_stays_unresolved():
    a = AddressPoint("1|high street", "N1", 51.53, -0.10, 3)
    b = AddressPoint("1|high street", "SE1", 51.50, -0.09, 3)
    index = StreetIndex([a, b], "GB")
    assert index.find("1 High Street, London", None) is None
    assert index.find("1 High Street, London N1 9AA", "N1 9AA") == a
    assert index.find("1 High Street, London E1 6AN", "E1 6AN") is None


# --- Roads ---


def test_class_defaults_depend_on_the_country():
    assert default_access("motorway", "IN")[MOTORCYCLE] is Access.PROHIBITED
    assert default_access("motorway", "DE")[MOTORCYCLE] is Access.UNKNOWN
    assert default_access("motorway")[MOTORCYCLE] is Access.UNKNOWN
    assert default_access("cycleway", "NL")[FOOT] is Access.UNKNOWN
    for country in ("IN", "US", None):
        assert default_access("motorway", country)[FOOT] is Access.PROHIBITED
        assert default_access("residential", country)[MOTORCYCLE] is Access.ALLOWED


def _divided(centre, **place):
    """Two one-way carriageways 30 m apart, running north and south."""
    def road(name, x, y0, y1):
        line = (from_xy(x, y0, centre), from_xy(x, y1, centre))
        nodes = ((f"{name}a", 0.0), (f"{name}b", 1.0))
        rules = tuple(way_rules({"highway": "primary", "oneway": "yes"}))
        return RoadRecord(name, line, nodes, "primary", name, "test", rules=rules)
    return build_network(
        [road("north", -15, 0, 400), road("south", 15, 400, 0)],
        graph_version="t", provenance="test", **place,
    )


@pytest.mark.parametrize("latitude", [1.3, 22.3, 51.5, 69.6, -33.9])
def test_divided_roads_are_found_at_every_latitude(latitude):
    assert _divided((latitude, 18.9)).report.counts["divided_edges"] == 2


def _dataset(country, zone, centre=(40.0, -75.0), **layers):
    place = {"country": country, "timezone": zone}
    built = _divided(centre, **place)
    house = Building(
        "house", tuple(from_xy(x, y, centre) for x, y in
                       ((-45, 190), (-25, 190), (-25, 210), (-45, 210))), "test")
    manifest = DatasetManifest(
        "elsewhere", "1", NOW.isoformat(), "public", "real_map",
        (centre[1] - 0.02, centre[0] - 0.02, centre[1] + 0.02, centre[0] + 0.02),
        (Source("test", "1", "CC0-1.0", "https://example.org", "none", "https://example.org",
                NOW.isoformat()),), {}, **place,
    )
    return Dataset(manifest, built.network, BuildingLayer.build([house]), **layers)


@pytest.mark.parametrize(("country", "side"), [("GB", "north"), ("US", None), (None, None)])
def test_the_kerb_side_follows_the_country(country, side):
    """West of a divided road, the near carriageway runs north where traffic keeps left."""
    data = _dataset(country, "UTC")
    found = serving_points(data, from_xy(-28, 200, (40.0, -75.0)), SCOOTER, radius_m=30)
    near = {p.edge_id.partition("#")[0] for p in found}
    # Where traffic keeps right, a rider going north has the point across the divider.
    assert near == ({side} if side else set())


def test_road_hours_need_a_time_zone_and_follow_daylight_saving():
    windows = conditional.parse_windows("Mo-Fr 08:00-09:00")
    schedule = conditional.open_outside(windows, "Europe/London")
    # 07:30 UTC is 07:30 in winter and 08:30 in summer.
    assert schedule.is_open(datetime(2027, 1, 13, 7, 30, tzinfo=timezone.utc))
    assert not schedule.is_open(datetime(2027, 7, 14, 7, 30, tzinfo=timezone.utc))
    tags = {"highway": "residential", "motor_vehicle:conditional": "no @ (Mo-Fr 08:00-09:00)"}
    line = (from_xy(0, 0, (51.5, 0.0)), from_xy(0, 100, (51.5, 0.0)))
    road = RoadRecord("r", line, (("a", 0.0), ("b", 1.0)), "residential", "r", "test",
                      rules=tuple(way_rules(tags)))
    without = build_network([road], graph_version="t", provenance="test")
    assert without.report.counts["timed_barriers_without_time_zone"] > 0
    assert all(b.schedule is None and b.standing is Access.UNKNOWN
               for b in without.network.barriers.values())


# --- One engine, any place ---


CENTRE = (40.0, -75.0)
SHOP = from_xy(-35, 200, CENTRE)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    far = from_xy(600, 600, CENTRE)
    data = _dataset(
        "US", "America/New_York",
        building_names={"house": "Example Tower"},
        places=(MapPlace("place:far", "Example Tower", "hotel", *far),
                MapPlace("place:cafe", "Corner Cafe", "cafe", *SHOP)),
        addresses=(AddressPoint("12|example avenue", "19104", *SHOP, 3),),
    )
    save_dataset(data, tmp_path / "elsewhere")
    monkeypatch.setenv("OPENTRACE_FIELDKIT_DATA", str(tmp_path))
    monkeypatch.setattr(datasets, "_LOADED", {})
    return data


def test_engine_answers_where_a_map_is_installed(installed):
    engine = OpenTrace(region="auto", language="auto", device="cpu")
    good = engine.validate_pin("12 Example Ave, Philadelphia, PA 19104", *SHOP, accuracy_m=5)
    assert (good.status, good.verdict, good.needs_confirmation) == ("ok", "consistent", False)
    assert good.confidence > 0.9 and good.dataset_id == "elsewhere"
    assert "position_from_listing" in good.findings
    assert any("Vadodara" in line for line in good.limitations)
    away = engine.validate_pin("12 Example Ave, Philadelphia, PA 19104", *from_xy(700, 0, SHOP))
    assert away.needs_confirmation and away.verdict == "ambiguous" and away.confidence is None
    assert "40." not in repr(away.alternative_entrances)


def test_engine_says_when_it_does_not_know(installed):
    engine = OpenTrace()
    lost = engine.validate_pin("10 Rue de Rivoli, 75004 Paris", 48.8556, 2.36)
    assert (lost.status, lost.reason, lost.confidence) == ("unavailable", "no_map_here", None)
    assert lost.needs_confirmation and engine.coverage(48.8556, 2.36) is None
    unread = engine.validate_pin("99 Nowhere Lane", *SHOP)
    assert (unread.status, unread.reason) == ("unavailable", "address_not_resolved")
    assert unread.needs_confirmation
    with pytest.raises(ValueError):
        engine.validate_pin("12 Example Ave", 91, 0)


def test_engine_promises_only_what_exists():
    for wrong in ({"device": "cuda"}, {"language": "fr"}, {"vehicle": "drone"}):
        with pytest.raises(ValueError):
            OpenTrace(**wrong)
    with pytest.raises(DatasetError):
        OpenTrace(region="not_installed").validate_pin("x", 0, 0)


def test_an_outline_outranks_a_distant_listing_of_the_same_name(installed):
    match = AddressBook(installed).match("Example Tower, Philadelphia")
    assert (match.destination_id, match.positions_disagree) == ("house", True)
    answer = OpenTrace().validate_pin("Example Tower", *from_xy(600, 600, CENTRE), accuracy_m=5)
    # The pin is at the listing. That is a question, not a wrong pin.
    assert (answer.verdict, answer.confidence) == ("ambiguous", None)


def test_names_in_other_languages_and_short_forms_are_found():
    data = _dataset("AE", "Asia/Dubai", building_names={"house": "برج خليفة"},
                    other_names={"house": ("Burj Khalifa", "The Tower")})
    book = AddressBook(data)
    for text in ("Burj Khalifa, Dubai", "برج خليفة, Dubai", "Tower"):
        assert book.match(text).destination_id == "house", text


def test_a_street_beside_a_number_is_not_the_name_of_a_place():
    for name in ("St George", "George Street"):
        book = AddressBook(_dataset("AU", "Australia/Sydney", building_names={"house": name}))
        assert book.match("455 George Street, Sydney NSW 2000").destination_id is None
    swapped = AddressBook(_dataset("GB", "UTC", building_names={"house": "Park Tower"}))
    assert swapped.match("Tower Park, London").destination_id is None
    assert swapped.match("Park Tower, London").destination_id == "house"


def test_coverage_names_the_gaps(installed):
    found = coverage(installed)
    assert (found.country, found.counts["listed_addresses"]) == ("US", 1)
    assert math.isclose(found.road_km, 0.8, abs_tol=0.01)
    assert any("Turn bans" in g for g in found.gaps)
    assert any("No gates" in g for g in found.gaps)
    bare = coverage(_dataset(None, None))
    assert any(g.startswith("Country unknown") for g in bare.gaps)
    assert any(g.startswith("Time zone unknown") for g in bare.gaps)
    json.dumps(found.to_dict())


def test_place_facts_survive_storage_and_are_checked(installed):
    data = datasets.load_dataset("elsewhere")
    assert (data.country, data.manifest.timezone, data.drives_on_left) == (
        "US", "America/New_York", False)
    assert data.addresses[0].key == "12|example avenue"
    assert data.building_names == {"house": "Example Tower"}
    for country, zone in (("us", "UTC"), ("XX", "UTC"), ("US", "Mars/Base")):
        with pytest.raises(ValueError):
            _dataset(country, zone)


def test_the_json_service_works_outside_india(installed):
    answer = run_case({
        "schema_version": "1.0", "operation": "rank_entrances", "dataset_id": "elsewhere",
        "inputs": {"origin": {"position": list(from_xy(-15, 20, CENTRE))[::-1], "accuracy_m": 5},
                   "address": "Corner Cafe, Philadelphia"},
        "options": {"now": NOW.isoformat()},
    })
    assert answer["status"] in ("needs_confirmation", "unavailable")
    assert answer["data"].get("selected_id") is None
