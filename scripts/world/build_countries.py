"""Rebuild the country and currency tables from public sources.

    python scripts/world/build_countries.py --cldr cldr/ --tzdata /usr/share/zoneinfo

``--cldr`` holds ``supplementalData.xml``, ``units.xml`` and ``en.xml`` from a current
CLDR release, and ``postalCodeData.xml`` from release 27, the last to carry it
(https://github.com/unicode-org/cldr, Unicode-3.0). Run it with ``--check`` to compare
instead of writing. The package itself reads only the JSON this writes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from defusedxml.ElementTree import parse

ROOT = Path(__file__).parents[2]
TARGET = ROOT / "src/opentrace_ml/world/countries.json"
GO_TARGET = ROOT / "go/currencies.json"

#: Countries and territories that drive on the left. Checked against the driving side
#: that Overture Maps records for each country; see docs/WORLDWIDE.md.
LEFT = {
    "AG", "AI", "AU", "BB", "BD", "BM", "BN", "BS", "BT", "BW", "CC", "CK", "CX", "CY", "DM",
    "FJ", "FK", "GB", "GD", "GG", "GS", "GY", "HK", "ID", "IE", "IM", "IN", "JE", "JM", "JP",
    "KE", "KI", "KN", "KY", "LC", "LK", "LS", "MO", "MS", "MT", "MU", "MV", "MW", "MY", "MZ",
    "NA", "NF", "NP", "NR", "NU", "NZ", "PG", "PK", "PN", "SB", "SC", "SG", "SH", "SR", "SZ",
    "TC", "TH", "TK", "TL", "TO", "TT", "TV", "TZ", "UG", "VC", "VG", "VI", "WS", "ZA", "ZM",
    "ZW",
}
#: ISO 4217 minor-unit digits other than two.
DIGITS = {
    **dict.fromkeys(["BIF", "CLP", "DJF", "GNF", "ISK", "JPY", "KMF", "KRW", "PYG", "RWF", "UGX", "UYI", "VND", "VUV", "XAF", "XOF", "XPF"], 0),
    **dict.fromkeys(["BHD", "IQD", "JOD", "KWD", "LYD", "OMR", "TND"], 3),
    **dict.fromkeys(["CLF", "UYW"], 4),
}
#: Formats introduced or changed after CLDR 27, and rules it stated too loosely.
POSTAL = {
    "CO": r"\d{6}", "EC": r"\d{6}", "IE": r"[AC-FHKNPRTV-Y]\d[0-9W] ?[0-9AC-FHKNPRTV-Y]{4}",
    "IN": r"[1-9]\d{5}", "IR": r"\d{5}-?\d{5}", "KR": r"\d{5}", "SG": r"\d{6}", "TW": r"\d{3}(?:\d{2,3})?",
    "VN": r"\d{5,6}", "ZA": r"\d{4}", "PE": r"\d{5}", "MT": r"[A-Z]{3} ?\d{2,4}",
    "GB": r"GIR ?0AA|[A-Z]{1,2}\d[A-Z\d]? ?\d[ABD-HJLNP-UW-Z]{2}", "KZ": r"\d{6}",
    "BR": r"\d{5}-?\d{3}", "CL": r"\d{3}-?\d{4}", "LB": r"\d{4}(?: ?\d{4})?",
    "SA": r"\d{5}(?:-\d{4})?", "JP": r"\d{3}-?\d{4}", "AR": r"[A-HJ-NP-Z]?\d{4}(?:[A-Z]{3})?",
    "LT": r"(?:LT-)?\d{5}", "LV": r"(?:LV-)?\d{4}", "MD": r"(?:MD-)?\d{4}", "AZ": r"(?:AZ ?)?\d{4}",
    "AF": r"\d{4}", "AI": r"(?:AI-)?2640", "AL": r"\d{4}", "BL": r"97\d{3}", "BT": r"\d{5}",
    "CU": r"\d{5}", "GI": r"GX11 ?1AA", "IL": r"\d{5}(?:\d{2})?", "KH": r"\d{5,6}",
    "KY": r"KY\d-?\d{4}", "MF": r"97\d{3}", "MM": r"\d{5}", "MN": r"\d{5,6}", "MU": r"\d{5}",
    "MZ": r"\d{4}", "NA": r"\d{5}", "NI": r"\d{5}", "SD": r"\d{5}", "SO": r"[A-Z]{2} ?\d{5}",
    "SV": r"(?:CP )?\d{4}", "TZ": r"\d{4,5}", "VC": r"VC\d{4}", "VG": r"VG\d{4}",
}


def same_clock(first: str, second: str) -> bool:
    """Whether two zones agree on every day of the next years."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    a, b = ZoneInfo(first), ZoneInfo(second)
    days = (start + timedelta(days=d) for d in range(365 * 4))
    return all(t.astimezone(a).utcoffset() == t.astimezone(b).utcoffset() for t in days)


def zones(tzdata: Path) -> dict[str, list[str]]:
    """Zones per country: one name when the whole country shares a clock, else all."""
    found: dict[str, list[str]] = {}
    for line in (tzdata / "zone.tab").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        code, _, name = line.split("\t")[:3]
        found.setdefault(code, []).append(name)
    return {
        code: names[:1] if all(same_clock(names[0], n) for n in names) else names
        for code, names in found.items()
    }


def build(cldr: Path, tzdata: Path) -> dict[str, object]:
    main = parse(cldr / "supplementalData.xml").getroot()
    names = {
        t.get("type"): t.text
        for t in parse(cldr / "en.xml").getroot().iterfind(".//territories/territory")
        if t.get("alt") is None
    }
    postal = {}
    for item in parse(cldr / "postalCodeData.xml").getroot().iter("postCodeRegex"):
        pattern = re.sub(r"\[([ -])\]", r"\1", item.text.strip())
        pattern = pattern.replace("(", "(?:").replace("(?:?:", "(?:")
        if re.fullmatch(pattern, ""):  # "(...)?" says that an address may omit it
            pattern = pattern.removesuffix("?")
        postal[item.get("territoryId")] = pattern
    postal.update(POSTAL)
    today = datetime.now(timezone.utc).date().isoformat()
    money: dict[str, list[str]] = {}
    for region in main.iterfind(".//currencyData/region"):
        money[region.get("iso3166")] = [
            c.get("iso4217") for c in region.iter("currency")
            if c.get("tender") != "false" and c.get("from", "0") <= today
            and (c.get("to") or "9") > today and c.get("iso4217") != "XXX"
        ]
    speech: dict[str, list[str]] = {}
    for item in main.iterfind(".//territoryInfo/territory"):
        spoken = [
            (-float(p.get("populationPercent")), p.get("type")) for p in item.iter("languagePopulation")
            if (p.get("officialStatus") or "").startswith(("official", "de_facto"))
        ]
        speech[item.get("type")] = [name for _, name in sorted(spoken)]
    miles: set[str] = set()
    for rule in parse(cldr / "units.xml").getroot().iterfind(".//unitPreferences[@usage='road']/*"):
        if rule.text == "mile":
            miles.update(rule.get("regions").split())
    clocks = zones(tzdata)
    countries = {}
    for code in sorted(clocks):
        countries[code] = {
            "name": names[code],
            "currencies": money.get(code, []),
            "timezones": clocks[code],
            "languages": speech.get(code, []),
            "postal": postal.get(code),
            "left": code in LEFT,
            "miles": code in miles,
        }
    used = {c for item in countries.values() for c in item["currencies"]}
    return {
        "source": "Unicode CLDR (Unicode-3.0), IANA tz database (public domain)",
        "currencies": {c: DIGITS.get(c, 2) for c in sorted(used | {"CLF", "UYI", "UYW"})},
        "countries": countries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cldr", type=Path, required=True)
    parser.add_argument("--tzdata", type=Path, default=Path("/usr/share/zoneinfo"))
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    args = parser.parse_args()
    tables = build(args.cldr, args.tzdata)
    rows = ",\n".join(
        f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
        for k, v in tables["countries"].items()  # type: ignore[attr-defined]
    )
    money = json.dumps(tables["currencies"])
    text = (
        f'{{\n "source": {json.dumps(tables["source"])},\n "currencies": {money},\n'
        f' "countries": {{\n{rows}\n }}\n}}\n'
    )
    wanted = {TARGET: text, GO_TARGET: json.dumps(tables["currencies"], indent=1) + "\n"}
    if args.check:
        stale = [p.name for p, t in wanted.items() if p.read_text(encoding="utf-8") != t]
        print("stale: " + ", ".join(stale) if stale else "up to date")
        return bool(stale)
    for path, content in wanted.items():
        path.write_text(content, encoding="utf-8")
    print(f"{len(tables['countries'])} countries and territories")  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    sys.exit(main())
