"""Check address points against business listings they have not seen.

    python scripts/world/measure_listing_addresses.py raw/midtown --country US

Holds out a fifth of the listings, learns address points from the rest, and reports how
many held-out addresses are found and how far away. It measures agreement between
listings, not accuracy: listings may copy one another or share a geocoder.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from opentrace_ml.fieldkit.overture_layers import read_listing_addresses
from opentrace_ml.fieldkit.street_addresses import StreetIndex, from_listings
from opentrace_ml.lastmile._geometry import distance_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("raw", type=Path, help="folder written by prepare.py download")
    parser.add_argument("--country", required=True)
    args = parser.parse_args()
    listings = read_listing_addresses(args.raw / "place.parquet")
    random.Random(1).shuffle(listings)
    cut = len(listings) // 5
    index = StreetIndex(from_listings(listings[cut:], args.country), args.country)
    gaps = []
    for line, postal, position in listings[:cut]:
        point = index.find(line, postal)
        if point is not None:
            gaps.append(distance_m(position, (point.latitude, point.longitude)))
    gaps.sort()
    print(json.dumps({
        "held_out": cut, "found_share": round(len(gaps) / cut, 3) if cut else None,
        "gap_m": {
            f"p{q}": round(gaps[min(len(gaps) - 1, len(gaps) * q // 100)], 1) for q in (50, 90, 95)
        } if gaps else None,
        "over_100_m_share": round(sum(g > 100 for g in gaps) / len(gaps), 4) if gaps else None,
    }))


if __name__ == "__main__":
    main()
