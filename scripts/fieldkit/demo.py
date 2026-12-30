"""Show the fieldkit on real streets of Vadodara, offline.

    python scripts/fieldkit/demo.py
    python scripts/fieldkit/demo.py --geojson demo.geojson   # open it in any map viewer

The map is real. The customer, the pin and the rider are invented.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from opentrace_ml.fieldkit import run_case

EXAMPLES = Path(__file__).resolve().parents[2] / "spec" / "fieldkit" / "v1" / "examples"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--geojson", type=Path)
    args = parser.parse_args()
    answers = {
        name: run_case(json.loads((EXAMPLES / f"real_map.{name}.request.json").read_text()))
        for name in ("validate_pin", "rank_entrances", "plan_route")
    }
    pin, gates, plan = (answers[n]["data"] for n in answers)
    print(f"Pin: {pin['verdict']}, {pin['gap_m']:.0f} m from the building,"
          f" {pin['wrong_probability']:.0%} likely to be meant for another place")
    for option in pin["alternatives"]:
        print(f"  offer: {option['source']} {option['entrance_id'] or ''}")
    print(f"Entrance: {gates['decision']}, best guess {gates['suggested_id']}")
    for gate in gates["entrances"]:
        print(f"  {gate['entrance_id']}: {gate['state']}"
              f" ({', '.join(gate['reasons']) or 'no remarks'})")
    print(f"Route: {plan['distance_m']:.0f} m, to confirm: {', '.join(plan['questions'])}")
    for leg in plan["legs"]:
        print(f"  {leg['mode']} {leg['distance_m']:.0f} m along"
              f" {', '.join(leg['streets']) or 'unnamed streets'}")
    provenance = answers["plan_route"]["provenance"]
    print(f"Map: {provenance['dataset_version']}, {provenance['attribution']}")
    if args.geojson:
        features = [f for a in answers.values() for f in a["geojson"]["features"]]
        args.geojson.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        print(f"Wrote {len(features)} features to {args.geojson}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
