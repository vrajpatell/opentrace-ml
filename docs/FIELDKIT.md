# Fieldkit: last-mile delivery on real maps

`opentrace_ml.fieldkit` connects [last-mile delivery](LAST_MILE.md) to real map data. It
prepares a city from open sources, checks customer pins against real buildings, routes on
real streets, and answers through one JSON function that a web service can call.

The maps are real. **The deliveries used to test it are not**: pins, riders and doors were
simulated, so no figure here is field accuracy. Results and limits are in
[Evaluation and field trials](FIELD_EVALUATION.md).

## Try it

No account, key or download is needed. A small part of central Vadodara ships with the
package.

```bash
pip install -e . && python scripts/fieldkit/demo.py
```

```text
Pin: likely_mismatch, 58 m from the building, 83% likely to be meant for another place
  offer: mapped gate:n11820485092
  offer: mapped gate:n11820485091
Entrance: needs_confirmation, best guess gate:n11820485091
...
Route: 1878 m, to confirm: confirm_destination_entrance, confirm_unverified_roads, check_turn_signs
  ride 1719 m along Gotri Road, Vuda Road, Vuda Cirlce, Krunal Char Rasta Road
  walk 158 m along unnamed streets
```

`--geojson demo.geojson` writes the same result for a map viewer.

## The JSON contract

```python
from opentrace_ml.fieldkit import run_case

response = run_case({
    "schema_version": "1.0",
    "operation": "plan_route",
    "dataset_id": "vadodara_demo",
    "inputs": {
        "origin": {"position": [73.1300, 22.3180], "accuracy_m": 8.0},
        "destination": {"position": [73.1350, 22.3200]},
    },
    "options": {"vehicle": "scooter"},
})
```

`run_case` never raises for a bad request; it returns `status: "error"`. Schemas are in
`spec/fieldkit/v1/`, one per operation, and `spec/fieldkit/v1/examples/` holds requests
with their exact responses. CI checks that schemas, examples and code agree.

| Operation | Answers | Needs |
| --- | --- | --- |
| `validate_pin` | Does the pin fit the building? What can be offered instead? | `pin`, and `destination_id` or `address` |
| `rank_entrances` | Which gate can this vehicle reach? | `origin`, and `destination_id` or `address` |
| `plan_route` | A permitted ride, with a pickup and a walk if needed | `origin`, `destination` |
| `process_trace` | A smoothed trace matched to roads, with its gaps | `fixes`, consent for `trace_processing` |
| `audit_trip` | Observed distance, and a payout compared with your rate card | `fixes`, trip times, consent for `distance_audit` |
| `benchmark` | A small simulated test of a dataset | nothing |

| Status | Meaning for a screen |
| --- | --- |
| `ok` | Use the result. |
| `needs_confirmation` | Show the result and ask. `data` says what to ask, for example in `questions`. |
| `unavailable` | No answer is possible. `data.code` says why, or `data.decision` for entrances. Do not show a guess. |
| `error` | The request is wrong. `data.code` and `data.message` say how. |

Positions are WGS84 `[longitude, latitude]`, distances metres, durations seconds, money
whole minor units of the rate card's currency (cents, paise, yen), and times ISO 8601 with an offset. `null` means *not known* and is never
zero. `warnings` holds plain sentences to show. Show `provenance.attribution` next to every map. Durations come from a fixed speed
and are not arrival times. `options.now` fixes the clock for tests.

IDs come from the dataset: buildings and compounds from `rank_entrances` or your own
records, places as `place:…`, gates as `gate:…`. Dataset IDs are names, never paths, and a
private dataset cannot be opened through `run_case`.

Two datasets are always installed: `synthetic_town`, invented, where every rule appears
once, and `vadodara_demo`.

## Prepare a city

```bash
pip install -e '.[fieldkit]'
```

```bash
python scripts/fieldkit/prepare.py download --region vadodara --raw raw/vadodara
```

```bash
python scripts/fieldkit/prepare.py build --raw raw/vadodara --dataset-id vadodara_city
```

Only `download` uses the network. It reads the parts of
[Overture Maps](https://docs.overturemaps.org/attribution/) files that touch the city, so
nothing else is transferred, and records the release and a checksum per file. `build`
works offline and gives the same bytes for the same input. The result goes to
`~/.cache/opentrace-ml/fieldkit`, or to `--out`; `OPENTRACE_FIELDKIT_DATA` adds a folder
to search. Vadodara takes about two minutes to build and about 900 MB of memory to use.

- `--region` knows Vadodara, Ahmedabad, Bengaluru, Mumbai, Hyderabad, Pune and Delhi.
  Only Vadodara has been built and measured. `--box west,south,east,north` takes any area.
- `--google` adds outlines from
  [Google Open Buildings](https://sites.research.google/gr/open-buildings/) where no
  mapped building stands. In Vadodara that raises the count from 209,798 to 397,393. It
  is off by default because it streams a file of about 500 MB and adds two minutes to the
  build. The published results were measured without it.
- `build-osm --file city.osm.pbf` reads a raw OpenStreetMap file instead, for example
  from Geofabrik. **This is the better source for routing**: it keeps turn-restriction
  relations, building entrances and house numbers, which Overture drops or lacks here.
- Overture deletes a release after about two months. Keep the raw folder if you need to
  repeat a build later.

Each dataset has a `manifest.json` with sources, licences, versions, record counts and a
SHA-256 for every file. A changed file is refused.

## What it does

**Pins.** The check asks how likely this pin is if the customer meant this building, and
how likely if they meant somewhere else, given the stated GPS accuracy. It then lists what
it saw: inside another building, across a divided road, behind a wall, far from past
arrivals, or an address that names another place. The original pin is always returned
unchanged. Alternatives are offers to confirm, never a correction. Without an outline or
past arrivals it answers `insufficient_evidence`.

**Entrances.** Gates on the map are joined to the buildings behind them by following the
roads. Without gates, the sides of the building that face a street are offered as
unconfirmed. A gate is recommended only if this vehicle may legally reach it.

**Routes.** The graph has one edge per direction. It covers one-ways, private and
service roads, gates with hours and dated closures, lane width, bridges by level, turn
bans over one or several roads, and U-turns, which are allowed only at dead ends and
mapped openings. A* and a two-way search return the same distances as the existing
search, and are used only where that holds.

- A forbidden road is never used. A road with unknown access is used only when no
  confirmed route exists, and is then listed in `unconfirmed_edge_ids`.
- `permission_basis_m` says how many metres rest on a tag and how many only on the road
  class. Most Indian streets have no access tag.
- Turn bans are mostly unmapped, so every vehicle route on real data asks the rider to
  follow the signs (`check_turn_signs`).
- If the vehicle cannot reach the door, the route ends at a stopping point and continues
  on foot. `stop_concerns` flags fast roads, junctions, bridges and narrow lanes. It
  cannot say that stopping there is legal or safe.

**Addresses.** English, Hindi and Gujarati text is compared by sound, which joins
spellings such as `Manjalpur` and `Manjhalpur`. Twenty-three localities of Vadodara have
aliases. A tie or a weak match stays unresolved.

**Traces.** The smoother learns from the trace how far the stated accuracy can be
trusted, gives jumps little weight, and then uses the existing HMM matcher. Gaps are
reported and never filled. In `geojson`, each `smoothed_trace` line lists the `fixes` its
positions belong to and their `uncertainty_m`; `matched_point` features carry the same
`fix` number.

## Field trips are personal data

`TripStore` keeps consented trips in a folder outside every git repository, readable by
its owner only. Each trip states its purposes and a deletion date of at most a year. A trip
cannot be read for another purpose or after that date. `purge` removes expired trips and
`delete` removes a trip when a rider withdraws. Logs hold operation, dataset, status and
time, never positions, addresses or IDs.

## Limits

- Open maps of Indian cities are incomplete. In Vadodara the source has 3 turn bans, no
  address points and about 1,200 gates for 74,000 road segments.
- Divided roads are inferred from parallel one-way lines and can be wrong.
- The library cannot know unposted rules, guards, water-logging or a gate closed today
  unless someone reports it.
- Keep one process per few cities: two datasets stay in memory at a time.
- There is no Go version of the fieldkit. The [last-mile contract](LAST_MILE.md) that Go
  shares did not change.
