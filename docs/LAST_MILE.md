# Last-mile delivery

`opentrace_ml.lastmile` helps a delivery app in India answer three rider questions,
offline and with reasons:

1. Which counter or gate can I reach, and how sure is that?
2. Which permitted route gets me there, including the walk, and what is still known
   when GPS drops out?
3. How much of my distance was observed, and does the payout match the rate card I
   supplied?

It is a library, not an app. It has been tested on **synthetic data only**. Nobody has
measured how accurate it is on real streets, addresses or trips.

## Try it

From a source checkout, with no account, key or map download:

```bash
pip install -e . && opentrace-ml lastmile-demo
```

The neighbourhood, restaurant and rate card are fictional. The plan starts like this:

```text
Plan: confirmed
  Pickup: tawa-service-door (only_reachable_entrance)
    ruled out tawa-dining-door: purpose_mismatch
    ruled out tawa-old-kitchen: superseded_site
  Drop-off: east-gate (only_reachable_entrance, nearest_entrance_blocked)
    ruled out west-gate: reported_closed
  Ride to pickup: 140 m
  Ride to gate: 686 m
  Walk: 129 m
```

The rest shows a trip that loses GPS and then the network, and audits it. With complete
GPS the fictional payout matches. With a gap, 91 % of the trip is observed and the
payout is `indeterminate`; the missing part is not estimated.

`--scenario` runs a case where the library should stop or ask:

| Scenario | Result |
|---|---|
| `u_turn_blocked` | No permitted ride to the gate. The reason is returned, not a shortcut. |
| `conflicting_address` | Two societies fit the address, so it asks for confirmation. |
| `expired_gate_report` | The closure report ran out. That is not proof the gate is open, so the plan still uses the other gate. |
| `u_turn_blocked_expired_report` | The only gate left has unknown access, so it asks. |
| `lift_outage` | The walk uses the stairs. |
| `tower_c` | There are no indoor directions, so the plan ends at the gate and says so. |

`--json` prints the full result. `python examples/last_mile_delivery.py` does the same.

## What it does

"Reused" names parts of OpenTrace that existed before; "Added" is new.

| Need | Reused | Added | Files | Tests |
|---|---|---|---|---|
| Address and pin check | – | Addresses by country, with detailed rules for India in English, Hindi and Gujarati; offline gazetteer; pin mismatch | `address.py`, `geocoding.py`, `pins.py` | `test_lastmile_places.py` |
| Pickup and gate choice | Hazard clustering, for past arrivals | Purpose, moved outlets, opening hours, dated closures, confidence rules | `access.py`, `entrances.py` | `test_lastmile_places.py`, `test_lastmile_ranking.py` |
| Permitted route | `RoadEdge`, `RoadNetwork`, `score_route` | One-ways, turn bans over several roads, U-turns, gates at arrival time, vehicle limits, levels | `network.py`, `router.py`, `planner.py` | `test_lastmile_routing.py`, `test_lastmile_scenarios.py` |
| Walk to the door | – | Indoor paths from authorized building data only | `buildings.py` | `test_lastmile_places.py`, `test_lastmile_scenarios.py` |
| Tracking and lost signal | – | Kalman filter, labelled projection that expires, stop detection, offline queue | `tracking.py`, `events.py` | `test_lastmile_tracking.py` |
| Distance audit | `prepare_trace`, `HMMMapMatcher` | Planned, raw, cleaned, matched and missing kept apart, by trip leg | `distance.py` | `test_lastmile_audit.py` |
| Payout check | – | Versioned rate cards in any currency, exact to the minor unit, per km or mile | `payout.py` | `test_lastmile_audit.py`, `test_lastmile_conformance.py` |
| Learned gate ranking | – | Optional linear ranker, held-out evaluation | `ranker.py`, `evaluation.py` | `test_lastmile_ranking.py` |

## Use it

A road, a lane one way out of it, and a shop with one door:

```python
from datetime import datetime, timedelta, timezone

from opentrace_ml import RoadEdge
from opentrace_ml.lastmile import (
    Access, EdgeRules, Entrance, EntranceSource, LastMileRouter, LocationObservation,
    ObservationSource, Purpose, RestrictedNetwork, SCOOTER, VehicleClass, approach_points,
    attach_origin, rank_entrances,
)

now = datetime(2026, 3, 2, 13, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
road = RoadEdge("road", "a", "b", ((22.3000, 73.2000), (22.3000, 73.2020)))
lane = RoadEdge("lane", "b", "c", ((22.3000, 73.2020), (22.3010, 73.2020)))
allowed = {VehicleClass.MOTORCYCLE: Access.ALLOWED}
network = RestrictedNetwork(
    [road, lane],
    [EdgeRules("road", access=allowed), EdgeRules("lane", access=allowed)],
    graph_version="my-map-1", provenance="my own survey", turn_data_complete=True,
)
rider = LocationObservation(22.3000, 73.2004, 6.0, now, ObservationSource.DEVICE_GPS, heading_deg=90)
door = Entrance(
    "side-door", "shop", 22.3006, 73.2020, frozenset({Purpose.PICKUP}),
    approach_points(network, 22.3006, 73.2020, SCOOTER, drives_on_left=True),
    EntranceSource.MERCHANT_CONFIRMED, observed_at=now - timedelta(days=3),
    stopping=Access.ALLOWED,
)
decision = rank_entrances(
    LastMileRouter(network, now=now), [door],
    destination_id="shop", purpose=Purpose.PICKUP,
    origins=attach_origin(network, rider, SCOOTER).origins, depart_at=now,
)
print(decision.status, decision.selected.entrance_id, [str(r) for r in decision.reasons])
# confirmed side-door ['only_reachable_entrance']
```

`plan_last_mile` joins these steps for a whole delivery, and `run_demo` in
`opentrace_ml/lastmile/demo.py` shows a complete call. The status is one of:

- `confirmed`: every road ridden and walked is permitted by the evidence supplied. If the
  plan stops at the gate, `questions` still says to ask for directions inside.
- `needs_confirmation`: a person has to settle one of the listed `questions`.
- `no_permitted_option`: everything known is ruled out, with a reason for each.
- `insufficient_evidence`: too little is known to decide.

### Rules that do not bend

- **Unknown is not allowed.** Unmapped access never produces a confirmed route. The
  router uses unknown roads only when asked to, and then lists them.
- **A lone rider report does not close a gate**, it only makes it doubtful. Two different
  pseudonyms can. Riders cannot open a gate that is scheduled or verified shut.
- **An expired closure is not an opening.**
- **Learned scores only reorder** gates that rules already allow.
- **Evidence is for one arrival time.** A detour around potholes is taken only if the gate,
  opening hours and walk still hold when the longer road arrives.
- **Missing GPS stays missing.** Projected positions are labelled and stop after 15 s.
- **Off the map is unknown, not zero.** Distance matched to roads covers `matched_s`
  seconds. If that is less than the rate card's minimum coverage, the payout is
  `indeterminate`.
- **A payout is compared, never judged.** The library has no company's rates, and a
  difference is not evidence of wrongdoing.

## What your app must supply

| Input | Note |
|---|---|
| Road network with access and turn rules | `RestrictedNetwork.from_dict`, or `from_osmnx`. OSMnx drops turn restrictions, so those plans stay unconfirmed until you add them and set `turn_data_complete`. |
| Entrances and opening hours | From merchants, societies or your own survey |
| Closure reports | With an expiry, source and pseudonym |
| Places for address lookup | `LocalGazetteer`, or your own `Geocoder` |
| Building interiors | Only with the building's approval |
| GPS fixes, trip legs and waiting time | The library does not guess which part of a trip was a detour |
| Rate card | A `PayoutPolicy`. Without one the result is `policy_missing`. |
| Durable queue storage | `QueueStorage`. The default keeps events in memory only. |

An outside geocoder goes through `GuardedGeocoder`. It is off unless you set
`enabled=True`, limits request rate and time, and does not cache unless you say the
provider allows it. It sends no unit number and no original address text.

Out of the library's hands: background location limits, battery savers, permission
prompts, killed apps and lost connectivity on the phone. Test those on real devices.

## Privacy

- Logs, errors and `repr` leave out addresses, coordinates and unit numbers.
  `LastMilePlan.as_dict()` does too. `plan.geometry`, `to_dict()` documents, event
  payloads and past arrivals **are private**: encrypt them and limit access.
- Auditing trips and learning entrances from past arrivals each need a
  `ProcessingConsent` for that purpose.
- Pseudonyms can still be linked to a person. They do not prove that two reports came
  from two people.
- To forget a trip, call `LiveTracker.clear()`, `IdempotentReceiver.forget(stream)` and
  `OfflineEventQueue.withdraw_consent()`. The queue also drops events after
  `retention_s` (one day by default) when you call `purge_expired`. Your storage and
  backups are yours to delete.
- Entrances learned from riders can reveal where people live. Do not publish them. No
  output here is differentially private.

## Measured results

`python examples/benchmark_last_mile.py --output report.json` takes about a minute. The
stored run is [`benchmarks/last_mile_synthetic.json`](https://github.com/vrajpatell/opentrace-ml/blob/main/benchmarks/last_mile_synthetic.json).
All data is simulated, for scooters and walking only, so these numbers show whether the
code works, **not** how it performs outdoors.

**Choosing the right gate.** 554 deliveries to 118 places unseen in training, all later
than the training data. Brackets are 95 % intervals over places.

| Method | Right gate first |
|---|---|
| Nearest gate to the pin, ignoring access | 66.1 % (4.7 % sent to a gate that cannot be reached) |
| Nearest reachable gate | 68.6 % [64.5, 72.7] |
| Shortest trip | 66.6 % [59.7, 72.8] |
| Built-in rules (default) | 81.2 % [77.3, 85.0] |
| Learned linear ranker (optional) | 88.3 % [85.5, 91.2] |
| Gradient-boosted trees | 86.3 % [83.2, 89.3] |

The linear ranker gains 7.0 points over the rules [3.9, 10.5]. The trees did no better,
so they are not in the package. The simulator decides which clues matter, so expect
different gains on real data. No trained model is shipped, and rules are the default.

When it chooses without asking, the calibrated ranker was wrong 5.6 % of the time and
decided 83.8 % of cases. The rules were wrong 14.3 % and decided 89.9 %. **Without a
ranker trained on your data, expect more wrong automatic choices.**

**Spotting a wrong pin** (4,000 cases). No false alarms, but it finds only what is far
off: 12 % of pins 30–100 m away, 89 % at 100–300 m, all beyond 300 m.

**Routing.** 400 random street grids: no prohibited move. 90 routes were longer because of
the rules.

**Tracking** (60 trips per noise level). Average error fell from 3.9 to 3.0 m, 7.6 to
5.3 m and 15.1 to 9.3 m. During a gap the "68 %" radius held the true position 80–87 % of
the time, so it is cautious.

**Distance** on a 686 m ride, average error over 60 trips:

| GPS noise, interval | Raw GPS | Cleaned | Matched to roads |
|---|---|---|---|
| 3 m, 2 s | +59 m | −12 m | −2 m |
| 3 m, 5 s | −5 m | −24 m | −2 m |
| 6 m, 2 s | +274 m | −21 m | +2 m |
| 6 m, 5 s | +32 m | −47 m | −1 m |

Cleaning cuts corners when fixes are sparse, and so **undercounts, which costs the
rider**. Prefer road matching for payouts. A ten-minute stop added 641–3,173 m of false
raw distance, and 4–16 m after cleaning.

**Speed** on one cloud CPU: a plan on the small demo map takes 3 ms, a route across 6,240
road segments 83 ms (95th percentile 152 ms), a tracker update 0.3 ms. No phone was
measured.

## Known limits

- The router does not wait for a gate to open, and gives no arrival times. It assumes
  5 m/s for a scooter only to check gates at about the right moment.
- Similar names can still be confused. Position words (east, old, rear) and numbers must
  match exactly.
- Address parsing knows English, Hindi, Gujarati and Latin-script mixes of them. Other
  Indian scripts are kept but not understood.
- Repeated identical fixes cannot be told apart from a frozen GPS without a motion or
  speed reading, and are reported as ambiguous.
- When a trip leg starts or ends between two GPS fixes, the distance between them is shared
  by the interpolated position, and both legs carry a wider uncertainty.
- Hazards have no height, so one on a flyover may be counted for the road below.
- Conditional access and vehicle-size tags from OpenStreetMap are not interpreted; they
  make the road unknown.
- Rate cards cover base fee, distance slabs, waiting, fixed incentives and caps, in INR.
- Routing is pure Python and meant for a neighbourhood. Use a routing engine for a city.

## Go

Go implements the shared decisions that need no model or map:

| Go | Python |
|---|---|
| `DecodeLocationObservation` | `LocationObservation.from_dict` |
| `ResolveAccess`, `WeeklySchedule.IsOpen` | `resolve_access` (default policy), `WeeklySchedule` |
| `MeasureObservedDistance` | `measure_observed_distance` |
| `DecodePayoutPolicy`, `CalculatePayout` | `PayoutPolicy.from_dict`, `calculate_payout` |
| `ReconcilePayout` | `reconcile_payout` with an agreed distance |

Both run `go/testdata/conformance/v1/lastmile.json`. **Everything else is Python only**:
addresses, pins, entrance ranking, routing, tracking, the queue, cleaning, map matching
and reconciling from an audited trip. JSON formats are in
[`spec/v1/lastmile.schema.json`](https://github.com/vrajpatell/opentrace-ml/blob/main/spec/v1/lastmile.schema.json).
The schema cannot check slab or date order; the code does. Go needs the time-zone
database on the host, or `import _ "time/tzdata"`.

## Map data and licences

All maps, names and trips in the tests are original and fictional. If you use
OpenStreetMap, show "© OpenStreetMap contributors" and follow the ODbL; see
[DATA_LICENSES.md](https://github.com/vrajpatell/opentrace-ml/blob/main/DATA_LICENSES.md).
The library never edits a map. This project has no integration with, data from, or
connection to any delivery company.

## Help wanted

- Consented, labelled field trials: pin versus true gate, and trips with a wheel-measured
  distance. This is what stands between synthetic results and real ones.
- Turn restrictions from OpenStreetMap relations in `from_osmnx`. The
  [fieldkit](FIELDKIT.md) already reads them from raw OSM files.
- Address examples and spelling variants from more cities and scripts.
- Waiting for a gate to open, as an option in the router.
- Tests of tracking on real phones with background limits.
