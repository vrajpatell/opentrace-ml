# Fieldkit evaluation and field trials

There are three kinds of evidence. They answer different questions, so they are reported
in separate files and never averaged.

| | Map | Deliveries | Status | Report in `benchmarks/fieldkit/` |
| --- | --- | --- | --- | --- |
| **A** | Invented | Simulated | Measured | `synthetic.json` |
| **B** | Real | Simulated | Measured | `vadodara_city.json`, `vadodara_demo.json`, `addresses.json` |
| **C** | Real | Real, consented, independently labelled | **None collected** | `field.json` says `unavailable` |

**No result here is field accuracy.** The simulated GPS errors, wrong pins, doors and
customer habits are assumptions. A and B show that the methods work as designed and how
they compare. Only C can show that they work for riders.

## Targets

Results are for all of Vadodara (evidence B) unless stated. Brackets hold 95 % intervals.

| Proposed target | Measured | Met in simulation? |
| --- | --- | --- |
| Entrance top-1 ≥ 95 % | 79.5 % [73–84]; 88.8 % [84–92] with past arrivals | **No** |
| Wrong pins 30–100 m: recall ≥ 85 % | 75.4 % [72–79] asked about, 63.6 % [60–67] firmly flagged | **No** |
| Wrong pins 100–300 m: recall ≥ 95 % | 98.8 % asked about, 98.1 % firmly flagged | Yes |
| No known prohibited routing violation | 0 in 380 trips with each search method | Yes, for rules that are mapped |
| Median position error ≤ 5 m | 3.8 m after smoothing and matching, for finished trips | Yes |
| Route P95 ≤ 200 ms | 119 ms up to 5 km; **514 ms** for 5–20 km | Only up to 5 km |

## Wrong pins

The existing check missed most pins that were 30–100 m off. Its own benchmark, with the
same generator and seed, before and after:

| Evidence A, 4,000 pins | Existing check | New, firm mismatch | New, customer is asked |
| --- | --- | --- | --- |
| Recall, 30–100 m | 11.7 % | 77.9 % | 88.1 % |
| Recall, 100–300 m | 89.3 % | 98.1 % | 99.8 % |
| Correct pins disturbed | – | 0.6 % | 2.5 % |

Real buildings are smaller and closer together than those squares, so evidence B is lower:

| Evidence B, 6,000 pins in Vadodara | Recall 30–100 m | Recall 100–300 m | Correct pins disturbed |
| --- | --- | --- | --- |
| Existing, firm mismatch | 11.3 % | 90.1 % | 0.5 % |
| New, firm mismatch | **63.6 %** | 98.1 % | 2.8 % |
| Existing, mismatch or undecided | 63.9 % | 97.8 % | 4.7 % |
| New, mismatch or ambiguous | **75.4 %** | 98.8 % | 5.7 % |
| Simple rule: more than 50 m away | 62.9 % | 99.8 % | 8.7 % |

- **Part of the gain is a different trade.** An app that already asked about every
  undecided pin would gain 11 points, not 52, for one more needless question per hundred
  correct pins.
- **GPS accuracy sets the ceiling.** For pins 30–100 m off, 99 % are asked about when the
  stated accuracy is 5–15 m, 88 % at 15–30 m, and 46 % at 30–80 m. A pin that is 40 m off
  with an accuracy of 60 m looks like a correct one. No model on the same inputs fixes
  this; asking for a better fix does.
- **Machine learning did not help.** On whole held-out 1 km blocks (2,346 test pins),
  each method was set to disturb at most 3 % of correct pins on separate blocks:

  | Method | Recall 30–100 m | Correct pins disturbed |
  | --- | --- | --- |
  | Likelihood model (used) | 67.0 % | 2.8 % |
  | Distance divided by accuracy | 67.0 % | 2.9 % |
  | XGBoost | 65.6 % | 2.4 % |
  | Logistic regression | 65.2 % | 2.6 % |
  | Histogram gradient boosting | 63.4 % | 2.9 % |
  | LightGBM | 62.1 % | 2.4 % |

  The differences are within the uncertainty. The likelihood model stays because its
  probabilities are calibrated (error 0.018) without training labels.
- **Past arrivals did not improve the decision** once a building outline exists. They are
  used for the explanation, for alternatives, and where no outline is mapped.
- The two limits were chosen on seed 99 and reported on seed 2026.

## Entrances

- **Real gates, simulated choices.** 205 deliveries to 121 compounds with several gates:
  nearest gate 66 %, existing baseline 80 %, with past arrivals 89 %. The past arrivals
  were simulated at the true gate, so that gain shows the mechanism, not its size.
- **Learned rankers, evidence A.** On 418 decisions at held-out sites and later dates, the
  existing linear ranker had 89.5 % top-1, XGBoost 88.0 %, histogram gradient boosting
  87.3 %, LightGBM 86.4 % and the transparent baseline 81.1 %. Two of the three boosted
  models were measurably worse than the linear one, so none was added.
- **Learning a door from arrivals.** Median error 3.5 m with DBSCAN, 3.6 m with the medoid
  method, 4.8 m with HDBSCAN and 6.7 m with a plain mean (95th percentile 41 m). The medoid
  method is the default: it is as good as DBSCAN and depends on fewer settings.

## Routes

Every search returned the same distance as plain Dijkstra on every trip, on the synthetic
graphs and on real maps, and no returned route broke a mapped rule.

| Vadodara, 178,674 directed edges | A* P50 / P95 | Two-way P50 / P95 | Dijkstra P50 / P95 |
| --- | --- | --- | --- |
| 0.3–3 km, 200 trips | 12 / 45 ms | 23 / 73 ms | 66 / 195 ms |
| 0.3–5 km, 120 trips | 37 / 119 ms | 54 / 164 ms | 195 / 465 ms |
| 5–20 km, 60 trips | 165 / 514 ms | 380 / 635 ms | 941 / 1,198 ms |

On the packaged demo area the existing router took 29 / 66 ms and A* 2 / 12 ms. P99 values
are in the reports. Times are for one thread of a shared 4-core machine and exclude the
first load of the city: about 20 s and 800 MB.

"No violation" covers mapped rules only. The city has 3 mapped turn bans, so an unmapped
one cannot be noticed.

## Traces, distance and payout

| 39 simulated rides on Vadodara streets | Median error | P95 |
| --- | --- | --- |
| Raw GPS | 7.7 m | 22.9 m |
| Kalman smoother | 7.5 m | 20.3 m |
| Smoother with learned noise and outlier handling | 6.7 m | 16.5 m |
| The same, then the existing HMM matcher | **3.8 m** | 13.2 m |

- 99.3 % of matched points were on a road the ride used.
- Adding up raw GPS overstates distance by a median of 38 %. The Kalman smoother is 3.3 %
  off, the existing audit 4.6 %, and its map-matched figure 5.4 %. Better positions did
  not give better distances, so the audit was left as it is.
- Payouts (evidence A, 400 invented trips): all trips paid 20 % too little were reported as
  different, and no correct payout was. Only 21 of 202 correct ones came out as an exact
  match; the other 181 were `within_uncertainty`, which is the honest answer for GPS.

## Addresses

500 real public listings were located from their text alone, using 12,066 others. Listings
within about 30 m were kept on the same side of the split.

| Method | Median error | Within 300 m | Within 1 km |
| --- | --- | --- | --- |
| City centre | 3.6 km | 3 % | 7 % |
| Postcode centre | 1.1 km | 9 % | 46 % |
| Shared words | 1.9 km | 23 % | 39 % |
| Sound-based index | **1.0 km** | **31 %** | **51 %** |

This is too weak to place a delivery. `run_case` therefore uses an address only to find a
*named* society, area or place, and to notice contradictions. Nearly all the listings are
in English; Hindi and Gujarati were checked with written examples only. The reference is
the published position of the listing, which nobody verified.

## Where it fails

- Pins with poor stated accuracy, as above.
- Pins for a neighbouring tower of the same society, a few metres away.
- 724 of the 898 compounds found have only one mapped gate, so nothing there tests the
  ranking. If another gate exists but is not mapped, it cannot be offered.
- Roads whose tags are wrong or old. On 40 random trips, 99 % of the
  distance rested on the road class and 1 % on an access tag.
- Every accuracy model here assumes that phones state their accuracy honestly.

## Reproduce it

```bash
pip install -e '.[dev,fieldkit]' xgboost lightgbm
```

```bash
python scripts/fieldkit/benchmark.py synthetic --out synthetic.json
```

```bash
python scripts/fieldkit/benchmark.py demo --out vadodara_demo.json
```

`city` and `addresses` need the data from [Prepare a city](FIELDKIT.md#prepare-a-city). For
the exact numbers above, use Overture release 2026-12-16.0 without `--google`. Each report
records the seed, library versions, dataset version and file checksums.

## Datasets considered

Terms were read at the source in December 2026. They can change; this is not legal advice.

| Dataset | Licence | Commercial use | Holds | Does not hold | Used |
| --- | --- | --- | --- | --- | --- |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL 1.0 | Yes, share-alike | Roads, turn bans, gates, some entrances | Any promise of completeness | Reader ready |
| [Overture Maps](https://docs.overturemaps.org/attribution/) | ODbL 1.0; places CDLA 2.0, Apache 2.0, CC0 | Yes | Roads, buildings, places, gates | Vadodara addresses; most turn bans | **Yes** |
| [Google Open Buildings](https://sites.research.google/gr/open-buildings/) | CC BY 4.0 or ODbL | Yes | Outlines with confidence | Names, use, doors | Optional |
| [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) | **Conflicting**: Apache 2.0 on the card, CC BY-NC 4.0 in the [paper](https://arxiv.org/pdf/2306.10675) | Unclear | Deliveries in five Chinese cities | Anything Indian; verified entrances | No |
| [RTK-GPS, IIT Jodhpur](https://ieee-dataport.org/documents/rtk-gps-dataset) | CC BY 4.0 | Yes | 33 Indian tracks with survey-grade truth | Deliveries, Vadodara | Not yet; best next step |
| [IndiGo, Bhubaneswar](https://link.springer.com/article/10.1007/s44430-025-00013-1) | Not confirmed | Unclear | E-scooter tracks | Surveyed truth | No |
| [MOTOR, IIIT Hyderabad](https://voxel51.com/blog/motor-two-wheeler-rider-dataset-fiftyone) | Not confirmed | Unclear | Rider video and sensors | Deliveries | No |
| [Kubička et al.](https://zenodo.org/records/57731) | CC BY-SA 4.0 | Yes, share-alike | 100 matched tracks | Independent positions | Not yet |
| [Newson–Krumm](https://www.microsoft.com/en-us/research/publication/hidden-markov-map-matching-noise-sparseness/) | None stated | No permission given | One Seattle drive | India, two-wheelers | No |

**No public dataset was found with Indian deliveries and verified entrances.** That is why
evidence C has to be collected.

Graph neural networks, geospatial embeddings, pretrained models and satellite
segmentation were not built. There are no labels to test them on, and simple methods
already match the boosted ones on what can be tested.

## Field trial protocol

The aim is a small, honest test of pins, entrances, distance and GPS error in Vadodara.
Nobody should be recruited before the maintainer has settled who is responsible for the
data and how consent is recorded.

**People and consent**

1. Take part voluntarily and paid for the time, whatever the results. A rider can stop at
   any point.
2. Explain in the rider's own language what is recorded, why, who sees it and when it is
   deleted. Record consent separately for each purpose: `trace_processing`,
   `distance_audit`, `entrance_inference`, `field_evaluation`.
3. Use volunteers or test orders as customers. Never record a real customer's name, phone,
   flat number or order.
4. Do not use data, screens or rates of a delivery company without its written agreement.
5. Never ask anyone to break a rule, enter without permission, hurry, or use a phone while
   riding.

**What to record**

| Record | How | Label source |
| --- | --- | --- |
| Pin and stated accuracy | Phone, as the volunteer places it | – |
| True building and entrance used | A second person standing there writes it down | `independent_observer` |
| Intentional wrong pins | Placed 30–300 m away by a written random plan | The plan |
| GPS fixes | Phone, every 1–5 s | – |
| True position | RTK receiver, or surveyed points, for a part of the trips | `independent_observer` |
| True distance | Calibrated wheel sensor or measured course | `independent_observer` |
| Gate state and signs met | Observer, with the time | `independent_observer` |

A label suggested by the model, or by the rider after seeing its answer, never counts.
`FieldTrip` stores the source and evaluation uses only `independent_observer`.

**Sample**

- At least 400 deliveries to 100 or more different destinations, by 10 or more riders, in
  at least 6 areas: old city, new societies, commercial streets, narrow lanes, campuses and
  the edge of the city. With 400, a rate near 85 % is known to about ±4 points if every
  destination differs, and less precisely with repeats.
- At least 150 wrong pins at 30–100 m, as that is the weak spot.
- Mix phones, day and night, dry and rainy days.

**Splits and analysis**

1. Before looking at results, fix the model version, limits, exclusions and the metrics in
   writing.
2. Keep a whole building, with all its gates and repeat deliveries, on one side of a split.
   Hold out whole areas and the last weeks as well.
3. Report every metric with its count and an interval that resamples destinations and
   riders, not deliveries. Report by area, accuracy band and phone.
4. Report refusals, missing labels and failures. Do not pool with evidence A or B.

**Care of the data**

- Keep trips in a `TripStore` on an encrypted disk, outside the repository. Cut the start
  and end of each ride near a rider's home.
- Delete by the promised date with `purge`, and at once with `delete` on request.
- Publish only totals. Do not publish traces, private entrances or small groups. The
  fieldkit has no validated privacy mechanism for publishing them.

```python
from pathlib import Path
from datetime import datetime, timezone

from opentrace_ml.fieldkit import TripStore
from opentrace_ml.fieldkit.evaluation import field_report

store = TripStore(Path.home() / "field-trips")
print(field_report(store, datetime.now(timezone.utc)))
```
