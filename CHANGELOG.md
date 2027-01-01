# Changelog

## Unreleased

Any country (see `docs/WORLDWIDE.md`):

- **Breaking for users of `main`; no release contained these names.** In `lastmile`,
  `fieldkit` and the Go package, `*_paise` is now `*_minor`, `paise_per_km` is
  `rate_minor` with a `distance_unit`, and `pin_code` is `postal_code`. `PayoutPolicy`
  needs a `currency` and a `timezone`, `WeeklySchedule` a `timezone`, and
  `approach_points` and `entrances_from_arrivals` need `drives_on_left`. Rate-card JSON
  with the old names is rejected.
- `opentrace_ml.world`: postal formats, currencies, time zones, driving side and road
  units for 247 countries and territories.
- `OpenTrace`: pin checks over installed maps, with coverage and limitations.
- Rate cards in any ISO 4217 currency, per kilometre or mile, in Python and Go.
- `parse_address(text, country=...)`; a country is never assumed.
- Datasets record their country and time zone. `prepare.py` takes any box, and 16 more
  city presets.
- Street addresses on which two or more business listings agree, and building names in
  English, local languages and short forms.
- `docs/MODEL_REVIEW.md`: five pretrained models and three datasets reviewed, none added.
- A distant pin is no longer called wrong when the place is known only from a listing, or
  when map sources disagree about it.
- Motorcycles on motorways and walking on cycle tracks are unknown outside India, not
  assumed. Fix divided roads that were missed away from the tropics.

Correctness fixes after PR #29:

- Reject unsupported privacy noise parameters before processing trips.
- Align conformal intervals with the fitted time grid and validate coverage.
- Resolve tied detection scores independently of ground truth and retain
  dataset-relative frame IDs across splits.
- Correct date-line centroids, road indexing and projection. Avoid quadratic
  list insertion during HMM smoothing.
- Preserve fitted ensemble weight order and normalize small positive losses
  without reciprocal overflow.
- Accept pandas holiday indexes and reject missing or numeric sensor times.
- Count holidays in the benchmark window and report interval metrics by lead.

Release hardening:

- Replace pandas `dayofweek` (deprecated in pandas 3) with `day_of_week`; tests
  now fail on any deprecation raised from OpenTrace code.
- Single version source (`opentrace_ml.__version__`) for packaging, CI, and the
  release workflow; CITATION.cff updated to 0.2.0a1.
- Bound major versions of numpy, pandas, and scikit-learn; add Python 3.13.
- Ship `py.typed`; type-check the package with mypy in CI.
- Parse GPX and Pascal VOC files with `defusedxml` (new dependency); entity
  expansion and DTD tricks now raise `ValueError`.
- Add SECURITY.md, CODE_OF_CONDUCT.md, a pull-request template, Dependabot, and
  an mkdocs API reference built strictly in CI.
- README no longer claims the Python alpha is on PyPI before it is published.

Machine learning:

- `ConformalTrafficForecaster`, `conformal_quantile`, and `interval_metrics`
  (coverage, width, Winkler score).
- `DirectTrafficForecaster`: direct multi-horizon forecasts with any
  scikit-learn regressor (gradient-boosted trees by default), holiday flags,
  and known-future covariates; `datasets.uci_covariates`.
- `NeuralTrafficForecaster(early_stopping=True)` with chronological validation
  and a `training_report` for every fit. Default L-BFGS results are unchanged.
- `HorizonEnsembleForecaster(combination="blend")` with inverse-MSE weights.
- `PageHinkleyDetector`; `OnlineTrafficForecaster` records prequential
  residuals and drift events.
- `evaluate_stations`, `datasets.select_regular_window`, and
  `datasets.wide_sensor_frames` for multi-station (e.g. METR-LA) evaluation.
- COCO-style `average_precision` and `precision_recall_curve`, verified against
  pycocotools.
- `cluster_detections`, `hazard_route_counts`, and `hazards_to_geojson`. A spatial
  grid keeps clustering near-linear along roads in any direction.
- `HMMMapMatcher`, `RoadNetwork`, and `RoadEdge` (Newson–Krumm HMM matching).
- `RouteScoreWeights`, `fit_route_weights`, and Go `ScoreRouteWithWeights`.
- `private_aggregate_unmatched_traces` and `dp_release_threshold`
  ((ε, δ)-differential privacy per trip pseudonym).
- `opentrace-ml` CLI: `rdd2022-split`, `predict-detections`, `evaluate-detections`.
  Predictions on images with no ground-truth boxes count as false positives.
- `vision.read_pascal_voc`, which also returns the image ID of annotations with no
  objects.

Last-mile delivery (experimental, tested on synthetic data only):

- New package `opentrace_ml.lastmile`: address and pin checks, pickup and gate choice,
  permitted routing with a walking leg, tracking through signal loss, distance audit
  and payout comparison. It works offline and gives reasons for each decision. See
  `docs/LAST_MILE.md`.
- `opentrace-ml lastmile-demo` and `examples/benchmark_last_mile.py`.
- Go: `ResolveAccess`, `MeasureObservedDistance`, `CalculatePayout`, `ReconcilePayout`,
  `DecodeLocationObservation` and `DecodePayoutPolicy`, checked against the same fixture
  as Python. JSON Schema in `spec/v1/lastmile.schema.json`.

Fieldkit (experimental; real maps, simulated deliveries):

- New package `opentrace_ml.fieldkit`: city datasets from Overture Maps, OpenStreetMap
  files and Google Open Buildings with manifests and checksums; pin checks against
  building outlines; faster permitted routing with walking legs and alternatives; trace
  smoothing; English, Hindi and Gujarati place names; a private store for consented field
  trips. See `docs/FIELDKIT.md`.
- `fieldkit.run_case`, a JSON entry point with six operations. Schemas and examples are in
  `spec/fieldkit/v1`.
- Reports in `benchmarks/fieldkit`, kept apart by kind of evidence. No field trips have
  been collected yet. See `docs/FIELD_EVALUATION.md`.
- A 345 KB extract of central Vadodara ships with the package under ODbL and CDLA terms,
  so the licence field of the distribution now names them. Code stays Apache-2.0.
- Fixed: `process_trace` dropped every road match after the first GPS gap. Its
  `smoothed_trace` lines now also list `fixes` and `uncertainty_m`.
- The dashboard in `apps/lastmile` can show the packaged map with `LASTMILE_BACKEND=fieldkit`.
- Optional extra `fieldkit` (pyarrow, osmium) for preparing map data only.

No exported model format changed. Direct models, blended ensembles, and
conformal intervals have no Go export yet.

## 0.2.0a1 — 2026-10-21

- Reject invalid route distances/IDs/counts, non-finite detection timestamps,
  invalid geographic positions, and unrepresentable evaluation results.
- Repair online learning with squared loss, normalized per-observation updates,
  and coefficient rebasing when the training-only feature scaler changes.
  Existing linear inference snapshots remain compatible; retraining produces
  intentionally different parameters. New `step_size` defaults to 0.2.
- Add DP horizon selection and parallel independent candidate calibration/refit.
- Add immutable data-only neural and built-in ensemble exports and native Go
  inference. v1 requires explicit fixed UTC offsets and integer-second cadence.
- Add opt-in gap segmentation (`TraceCleaningConfig.max_gap_seconds`). When
  configured, `prepare_trace` returns `PreparedTraceSegments`, not a flattened
  trace; iterate its segments. Default behavior remains unchanged.
- Add distinct-trip aggregation with minimum three contributors, quantized cells,
  and explicit human-review gating before export. This is not formal anonymity.
- Add optional MMDetection RTMDet integration and an original offline OSM fixture.
- Add multi-season aggregate evaluation reports, neural/process benchmarks,
  shared invalid-input/model fixtures, loader fuzzing, and package build checks.

Compatibility tightening: invalid inputs previously accepted now fail. GeoJSON
route helpers require at least two positions. Batch neural/ensemble models remain
experimental point forecasters; training warnings are reported, not suppressed.
No datasets, third-party weights, service deployment, or package-registry upload
is included in this release preparation.
