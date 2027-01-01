# OpenTrace ML roadmap

## Neural traffic baselines — next Python phase

- [x] Add a CPU multilayer perceptron with lag/calendar inputs and training-only scaling.
- [x] Add persistence and seasonal-naive comparators behind a shared forecast protocol.
- [x] Reject temporal leakage from duplicate timestamps and misaligned test predictions.
- [x] Provide synthetic, public UCI, and local CSV benchmark entry points.
- [x] Report errors by forecast lead and record training convergence warnings.
- [x] Validate across predeclared public-data seasons and independently held-out windows.
- [x] Add calibrated forecast intervals evaluated by lead time (`ConformalTrafficForecaster`).
- [x] Add direct multi-horizon forecasts, holidays/covariates, and gradient-boosted trees.
- [x] Add chronological early stopping and convergence reports for the MLP.
- [x] Add inverse-MSE ensemble blending and Page–Hinkley drift detection.
- [x] Add multi-station evaluation tooling.
- [ ] Evaluate the new models on UCI and multi-station public data.
- [ ] Export direct models, blends, and interval radii to Go.
- [x] Ship versioned neural and ensemble inference formats with Python/Go conformance fixtures.

See [Neural forecasting](NEURAL_FORECASTING.md). This is an experimental Python
baseline; fixed-offset neural inference is available in Go. No pretrained weights are released.

## Any country — experimental

- [x] Remove country-specific assumptions from the core; see [Any place](WORLDWIDE.md).
- [ ] Ready-made regional datasets to download, with versions and coverage.
- [ ] Optional adapters for pretrained models, each after a review of its licence, size
      and measured benefit. None joins the core install.
- [ ] Multilingual address reading, tested on addresses it has not seen.
- [ ] A benchmark that holds out whole cities and countries.
- [ ] Train models, once enough consented and labelled deliveries exist.
- [ ] A dashboard for any place.
- [ ] The same datasets and answers in Go.
- [ ] A stable release.

## Last-mile delivery — experimental

- [x] Check pins against addresses in English, Hindi, Gujarati and mixed text, offline.
- [x] Choose reachable pickup counters and gates, with reasons and a confidence rule.
- [x] Route with multi-road turn bans, gate times, vehicle limits and road levels.
- [x] Track through GPS and network gaps without presenting guesses as observations.
- [x] Audit distance and compare payouts with a caller-supplied rate card.
- [x] Share access, observed-distance and payout rules with Go through fixtures.
- [ ] Measure accuracy with consented, labelled field trials. Results so far are synthetic.
- [ ] Read turn restrictions from OpenStreetMap relations in `from_osmnx`.
- [ ] Let the router wait for a gate to open.
- [ ] Parse addresses in more Indian scripts.
- [ ] Measure tracking on phones with background limits.

See [Last-mile delivery](LAST_MILE.md).

## 0.2.3 — Portable traffic inference

- [x] Define a versioned JSON snapshot for trained scaler and linear model state.
- [x] Export fitted Python traffic models without executable serialization.
- [x] Add immutable native Go prediction and recursive forecasting.
- [x] Validate Python-trained exports in a real Go process in CI.
- [x] Add model-loader fuzzing, benchmarks and offline examples.
- [ ] Add explicit training-location and cadence metadata.
- [ ] Connect validated traffic predictions to road-network edges.

## 0.2.2 — Native Go execution core

- [x] Add shared versioned JSON contracts and cross-language fixtures.
- [x] Add native trace, GPS, GPX, GeoJSON, route, map-match, and metric APIs.
- [x] Guarantee linear ordered-batch geolocation and logarithmic indexed lookup.
- [x] Add race, fuzz-seed, conformance, and allocation benchmarks to CI.
- [x] Publish the Go module after API review and a tagged pre-release (`go/v0.2.0-alpha.1`).
- [ ] Add benchmark regression reporting with `benchstat`.
- [x] Define an open serialized format for Go traffic-forecast inference.

## 0.1 — Common contracts and public-data adapters

- Parse RDD2022 Pascal VOC road-damage annotations.
- Geolocate timestamped detections on GPS traces.
- Incrementally forecast traffic volume.
- Convert routes and detections to GeoJSON.
- Score routes from damage, traffic, map confidence, and distance signals.

## 0.2 — Reproducible baselines

- [x] Add a detector adapter protocol and callable reference adapter.
- [x] Add detection metrics and rolling traffic backtesting.
- [x] Add per-class detection metrics at a configurable IoU threshold.
- [x] Add runnable current-stage mini-projects.
- [x] Add an optional RTMDet adapter and framework-free CPU smoke test (no weights bundled).
- [x] Add split/predict/evaluate commands for RDD2022 with COCO-style AP.
- [x] Merge repeated detections into one hazard per defect.
- [ ] Publish a reference fine-tuned checkpoint with a model card.
- [x] Add an original synthetic OSM-format fixture for offline graph integration tests.
- [x] Add GPX parsing and timestamp normalization.

## 0.2.1 — Privacy-safe trace preparation

- [x] Require explicit consent at the downstream trace-preparation boundary.
- [x] Replace raw trip identifiers with secret-keyed HMAC pseudonyms.
- [x] Remove duplicate samples and implausible speed jumps deterministically.
- [x] Emit aggregate cleaning counts without logging coordinates.
- [x] Segment Python traces around long recording gaps.
- [x] Define key-rotation and retention guidance for deployments.

## 0.3 — Route intelligence

- [x] Define a model-independent map-matcher protocol and offline callable adapter.
- Connect forecasts to road-network edges.
- [x] Add a built-in HMM map matcher for custom and OSMnx networks.
- Map-match GPS traces with Valhalla.
- [x] Make route-score weights configurable and fittable (Python and Go).
- [x] Add an (ε, δ)-differentially private aggregate release.
- Cluster repeated unmatched traces as candidate missing roads.
- [x] Require distinct consenting-trip thresholds and explicit human review before exporting aggregate candidate cells.

## 0.4 — Streaming and web integration

- [x] Publish detection, GPS, and route-signal contracts through a stable JSON schema.
- Publish forecast and route-event contracts through the shared schema.
- Add a FastAPI reference service.
- Add a MapLibre example application.
- Measure end-to-end latency and synchronization error.
