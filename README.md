# OpenTrace ML

[![CI](https://github.com/vrajpatell/opentrace-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/vrajpatell/opentrace-ml/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Go](https://img.shields.io/badge/go-1.26%2B-00ADD8.svg)](go/go.mod)
[![GitHub Discussions](https://img.shields.io/badge/discussions-join-8250df)](https://github.com/vrajpatell/opentrace-ml/discussions)

OpenTrace ML is an alpha Python and Go library for geospatial intelligence anywhere
in the world: free, offline and CPU-first. It builds road-intelligence applications from computer-vision detections, incremental traffic forecasts, and
privacy-aware map signals.

The project provides small, model-independent building blocks rather than a
hosted routing service. Applications can adopt one component without coupling
their detector, forecasting model, map matcher, or routing engine to the rest of
the stack.

## What works today

| Area | Available capability |
|---|---|
| Computer vision | Parse RDD2022-style Pascal VOC annotations; callable and optional RTMDet adapters; merge repeated sightings into one hazard |
| Evaluation | Per-class detection metrics, COCO-style AP/mAP and PR curves, rolling and multi-station forecast backtests, interval coverage |
| Forecasting | Incremental linear learning with drift detection, a CPU neural network with chronological early stopping, direct 24-hour models (gradient-boosted trees by default) with holidays and covariates, persistence and seasonal baselines; export linear, neural, and built-in ensemble models for native Go inference |
| Uncertainty | Conformal prediction intervals per forecast lead around any forecaster |
| Forecast ensembles | Dynamic-programming model selection or inverse-MSE blending by forecast lead, with parallel CPU calibration and refitting |
| Geospatial | Interpolate detections onto GPS traces and export GeoJSON |
| Private traces | Enforce consent, pseudonymize trip IDs, clean GPX samples, and release aggregates with optional differential privacy |
| Map matching | Engine-independent contract plus a built-in HMM (Newson–Krumm) matcher for custom or OSMnx road networks |
| Routing | Score route reliability from damage, congestion, map uncertainty, and distance with configurable or fitted weights |
| Last-mile delivery (experimental) | Choose a reachable pickup counter and gate, route only where riding is permitted, track through signal loss, and compare payouts with a rate card you supply. Offline; tested on synthetic data only. [Guide](docs/LAST_MILE.md) |
| Real maps for last-mile delivery (experimental) | Prepare a city from open map data, check customer pins against buildings, route on real streets, and call it all through one JSON function. Maps are real; deliveries in the tests are simulated. [Guide](docs/FIELDKIT.md) |
| Any country (experimental) | `OpenTrace().validate_pin(...)` checks a pin against its address wherever you have prepared an open map. Postal codes, currencies, driving side and time zones follow the country, and every answer lists what the map lacks. Tried on maps of New York, London, Tokyo, Dubai, Nairobi, São Paulo and Sydney; accuracy in the field is unmeasured. [Guide](docs/WORLDWIDE.md) |
| Command line | `opentrace-ml` tools to split RDD2022, run RTMDet checkpoints, score detections, and run the last-mile demo |
| Go execution core | Run trace, geospatial, routing, map-matching, GPX, GeoJSON, and metric operations without Python or CGo |

OpenTrace ML does **not** yet ship a trained detector, live API, routing service,
web application, third-party dataset, or Valhalla integration. See the
[ML capabilities guide](docs/ML_CAPABILITIES.md) for what each new tool
guarantees and what has not yet been evaluated on public data.
These are staged in the [roadmap](docs/ROADMAP.md).


## Release 0.2.0a1

This alpha includes stricter input validation, repaired online updates,
trace gap segmentation, reviewed aggregate export gates, and data-only neural
and ensemble inference in Python and Go. See [release readiness](docs/RELEASE_READINESS.md),
[portable model contracts](docs/PORTABLE_NEURAL.md), and [the changelog](CHANGELOG.md).
The release includes predeclared multi-season UCI evaluation results and measured
parallel execution costs; model accuracy remains workload-dependent.

## Architecture

```mermaid
flowchart TD
    V["Vision detections"] --> E["Shared road events"]
    T["Traffic observations"] --> F["Incremental forecasts"]
    G["Consented GPS"] --> P["Private trace preparation"]
    P --> M["Map-matcher contract"]
    E --> R["GeoJSON and route scores"]
    F --> R
    M --> R
```

Raw coordinates remain inside the private trace-processing boundary. Public
outputs should be thresholded aggregates that have passed documented human
review; OpenTrace never treats one unmatched trace as a missing road.

## Install

OpenTrace ML supports Python 3.10 through 3.13.

The Python alpha is not on PyPI yet. Until the `v0.2.0a1` GitHub prerelease
triggers the [publishing workflow](docs/RELEASING.md), install from a source
checkout (below) or directly from GitHub:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'opentrace-ml @ git+https://github.com/vrajpatell/opentrace-ml.git'
```

After publication, select the prerelease explicitly with
`python -m pip install 'opentrace-ml==0.2.0a1'`.

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.
For development and the repository examples, use a source checkout:

```bash
git clone https://github.com/vrajpatell/opentrace-ml.git
cd opentrace-ml
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Install optional public-data and OpenStreetMap integrations only when needed:

```bash
pip install -e '.[data,geo]'
```

The native Go module supports Go 1.26 and 1.27:

```bash
go get github.com/vrajpatell/opentrace-ml/go@v0.2.0-alpha.1
```

The tagged Go alpha predates configurable route weights. To try
`ScoreRouteWithWeights` before the next tag, use
`go get github.com/vrajpatell/opentrace-ml/go@main`.

See the [Go quick start](go/README.md) and
[performance contracts](docs/GO_PERFORMANCE.md). Python remains the training and
data-science surface; Go is the dependency-light execution surface.

**Alpha limitations:** evaluation covers one traffic station; the standalone
neural fits reached their iteration cap, and the ensemble had higher MAE than
the standalone neural model in all four final seasonal windows. APIs may change.
See the [measured results and limitations](docs/RELEASE_READINESS.md) before
using forecasts in an application. [Release instructions](docs/RELEASING.md)
describe how the Python and Go distributions are built and verified.

## Five-minute offline demo

The repository fixtures are original, tiny, and require no dataset download or
network service.

```bash
# Plan, track and audit a delivery in a fictional neighbourhood.
opentrace-ml lastmile-demo

# Convert a sample road-damage annotation into a GeoJSON survey layer.
python examples/road_damage_route_demo.py tests/fixtures/rdd_sample.xml

# Exercise the map-matcher contract with a synthetic GPX fixture.
OPENTRACE_PSEUDONYM_KEY='replace-with-a-secret' \
  python examples/map_match_fixture.py

# Compare four traffic models on original synthetic data, entirely offline.
python examples/benchmark_traffic_models.py --synthetic-demo

# Run the complete test suite.
python -m pytest -q

# Run the native Go core, race tests, and example.
(cd go && go test -race ./... && go run ./examples/basic)
```

## Per-class detection reports

Evaluate each road-damage label separately while preserving frame and IoU matching:

```python
from opentrace_ml import per_class_detection_metrics

report = per_class_detection_metrics(ground_truth, predictions, iou_threshold=0.5)
pothole_f1 = report["pothole"].f1
json_ready = report.as_dict()
```

Labels that appear only in predictions or only in ground truth are included in the
report, making false positives and missed damage classes visible.

## Neural traffic forecasting

Train a small multilayer perceptron on your own regular traffic series:

```python
import pandas as pd
from opentrace_ml import NeuralTrafficForecaster
from opentrace_ml.datasets import select_hourly_traffic_window

frame = select_hourly_traffic_window(pd.read_csv("traffic.csv"), samples=720)
model = NeuralTrafficForecaster(lags=24, random_state=42).fit_frame(frame)
forecast = model.forecast(
    frame["date_time"].iloc[-1] + pd.Timedelta(hours=1), periods=24
)
```

The network uses past traffic and calendar features, with input and target
scaling learned only from training examples. It runs on CPU using the existing
scikit-learn dependency. Fit it again to learn new observations; use
`OnlineTrafficForecaster` when incremental updates are needed.

Compare it with persistence, a daily seasonal baseline, and the online linear
model before deciding whether it helps your application:

```bash
pip install -e '.[data]'
python examples/benchmark_traffic_models.py --uci
# Or use an already downloaded CSV (plain or gzip-compressed).
python examples/benchmark_traffic_models.py --csv /path/to/traffic.csv.gz
```

The JSON report includes aggregate and lead-time errors, training warnings,
data-window selection, seed, and dependency versions. Forecast evaluation
rejects duplicate timestamps and gaps; the hourly window helper collapses only
agreeing duplicate readings and never fills gaps. Neural forecasts are
experimental point estimates; wrap any forecaster in `ConformalTrafficForecaster`
for calibrated intervals. Neural models export to Go for fixed-offset inference
(see [portable model contracts](docs/PORTABLE_NEURAL.md)).
See the [neural forecasting guide](docs/NEURAL_FORECASTING.md) for the evaluation
protocol, compatibility changes, and contribution ideas.

## Intervals, direct forecasts, and hazards

```python
from opentrace_ml import (
    ConformalTrafficForecaster, DirectTrafficForecaster, cluster_detections,
    hazard_route_counts,
)

# 90% intervals around a direct gradient-boosted 24-hour model with holidays.
model = ConformalTrafficForecaster(
    lambda: DirectTrafficForecaster(lags=24, horizon=24, holidays=holidays),
    coverage=0.9, calibration_windows=10,
).fit_frame(frame)
forecast = model.forecast(next_hour, periods=24)  # adds lower/upper columns

# Count each pothole once, however many frames saw it.
potholes, other_hazards = hazard_route_counts(cluster_detections(located, radius_m=8))
```

Score detectors with COCO-style AP from the command line:

```bash
opentrace-ml rdd2022-split --root /data/RDD2022/train --output split.json
opentrace-ml evaluate-detections --annotations /data/RDD2022/train \
  --predictions predictions.json --split split.json
```

See [ML capabilities](docs/ML_CAPABILITIES.md) and the
[RDD2022 workflow](docs/RDD2022.md).

## Python quick start

```python
from opentrace_ml import GeoPoint, detections_to_geojson, geolocate_detections
from opentrace_ml.vision import parse_pascal_voc

detections = parse_pascal_voc("India_000001.xml", timestamp_seconds=5.0)
trace = [
    GeoPoint(22.3072, 73.1812, 0.0),
    GeoPoint(22.3080, 73.1830, 10.0),
]

located = geolocate_detections(detections, trace)
geojson = detections_to_geojson(located)
```

## Dynamic-programming ensembles and parallel training

`HorizonEnsembleForecaster` selects neural or baseline models for each forecast
lead using chronological validation windows. A dynamic-programming optimizer
balances validation MAE against a penalty for switching models. Independent
candidates can be evaluated and refit in parallel CPU processes with `n_jobs`.

```bash
python examples/parallel_horizon_ensemble.py --n-jobs 2
```

The offline example reports calibration scores separately from an untouched
future test window. See the [ensemble guide](docs/HORIZON_ENSEMBLE.md) for the
API, recurrence, reproducibility, and evaluation constraints.

## Train in Python, forecast in Go

The Python traffic forecaster can export a data-only model snapshot. Go loads
the scaler, learned coefficients, intercept, and lag history without Python or
CGo. Prediction is O(lags); recursive forecasting is O(horizon × lags).

```bash
python examples/export_traffic_model.py --synthetic-demo --output /tmp/opentrace-traffic.json
(cd go && go run ./examples/forecast /tmp/opentrace-traffic.json \
  2026-09-04T00:00:00Z 2026-09-04T01:00:00Z)
```

See [portable traffic inference](docs/STAGE_5.md) for the Python and Go APIs,
timestamp/cadence rules, benchmarks, and numerical parity tests.

## Prepare a private GPX trace

Trace preparation requires explicit consent, replaces the raw trip identifier
with an HMAC pseudonym, removes exact duplicate samples and implausible speed
jumps, and normalizes timestamps. Never use a hardware device ID as `trip_id`.

```python
import os

from opentrace_ml import load_gpx_points, prepare_trace

points = load_gpx_points("trip.gpx")
trace = prepare_trace(
    points,
    trip_id="export-123",
    secret_key=os.environ["OPENTRACE_PSEUDONYM_KEY"],
    consent_granted=True,
)
```

`trace.points` still contains sensitive coordinates. Keep it inside the private
pipeline and publish only reviewed, aggregated outputs. Read the
[privacy-safe trace stage](docs/STAGE_3.md) and
[map-matching stage](docs/STAGE_4.md) before integrating real traces.

For deployment guidance on pseudonym key rotation, compromise response, and
trace-data retention, see
[Privacy and key management](docs/PRIVACY_AND_KEY_MANAGEMENT.md).

## Public-data examples

These examples require the corresponding optional dependency or a user-provided
dataset download:

```bash
# Download the CC BY 4.0 UCI dataset and forecast 24 hours.
python examples/forecast_uci.py

# Read an already downloaded and extracted RDD2022 directory.
python examples/rdd_annotations.py /path/to/RDD2022

# Download an OSM driving graph and print its size.
python examples/osm_graph.py

# Backtest the traffic forecaster on public UCI data.
python examples/traffic_backtest.py
```

## Choose a contribution

New contributors can start with one bounded issue:

| Interest | Suggested issue |
|---|---|
| ML evaluation | [#20 — Evaluate across public-data seasons](https://github.com/vrajpatell/opentrace-ml/issues/20) |
| Streaming ML | [#21 — Diagnose online learning and scaling](https://github.com/vrajpatell/opentrace-ml/issues/21) |
| Neural inference and Go | [#22 — Design portable neural inference](https://github.com/vrajpatell/opentrace-ml/issues/22) |
| OpenStreetMap and routing | [#3 — Add a tiny offline OSM integration fixture](https://github.com/vrajpatell/opentrace-ml/issues/3) |
| Go performance | Extend [benchmarks and cross-language conformance tests](docs/GO_PERFORMANCE.md) |
| Detector integrations | [#4 — Add an optional MMDetection/RTMDet adapter](https://github.com/vrajpatell/opentrace-ml/issues/4) |
| GPS processing | [#8 — Split traces around long recording gaps](https://github.com/vrajpatell/opentrace-ml/issues/8) |
| Last-mile delivery | Pick from [help wanted](docs/LAST_MILE.md#help-wanted): field trials, OSM turn restrictions, addresses in more scripts |
| Privacy and aggregation | [#10 — Add a minimum-contributor gate](https://github.com/vrajpatell/opentrace-ml/issues/10) |

If you are unsure where to begin, introduce yourself in
[GitHub Discussions](https://github.com/vrajpatell/opentrace-ml/discussions) with
your interests in Python, ML, computer vision, GIS, routing, privacy, testing, or
documentation. You can also comment on an issue before starting work.

## Contributing

Please follow the [code of conduct](CODE_OF_CONDUCT.md) and report
vulnerabilities privately as described in the [security policy](SECURITY.md).

1. Read [CONTRIBUTING.md](CONTRIBUTING.md) and
   [DATA_LICENSES.md](DATA_LICENSES.md).
2. Fork the repository and create a focused branch.
3. Add tests for externally visible behavior.
4. Run `ruff check .`, `mypy`, and `python -m pytest -q`.
5. Open a pull request describing the behavior and data/licensing impact.

Do not commit datasets, private GPS traces, credentials, or model weights.

## Supported public data

| Source | First use | Licence |
|---|---|---|
| RDD2022 | Road-damage detection annotations | CC BY 4.0 |
| UCI Metro Interstate Traffic Volume | Incremental traffic forecasting | CC BY 4.0 |
| OpenStreetMap | Road-network geometry | ODbL 1.0 |

Dataset files are downloaded by the user and remain under their original
licences. See [DATA_LICENSES.md](DATA_LICENSES.md) before downloading,
redistributing, or publishing derived data.

RDD2022-derived detections are application-layer signals, not an authorized
source for editing OpenStreetMap. OpenTrace does not upload them to OSM.

## Core modules

| Module | Responsibility |
|---|---|
| `models.py` | Stable detection and GPS data contracts |
| `vision.py` | Model-agnostic annotation parsing |
| `protocols.py` | Detector and traffic-forecaster adapter contracts |
| `evaluation.py` | Detection metrics, COCO-style AP, interval metrics, rolling and multi-station evaluation |
| `forecasting.py` | Incremental traffic-volume forecasting with prequential drift monitoring |
| `neural.py` | Batch CPU neural forecasting with training-only scaling and optional early stopping |
| `direct.py` | Direct multi-horizon forecasting with holidays and known-future covariates |
| `conformal.py` | Conformal prediction intervals per forecast lead |
| `drift.py` | Page–Hinkley change detection |
| `hazards.py` | Clustering repeated detections into road hazards |
| `hmm_matching.py` | HMM map matching over directed road networks |
| `lastmile/` | Experimental last-mile planning, tracking, distance audit, and payout checks |
| `fieldkit/` | Experimental map datasets, pin checks, fast permitted routing, and the `run_case` JSON contract |
| `cli.py` | `opentrace-ml` command-line tools |
| `baselines.py` | Persistence and seasonal-naive reference forecasts |
| `ensemble.py` | Dynamic-programming horizon selection and parallel candidate training |
| `portable_forecasting.py` | Validated JSON model snapshots and portable inference |
| `geo.py` | GPS interpolation, distances, and GeoJSON |
| `gpx.py` | Timestamped GPX loading and normalization |
| `trace.py` | Consent, pseudonymization, and trace cleaning |
| `map_matching.py` | Engine-independent matched/unmatched trace contracts |
| `routing.py` | Transparent, auditable route scoring with configurable and fitted weights |
| `aggregation.py` | Thresholded and differentially private aggregate exports |
| `datasets.py` | Metadata and optional public-data adapters |
| `go/` | Native standard-library-only execution core and adapters |
| `spec/v1/` | Language-neutral JSON contracts |
| `go/testdata/conformance/v1/` | Shared Python/Go compatibility fixtures, also included in downloaded Go modules |

API reference: build it locally with `pip install -e '.[docs]' && mkdocs serve`.
See the [architecture notes](docs/ARCHITECTURE.md),
[current-stage use cases](docs/USE_CASES.md), and [roadmap](docs/ROADMAP.md) for
the design boundaries and planned integrations.

## Project status

Version `0.2.0a1` is an alpha release. APIs may change while reproducible
computer-vision, forecasting, and route-intelligence integrations are developed.

## License

OpenTrace ML source code is licensed under the Apache License 2.0.

External datasets, map data, model weights, and generated derivative databases
are not covered by Apache-2.0. Each resource remains subject to its original
licence and attribution requirements. See [DATA_LICENSES.md](DATA_LICENSES.md).
