# Machine-learning capabilities

This guide covers the forecasting, detection, map-matching, routing, and privacy
tools added after the 0.2.0a1 evaluation. Each section says what the tool does,
how to use it, and what it does not guarantee. None of these tools has yet been
evaluated on the public UCI, RDD2022, or loop-detector datasets in this
repository; run the commands below on your data before relying on them.

## Prediction intervals (conformal)

`ConformalTrafficForecaster` wraps any `TrafficForecaster` factory. During
`fit_frame` it backtests the final `calibration_windows` windows of the training
data, takes the finite-sample conformal quantile of absolute errors at each
forecast lead, and refits the base model on all rows.

```python
from opentrace_ml import ConformalTrafficForecaster, NeuralTrafficForecaster, interval_metrics

model = ConformalTrafficForecaster(
    lambda: NeuralTrafficForecaster(lags=24, early_stopping=True),
    coverage=0.9, horizon=24, calibration_windows=10,
).fit_frame(train)
result = model.forecast(next_hour, periods=24)
# columns: timestamp, predicted_traffic_volume, lower_traffic_volume, upper_traffic_volume
print(interval_metrics(test.traffic_volume, result.lower_traffic_volume,
                       result.upper_traffic_volume, nominal_coverage=0.9))
```

- 90% coverage needs at least 9 calibration windows (`ceil(c / (1 - c))`).
- The guarantee assumes calibration and future errors are exchangeable. Traffic
  drifts, so check empirical coverage with `interval_metrics`. It also reports
  the Winkler interval score, which penalizes intervals that are wide or miss.
- Start forecasts exactly one training step after the final observation, using
  the training cadence and timezone. The wrapper aligns returned rows by
  timestamp and rejects gaps, duplicates and nonfinite predictions.
- Calibration refits the base model once per window. The deterministic
  benchmark reuses predictions from identical training prefixes and reports
  pooled and per-lead coverage with `--intervals`.

## Direct 24-hour forecasts, holidays, covariates, gradient boosting

`DirectTrafficForecaster` predicts every lead at once from the forecast origin,
so it never feeds its own guesses back in as inputs. The default estimator is
scikit-learn's `HistGradientBoostingRegressor` (one model per lead). Pass any
regressor instead; `MLPRegressor` and other multi-output models learn all leads
jointly.

```python
from opentrace_ml import DirectTrafficForecaster
from opentrace_ml.datasets import fetch_uci_traffic_volume, uci_covariates

raw = fetch_uci_traffic_volume()
covariates, holidays = uci_covariates(raw)
model = DirectTrafficForecaster(lags=24, horizon=24, holidays=holidays)
```

Features are the last `lags` observations, the calendar position of the first
target, a holiday flag for each lead, and (optionally) each lead's covariates.

- Holidays are known in advance, so they are always fair to use.
- `covariates` must contain only values available at forecast time. UCI's
  observed weather is an oracle for future hours; replace it with weather
  forecasts, or use holidays only, for honest evaluation.
- No Go export exists for direct models yet; they are a Python training and
  evaluation surface.

## Neural convergence

`NeuralTrafficForecaster(early_stopping=True)` chooses the number of Adam epochs
on the chronologically last `validation_fraction` of training examples (never a
random split, so the future cannot leak into preprocessing), then refits on all
examples for that many epochs. `training_report` records the solver, iterations,
and whether training converged; the default L-BFGS path reports `converged:
False` when it hits `max_iter`. Exported early-stopped models use the same
portable format and run in Go unchanged.

## Blending instead of selecting

`HorizonEnsembleForecaster(..., combination="blend")` averages every candidate at
each lead with inverse-MSE (Bates–Granger) weights from its calibration windows.
Use it when the per-lead winner is unstable across windows, as in the 0.2.0a1
evaluation where selection lost to the standalone neural model. Weights appear
in `selection_report["blend_weights"]`. Blended ensembles cannot be exported to
the v1 Go format yet; `export_model()` raises.

## Drift detection

`OnlineTrafficForecaster` now scores each new observation before learning from
it (prequential evaluation) and stores the error in `last_residual`. Attach a
`PageHinkleyDetector` to flag sustained increases in absolute error:

```python
from opentrace_ml import OnlineTrafficForecaster, PageHinkleyDetector

model = OnlineTrafficForecaster(
    lags=24, drift_detector=PageHinkleyDetector(delta=10, threshold=3000, min_samples=48)
)
```

`delta` and `threshold` are in traffic counts. Errors are large while the model
warms up, so set `min_samples` past that period. Alarms are appended to
`drift_events`; the model keeps learning, and the application decides whether to
alert or retrain.

## Multi-station evaluation

All 0.2.0a1 evaluation used one I-94 station. `evaluate_stations` backtests
every model on every station with identical folds and ranks them per station:

```python
from opentrace_ml import evaluate_stations
from opentrace_ml.datasets import select_regular_window, wide_sensor_frames

stations = wide_sensor_frames(pd.read_hdf("metr-la.h5"), missing_values=(0,))
frames = {name: select_regular_window(f, samples=2016, frequency="5min")
          for name, f in list(stations.items())[:20]}
results = evaluate_stations(frames, candidates, initial_window=1440, horizon=12,
                            frequency="5min")
print(results.groupby("model")[["mae", "rank"]].mean())
```

METR-LA and PEMS-BAY record speed, not volume, and METR-LA uses 0 for missing
readings. Download them yourself and follow each dataset's terms; they are not
bundled. Reading `.h5` files needs PyTables (`pip install tables`).

## Detection metrics comparable with published results

`average_precision` computes COCO-style 101-point interpolated AP per label at
IoU 0.50:0.05:0.95. Matching and interpolation agree with `pycocotools` to
floating-point precision on randomized tests (area range "all", no per-image
detection cap). `report.map_at(0.5)` is mAP@0.5 and
`report.mean_average_precision` is AP@[.5:.95]. `precision_recall_curve` returns
one operating point per distinct confidence threshold. AP breaks confidence
ties by lexicographic frame ID and then input order within each frame.
Zero-pad numeric IDs to match COCO's numeric image ordering.

## RDD2022 train/evaluate workflow

See [RDD2022 workflow](RDD2022.md) for the `opentrace-ml` command-line tools.

## One hazard per physical defect

A camera sees the same pothole in many consecutive frames. `cluster_detections`
merges same-label detections within `radius_m` (single linkage) into one
`RoadHazard` with a confidence-weighted position, detection and frame counts,
and first/last sighting. `hazard_route_counts` turns hazards into the
`potholes`/`other_hazards` inputs of `RouteSignals`, so a pothole seen ten times
counts once. Use `min_detections=2` to drop one-frame false positives.

## HMM map matching

`HMMMapMatcher` implements Newson & Krumm (2009) over a `RoadNetwork` of directed
edges, built by hand or with `RoadNetwork.from_osmnx(graph)`. It satisfies the
existing `MapMatcher` contract, so its output is validated like any adapter and
feeds `aggregate_unmatched_traces` directly.

- Emission: Gaussian in GPS-to-road distance (`sigma_m`, default 4.07 m).
- Transition: exponential in |route distance − great-circle distance|
  (`beta_m`, default 3 m). Increase it for sparse sampling.
- Points with no road within `search_radius_m` are unmatched and split the trace
  into independent runs; so do moves no road path can explain.
- Confidence is the forward–backward posterior of the chosen edge.
- Small backward moves on one edge (GPS noise) are treated as standing still.

The matcher is pure Python and suited to batch processing of modest traces;
use Valhalla or another engine through `CallableMapMatcher` for high volume.

## Learned entrance ranking (last-mile delivery)

`LearnedEntranceRanker` orders the gates of one destination that a rider may lawfully
reach. It is a pairwise logistic model over seven named features, so each choice can be
explained by weight times feature. Access rules run first and the ranker cannot bring
back a gate they removed.

- `split_examples` holds out whole destinations and later dates together. Feature
  history counts only deliveries completed before the decision.
- `calibrate` picks a confidence threshold for a target error rate on separate data.
  Below it, the plan asks a person.
- On simulated deliveries it put the right gate first in 88.3 % of 554 held-out cases,
  against 81.2 % for the built-in rules (gain 7.0 points, 95 % interval 3.9 to 10.5).
  Gradient-boosted trees did no better and are not included.
- That is a check of the code, not of real-world accuracy, which is unknown. No trained
  model is shipped, and the rules are the default.

scikit-learn is loaded only to train. See [Last-mile delivery](LAST_MILE.md).

## Configurable and learned route scores

`score_route(signals, RouteScoreWeights(...))` replaces the fixed weights; the
defaults reproduce the previous score exactly, in Python and Go
(`ScoreRouteWithWeights`). `fit_route_weights(signals, observed_scores)` fits
non-negative linear weights to observed 0–100 outcomes with NNLS, keeping the
score transparent.

## Differentially private aggregation

`private_aggregate_unmatched_traces` releases candidate missing-road cells with
(ε, δ)-differential privacy per trip pseudonym:

1. Results sharing a pseudonym are merged; each trip contributes to at most
   `max_cells_per_trip` (k) cells, sampled at random if it touches more.
2. Each cell count gets two-sided geometric (discrete Laplace) noise with
   parameter `a = exp(-ε / k)`.
3. Only cells whose noisy count reaches `dp_release_threshold(ε, δ, k)` are
   returned. The threshold makes the chance that any cell seen by a single trip
   appears at most δ.

Thresholds are high at strong privacy (ε = 1, δ = 10⁻⁶, k = 5 needs a noisy
count of 76), so this suits dense, city-scale data. Each call spends its ε and
δ; repeated releases over the same trips add up. A trip pseudonym is not a
person, so someone with many trips is protected per trip only. Leave `rng`
unset in production. The release threshold applies to the noisy count.
It cannot establish how many actual trips visited a cell. The implementation
rejects settings where floating-point rounding loses the geometric noise
tail or makes sampling deterministic. These checks do not constitute a formal
privacy audit. For high-assurance deployments, have the mechanism reviewed
or use a vetted differential-privacy library.
