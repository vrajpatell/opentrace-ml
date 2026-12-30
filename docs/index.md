# OpenTrace ML

OpenTrace ML is an alpha Python and Go library for road-intelligence
applications built from computer-vision detections, traffic forecasts, and
privacy-aware GPS traces. It provides small, model-independent building blocks
rather than a hosted service.

- **Install, quick starts, and the five-minute offline demo:** see the
  [README](https://github.com/vrajpatell/opentrace-ml#readme).
- **New ML tools** (intervals, direct forecasts, drift, AP, hazard clustering,
  HMM map matching, route weights, differential privacy):
  [ML capabilities](ML_CAPABILITIES.md).
- **Last-mile delivery** (gate choice, permitted routes, tracking gaps, distance and
  payout checks): [guide](LAST_MILE.md).
- **Design:** [architecture](ARCHITECTURE.md), [use cases](USE_CASES.md),
  [roadmap](ROADMAP.md).
- **Forecasting:** [neural forecasting](NEURAL_FORECASTING.md),
  [horizon ensembles](HORIZON_ENSEMBLE.md),
  [portable models](PORTABLE_NEURAL.md).
- **Privacy:** [trace preparation](STAGE_3.md), [map matching](STAGE_4.md),
  [key management](PRIVACY_AND_KEY_MANAGEMENT.md).
- **Release status:** [0.2.0a1 readiness and measured results](RELEASE_READINESS.md),
  [release procedure](RELEASING.md).

The API reference in the navigation is generated from the package docstrings.
