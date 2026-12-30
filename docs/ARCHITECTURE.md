# Architecture

OpenTrace ML uses shared event contracts to keep vision, forecasting, and
routing components independent.

Python provides training, public-data tooling, and reference implementations.
Go provides a native execution core for latency-sensitive services and edge
processes. Both consume the versioned schemas in `spec/` and must pass the same
fixtures in `go/testdata/conformance/`.

The traffic forecaster exports a data-only JSON inference snapshot containing
its scaler, linear parameters and recent observations. Both Python and Go
implement that versioned inference equation; Go does not require the Python
training runtime. See [stage five](STAGE_5.md) for the explicit timestamp and
cadence contract.

## Data flow

1. A detector emits a label, confidence, bounding box, frame identifier, and
   video-relative timestamp.
2. The private trace boundary verifies consent, pseudonymizes the trip ID, and
   removes duplicate or implausible samples.
3. A map-matcher adapter emits one ordered matched or unmatched observation for
   every prepared trace point.
4. GPS interpolation attaches the detection to a latitude and longitude.
5. The traffic forecaster learns from each new timestamped volume observation.
6. Route scoring combines hazard counts, predicted traffic, unmatched map
   coverage, and distance into an auditable reliability score.
7. Routes and detections are exported as GeoJSON for MapLibre, GIS software, or
   a downstream API.

## Last-mile delivery

`opentrace_ml.lastmile` is a separate layer. It uses the contracts above; nothing in the
core imports it.

```mermaid
flowchart LR
    A["Address and pin"] --> P["Pin check"]
    P --> E["Entrance choice"]
    N["Road network, turn rules, closure reports"] --> R["Permitted routing"]
    R --> E
    E --> L["Plan: ride, walk, open questions"]
    G["GPS fixes"] --> T["Live tracking"]
    G --> D["Distance audit"]
    D --> Y["Payout check"]
    C["Caller's rate card"] --> Y
```

- Rules decide what is permitted. A learned ranker may only reorder what is left.
- Routing remembers enough earlier roads to apply bans that span several junctions.
- Gates are checked at the expected time of arrival, not at departure.
- Decisions take `now` as an argument, so they can be replayed.
- Go shares observation checks, access decisions, observed distance and payout sums.
  The rest is Python only. See [Last-mile delivery](LAST_MILE.md).

## Boundaries

- The core package does not download or bundle datasets automatically.
- Model frameworks are adapters, not required core dependencies.
- Map rendering belongs in downstream applications.
- OSM routing engines such as Valhalla remain external services.
- Consent and privacy checks must happen before private GPS traces enter a
  downstream pipeline.
- Raw device IDs must never enter OpenTrace. Deployments provide a trip-scoped
  identifier and retain the HMAC secret outside code and logs.
- Deployment key rotation, compromise response, and trace-retention guidance is
  documented in [Privacy and key management](PRIVACY_AND_KEY_MANAGEMENT.md).
- `PreparedTrace.points` remains sensitive. Community layers must expose only
  thresholded, aggregated centerlines after human review, never raw traces.
- RDD2022-derived detections remain application-layer output and are not an
  authorized source for OpenStreetMap edits.

## Stable contracts

The initial contracts are `BoundingBox`, `Detection`, `GeoPoint`,
`GeoDetection`, `PreparedTrace`, and `MapMatchResult`. Backends may change as
long as they produce these objects or equivalent serialized records.

The Go core has no third-party dependencies and no CGo requirement. Interfaces
sit at coarse external boundaries such as `MapMatcher`; hot in-memory loops use
concrete slices. See [Go performance and compatibility](GO_PERFORMANCE.md).

## Next integration boundary

OSRM, Valhalla, FMM, or other adapters implement the model-independent
`MapMatcher` protocol. The next integration milestone is a legally documented,
offline OSM fixture so adapter tests never contact public OSM services.
