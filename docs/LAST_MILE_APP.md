# OpenTrace ML • Last-Mile Intelligence

[Public demo](https://huggingface.co/spaces/vrajptl/opentrace-ml-lastmile) · [Library behavior](LAST_MILE.md) · [Recorded benchmark](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/benchmarks/last_mile_synthetic.json)

This CPU dashboard explores a fictional delivery in Vadodara. Use **Standard delivery** to see why a rider travels 686 m to an accessible gate. The unrestricted directed graph gives about 366 m if access and turn rules are ignored. That comparison is never offered as a ride. Try the blocked U-turn, conflicting address, expired gate report, lift outage and unknown interior scenarios. Reset restores the original scooter delivery and rate card.

![Desktop overview of the fictional delivery](https://raw.githubusercontent.com/vrajpatell/opentrace-ml/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/screenshots/overview.png)

[Route comparison](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/screenshots/routes.png) · [GPS laboratory](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/screenshots/tracking.png) · [Benchmark report](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/screenshots/benchmarks.png) · [Mobile overview](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/screenshots/mobile.png)

These screenshots were captured by Chromium against the local production frontend and API. They contain synthetic fixtures only.

## Runtime architecture

```mermaid
flowchart TD
  UI["React + TypeScript"] --> MAP["Leaflet and local artwork"]
  UI --> CHART["Plotly charts"]
  UI --> API["FastAPI on 7860"]
  API --> CASE["Pydantic case validation"]
  API --> PRIVATE["Private host only"]
  PRIVATE --> AUTH["Token, consent, size checks"]
  AUTH --> PARSE["One-use upload worker"]
  PARSE --> LIB["OpenTrace lastmile"]
  CASE --> WORKER["One-use case worker"]
  WORKER --> LIB
  WORKER --> REPORT["Synthetic benchmark JSON"]
  WORKER -.-> FK["Optional fieldkit.run_case"]
```

The core distribution and Go module are unchanged. The app imports the checked-out Python sources. The UI bundles its fonts, icons, charts and map code. There are no runtime map-provider requests. Streets, access reports, hours, entrances and the benchmark come from OpenTrace's Apache-2.0 fixtures. Trees, land cover and water are illustrative. No OpenStreetMap data or tiles are loaded. If adding OSM data, follow [the repository data policy](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/DATA_LICENSES.md), show [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) on the map and use a permitted tile service. Never send private viewport data to a public tile service.

## Run locally

Use Linux, Python 3.12 and Node 24. From the repository root run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r apps/lastmile/requirements.txt
(cd apps/lastmile && npm ci && npm run build)
export PYTHONPATH="$PWD/src:$PWD" OPENBLAS_NUM_THREADS=1
python -m uvicorn apps.lastmile.server:app --host 127.0.0.1 --port 7860 --no-access-log
```

Open [localhost](http://127.0.0.1:7860). Use `LASTMILE_WORKER=spawn` on machines without Unix domain sockets. The default Linux forkserver preloads the offline engine. Application Python pins are in `requirements.txt`, regenerated with `uv pip compile requirements.in -o requirements.txt` in the app directory. The npm lockfile pins frontend packages. Update both locks deliberately and repeat the tests after dependency changes.

For the container, run

```bash
docker build -f deploy/huggingface/Dockerfile -t opentrace-lastmile .
docker run --rm --name lastmile -p 127.0.0.1:7860:7860 opentrace-lastmile
```

The final stage runs as UID 1000. The liveness probe is `GET /healthz`. Readiness at `GET /readyz` checks that the engine imports and static bundle and benchmark exist. Also run a plan request to verify worker startup. Requests have a 12-second body deadline, an 8 KiB case limit, a 10-second result wait per worker and two simultaneous workers per server. Busy workers return HTTP 429. Limits are per instance.

## Verification

In a second terminal with the same environment and the server running

```bash
python -m pip install pytest httpx playwright
python -m pytest -q tests/app
python -m playwright install --with-deps chromium --only-shell
python tests/app/browser.py
python tests/app/private_browser.py
```

The private test starts a loopback server on port 7861 with a temporary token, processes each supported format using generated observations and clears the result. The public browser exercise changes scenarios, tests map controls and playback, edits rates, checks mobile layout, and simulates a failed API call and recovery. Screenshots go to `build/screenshots`. Set `DASHBOARD_URL` to the direct Space host to exercise a deployment. Use a synthetic-only deployment. The dedicated [workflow](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/.github/workflows/lastmile-app.yml) builds the local and Space images and runs Chromium against the latter. The existing core CI continues to cover Python, Go, package distribution, offline geo and docs.

## Publish a public Space

1. Review the committed source tree and confirm the authenticated owner. Create a public Docker Space called `opentrace-ml-lastmile` on CPU Basic. Keep storage, dev mode and private upload settings off.
2. From a clean checkout of the reviewed commit, run `python deploy/huggingface/package_space.py build/space`. Inspect `tar tzf build/space/opentrace-source.tar.gz`. The script archives only Python package sources, selected app sources and locks, the synthetic benchmark and license notices. No working-directory data, test files, credentials or screenshots enter the archive.
3. Run `docker build -t lastmile-space build/space` and smoke-test it as above. Upload only `Dockerfile`, `README.md` and `opentrace-source.tar.gz` from that directory to the Space root in one commit. The generated Dockerfile records the source revision and uses a scratch stage to unpack the reviewed sources. No PyPI release of OpenTrace is required.
4. Check the build, startup, both probes and the rendered public UI. Verify that posting to `/api/upload/csv` returns 403. Roll back by redeploying all three files from a previously tested revision. GitHub Actions does not publish automatically.

## Private trip testing

Use a separate, access-controlled host. The public build refuses private mode when the Space ID is present. The private [Compose configuration](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/deploy/huggingface/private.compose.yml) binds to loopback, uses a read-only root and temporary memory filesystem, disables core dumps and container logging, and requires a token. Inject `LASTMILE_ACCESS_TOKEN` from a secret manager, with at least 32 random characters. Keep it out of shell history, images and Git. Start with `docker compose -f deploy/huggingface/private.compose.yml up --build`. For remote access require TLS, authenticated VPN or SSO, narrow access, no request buffering on disk, no body or credential logging, and disabled proxy caches. Rotate the token between trials.

Set the rate card before uploading. In GPS laboratory, supply a token and confirm consent for playback and distance auditing. One file represents one continuous delivery leg. Send only de-identified fixes. No customer details or identifiers are needed. Use increasing timezone-aware ISO-8601 timestamps, separated by at least 0.1 s, over at most 24 hours. Limits are 512 KiB and 1,500 points.

| Format | Fields |
| --- | --- |
| CSV | longitude, latitude, timestamp and optional accuracy_m |
| GPX | One trkseg with trkpt lat/lon and time children |
| GeoJSON | FeatureCollection of Points with properties.timestamp or a single LineString with properties.times |

Accuracy defaults to 10 m when absent. GPX uses that default. The private map has no basemap. Without an approved network the app leaves planned and matched distances unavailable and uses cleaned GPS for payout evaluation.

The upload endpoint checks a bearer token and the `X-Trip-Consent: distance_audit` header before reading the body. The app does not intentionally write trip files or retain a trip database. It overwrites the mutable input buffer and ends the processing worker. Responses use no-store. Clear the trip in the UI, leave the lab and auditor, or let its five-minute browser timer expire. Close the browser and destroy the isolated environment after testing. Python, browser and transport buffers may contain temporary copies. Timer throttling is possible. These controls do not guarantee physical erasure of memory or remove the original file. Verify host-level disposal, swap, telemetry, backups and retention before testing real data.

## Shared v1 contract and Fieldkit handoff

```bash
curl -fsS http://127.0.0.1:7860/api/case -H 'Content-Type: application/json' -d '{
  "schema_version":"1.0","operation":"plan_route",
  "dataset_id":"neelkamal-fixture/1",
  "inputs":{"mode":"scooter","scenario":"base"},"options":{}
}'
```

The six operations are `validate_pin`, `rank_entrances`, `plan_route`, `process_trace`, `audit_trip` and `benchmark`. Benchmark uses `last_mile_synthetic`. Other operations use `neelkamal-fixture/1`. The app accepts WGS84 [longitude, latitude] within the demo area, metres, seconds, aware timestamps and integer paise. The public request model rejects extra fields, raw traces and free-form addresses. Address input matches the local example list before sending an ID. Unknown strings stay local and trigger confirmation. Options are reserved and currently empty.

1. After the separate backend lands, test `opentrace_ml.fieldkit.run_case(dict)` with all six operations in an isolated checkout. Add any needed app-only dependencies to the lock. Do not activate a backend that can return private records on the public Space.
2. Set `LASTMILE_BACKEND=fieldkit` on staging and restart. [The adapter](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/adapter.py) forwards the validated request and validates the v1 response including status, data, geojson, warnings, provenance and metrics. A missing backend reports unavailable. No silent fallback or model training runs.
3. Agree on operation-specific payloads. The envelope alone does not define UI fields. Normalize backend differences at the adapter boundary. The current UI expects plan summaries equivalent to LastMilePlan.as_dict(), street and entrance features with role and id, line roles to_pickup, delivery and walking, mode comparisons, trace frames, audit and payout, and the recorded benchmark shape. Inspect [the frontend client](https://github.com/vrajpatell/opentrace-ml/blob/b37de72ce188948697179479437f9633e5cfd9a1/apps/lastmile/api.ts). Add fixture-based integration checks before enabling new dataset IDs or options. Keep private ingestion separate.
4. Repeat public and private controls, browser tests and reference comparisons. Unset the backend variable and restart to restore the offline library.

## Interpretation and blockers

- The motorcycle selection uses the scooter profile. A full walking delivery can be prohibited even when the final internal walk is valid. Speeds are assumptions for gate checks. No reliable ETA, independent motorcycle calibration or separate wing metadata exists here.
- GPS playback shows observations or explicitly labelled estimates. Network loss is simulated on the device timeline. A missing GPS interval is skipped. The comparison uses raw increments within uninterrupted stretches, the library's cleaned distance and its independent HMM audit. Playback points use trace cleaning and a separate observation-level HMM pass. They are not a reconstruction of every audited metre.
- The rate card is fictional. Expected minus reported is a comparison only. The selected GPS basis must cover at least 95% of eligible time. Missing distance is never billed as an estimate.
- No trained entrance model ships. The benchmark reports offline synthetic results, sample sizes and available intervals. F1 is derived from rounded precision and recall. No field accuracy, real traffic or production latency is established.
- Before operational use, validate licensed street and turn data, fresh gate reports and authorized building interiors. Measure accuracy and uncertainty with consented ground truth, validate payout policy semantics, test real devices, perform security and deletion reviews and load-test resource limits.
