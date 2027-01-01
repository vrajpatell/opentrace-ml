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
  WORKER --> FK["fieldkit.run_case, if enabled"]
  FK --> OSM["Packaged Vadodara map"]
```

The core distribution and Go module are unchanged. The app imports the checked-out Python sources. The UI bundles its fonts, icons, charts and map code. There are no runtime map-provider requests. Streets, access reports, hours, entrances and the benchmark come from OpenTrace's Apache-2.0 fixtures. Trees, land cover and water are illustrative. This describes the default map. The [real map](#show-the-real-map) uses packaged OpenStreetMap and Overture data and shows its credit. No tiles are loaded in either mode. Never send private viewport data to a public tile service.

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
2. From a clean checkout of the reviewed commit, run `python deploy/huggingface/package_space.py build/space`. Inspect `tar tzf build/space/opentrace-source.tar.gz`. The script archives only Python package sources, the packaged Vadodara map with its notice, selected app sources and locks, the synthetic benchmark and license notices. No working-directory data, test files, credentials or screenshots enter the archive.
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

## Shared v1 contract and Fieldkit

```bash
curl -fsS http://127.0.0.1:7860/api/case -H 'Content-Type: application/json' -d '{
  "schema_version":"1.0","operation":"plan_route",
  "dataset_id":"neelkamal-fixture/1",
  "inputs":{"mode":"scooter","scenario":"base"},"options":{}
}'
```

The six operations are `validate_pin`, `rank_entrances`, `plan_route`, `process_trace`, `audit_trip` and `benchmark`. On the default map, benchmark uses `last_mile_synthetic` and the others use `neelkamal-fixture/1`. The app accepts WGS84 [longitude, latitude] within the demo area, metres, seconds, aware timestamps and integer minor units (the demo's invented rate card is in rupees, so paise). The public request model rejects extra fields, raw traces and free-form addresses. Address input matches the local example list before sending an ID. Unknown strings stay local and trigger confirmation. Options are reserved and currently empty.

### Show the real map

```bash
LASTMILE_BACKEND=fieldkit python -m uvicorn apps.lastmile.server:app --host 127.0.0.1 --port 7860 --no-access-log
```

The same seven views then show a small part of Gotri, Vadodara, on [open map data](FIELDKIT.md). The streets, buildings and gates are real. The orders, pins, gate reports, GPS and rates are invented, and the pages say so. In Docker, add `-e LASTMILE_BACKEND=fieldkit`. Without the variable the server keeps the fictional neighbourhood. One server shows one map, and a request for the other one is answered with `unavailable`.

`apps/lastmile/real_map.py` is the only place that knows both formats. It sends requests that follow `spec/fieldkit/v1/` and arranges the answers for the screens. It does not route, rank or guess by itself.

| Page | `run_case` operations |
| --- | --- |
| Overview, Route planner | `validate_pin`, `rank_entrances`, `plan_route` per vehicle, `process_trace`, `audit_trip` |
| Pin intelligence, Navigation | `validate_pin`, `rank_entrances`, `plan_route` |
| GPS laboratory, Payout auditor | the same three, then `process_trace` and `audit_trip` on simulated fixes |
| ML benchmarks | `benchmark` with the suites `pins`, `gates` and `routing` |

- The app requests use dataset `vadodara_demo` and their own scenarios: `base`, `wrong_pin`, `conflicting_address`, `gate_closed` and `all_gates_closed`. Pickups are points on public streets, not businesses. `GET /api/config` lists the options.
- `GET /api/basemap` returns the streets and outlines once, about 0.9 MB. The page shows the credit for OpenStreetMap and Overture under every map, as [the data licence](https://github.com/vrajpatell/opentrace-ml/blob/main/DATA_LICENSES.md) requires. No tile service is called.
- Every ride asks for confirmation, because turn bans are only partly mapped. When no permitted route is known, no line is drawn.
- The clock is fixed, so the demo gives the same answers every day.
- The unrestricted length and the list of rejected movements exist only for the fictional map. The real map shows what each permission rests on instead.
- Private uploads work as before and are not matched to the real map.

`tests/app/real_map_browser.py` drives this mode in Chromium against port 7862, or `DASHBOARD_URL`.

## Interpretation and blockers

- The motorcycle selection uses the scooter profile. A full walking delivery can be prohibited even when the final internal walk is valid. Speeds are assumptions for gate checks. No reliable ETA, independent motorcycle calibration or separate wing metadata exists here.
- GPS playback shows observations or explicitly labelled estimates. Network loss is simulated on the device timeline. A missing GPS interval is skipped. The comparison uses raw increments within uninterrupted stretches, the library's cleaned distance and its independent HMM audit. Playback points use trace cleaning and a separate observation-level HMM pass. They are not a reconstruction of every audited metre.
- The rate card is fictional. Expected minus reported is a comparison only. The selected GPS basis must cover at least 95% of eligible time. Missing distance is never billed as an estimate.
- No trained entrance model ships. The benchmark reports offline synthetic results, sample sizes and available intervals. F1 is derived from rounded precision and recall. No field accuracy, real traffic or production latency is established.
- Before operational use, validate licensed street and turn data, fresh gate reports and authorized building interiors. Measure accuracy and uncertainty with consented ground truth, validate payout policy semantics, test real devices, perform security and deletion reviews and load-test resource limits.
