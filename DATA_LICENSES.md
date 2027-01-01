# Public data and attribution

The Apache License 2.0 in this repository applies only to OpenTrace ML source code. It
does not relicense external datasets, map data, imagery, annotations, or model
weights. One small map extract is bundled, in `opentrace_ml/fieldkit/data/vadodara_demo`,
under its own licences; see "Fieldkit map data" below.

## RDD2022

- Purpose: road-crack and pothole object detection.
- Source: <https://figshare.com/articles/dataset/21431547>
- Licence shown by the authoritative Figshare record: CC BY 4.0.
- Attribution: Arya et al., *RDD2022: A multi-national image dataset for
  automatic Road Damage Detection*.

## UCI Metro Interstate Traffic Volume

- Purpose: traffic-volume forecasting baseline.
- Source: <https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume>
- Licence: CC BY 4.0.
- Attribution: Hogue, J. (2019), UCI Machine Learning Repository,
  DOI 10.24432/C5X60B.

## Loop-detector benchmarks (user-supplied)

`datasets.wide_sensor_frames` reads tables such as METR-LA or PEMS-BAY that
users download themselves. OpenTrace does not download or bundle them; check
each source's terms and attribution requirements before use or publication.

## OpenStreetMap

- Purpose: road-network geometry and routing features.
- Source and terms: <https://www.openstreetmap.org/copyright>
- Licence: Open Database Licence (ODbL) 1.0.
- Required attribution: © OpenStreetMap contributors.

OpenStreetMap attribution should be visible by default in applications using
the library. Publicly used or distributed derivative databases may carry ODbL
share-alike obligations. Consult the OSM Foundation guidance before combining
OSM-derived geometry into a new public road database.

## Country facts

`src/opentrace_ml/world/countries.json` and `go/currencies.json` are derived from:

- Unicode CLDR release 48, and postal-code patterns from release 27. Copyright © 2004-2025
  Unicode, Inc. Unicode License v3, in `src/opentrace_ml/world/UNICODE-LICENSE.txt`.
- The IANA time-zone database `zone.tab`, in the public domain.

The driving side and corrections to postal codes are ours.

## Fieldkit map data

`src/opentrace_ml/fieldkit/data/vadodara_demo` is an extract of about 1.4 by 1.4 km of
central Vadodara from Overture Maps release 2026-12-16.0 (345 KB). Its `NOTICE.md` ships
with it and states sources, changes and licences:

- Roads, gates, areas and buildings: ODbL 1.0, "© OpenStreetMap contributors, Overture
  Maps Foundation". Building outlines include Google and Microsoft detections that
  Overture releases under ODbL.
- Places: CDLA Permissive 2.0, with some Apache 2.0 and CC0 records. Phone numbers,
  emails and postal addresses were removed.

Datasets you prepare with `scripts/fieldkit/prepare.py` carry the same licences and stay
on your machine. Adding Google Open Buildings directly (`--google`) uses its ODbL option,
because the result is combined with OpenStreetMap data. The verified terms of every
dataset that was considered, used or not, are in `docs/FIELD_EVALUATION.md` and
`opentrace_ml.fieldkit.catalog`.

## Application output versus OpenStreetMap edits

RDD2022-derived detections are used only as application-layer signals. OpenTrace
ML does not treat those detections as an authorized source for editing
OpenStreetMap and does not upload them automatically. CC BY 4.0 attribution may
not by itself satisfy the requirements for importing derived data into OSM.

Any future OSM contribution workflow must use a separately authorized source,
follow the OSM import and licensing guidance, obtain any required permission or
waiver, and require human review. Until that workflow exists, inferred road
damage and candidate roads must remain in a separate OpenTrace layer.

See the OSM Foundation's guidance on
[CC BY data](https://blog.openstreetmap.org/2017/03/17/use-of-cc-by-data/).

## Last-mile fixtures and address data

The neighbourhood, addresses, trips and rate cards used by `opentrace_ml.lastmile`, its
tests, its benchmark and `go/testdata/conformance/v1/lastmile.json` are original,
fictional and covered by Apache-2.0. Place names such as Vadodara are real; the streets
and buildings are not. No map extract, delivery-company data or personal trace is
included.

`LocalGazetteer` and `BuildingDirectory` hold data your application supplies. Check that
you may use it, and obtain the building's approval for interiors. An external geocoder
used through `GuardedGeocoder` remains subject to its own terms, including attribution
and limits on caching. Entrances learned from trips are personal data and must not be
added to OpenStreetMap automatically.

## Model weights

OpenTrace ML does not currently distribute model weights. Future weights must
have their own model card and licence after checking the training data,
architecture implementation, pretrained checkpoint, and export format. The
Apache-2.0 licence for this repository must not be assumed to cover weights.

## Redistribution policy

Download scripts and adapters may refer to external sources, but dataset files
must not be committed to this repository. The only exception is a small extract that
serves as an offline demonstration, whose licence allows redistribution, and that ships
with its own notice, manifest and checksums. Field trips and other personal data are
never an exception. Contributors should add source,
licence, version, attribution, and checksum information for every new dataset.

## Original release fixtures (2026-10-21)

- `tests/fixtures/original-road.osm`: hand-authored fictional OSM-format road,
  OpenTrace ML contributors, Apache-2.0. No OSM data was copied.
  SHA-256: `a160fadc374e2a880b53b4958bf557419fd835114da04cd61d6535b053867fda`.
- `go/testdata/conformance/v1/neural_model.json` and `ensemble_model.json`:
  original tiny mathematical fixtures, Apache-2.0; not third-party trained weights.
- `benchmarks/release_evaluation.json`: aggregate results derived from Hogue
  (2019), UCI Metro Interstate Traffic Volume, CC BY 4.0,
  https://doi.org/10.24432/C5X60B. The raw dataset is not redistributed.
- Optional RTMDet adapter: Apache-2.0 source; users must verify the provenance
  and licenses of their chosen MMDetection configuration, checkpoint, and data.
