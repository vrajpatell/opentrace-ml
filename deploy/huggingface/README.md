---
title: OpenTrace ML Last-Mile Intelligence
emoji: 🛵
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Explore synthetic delivery routes, GPS gaps and payouts
---

# OpenTrace ML • Last-Mile Intelligence

Explore a **fictional neighbourhood**, change the access scenario and compare a planned ride with simulated GPS observations. Try a blocked turn, a lift outage or a missing GPS interval. Benchmark results are synthetic. Field accuracy is unknown. This is not a navigation service.

The public demo accepts no trip files. Use only the supplied fictional address examples and test pins. The browser loads a local Leaflet map with original OpenTrace fixture geometry and illustrative land cover. No external tiles, location permissions or delivery company records are used.

The code is Apache-2.0. The image also contains a small open map of Vadodara, © OpenStreetMap contributors and Overture Maps Foundation, under ODbL 1.0 and CDLA Permissive 2.0. It is shown only when the variable `LASTMILE_BACKEND` is `fieldkit`.

[Source, deployment guide and evaluation limits](https://github.com/vrajpatell/opentrace-ml/blob/feature/huggingface-lastmile-dashboard/docs/LAST_MILE_APP.md)
