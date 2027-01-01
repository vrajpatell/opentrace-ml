"""Real-map geospatial tools for last-mile delivery.

``fieldkit`` prepares open map data once, then answers offline. It extends
:mod:`opentrace_ml.lastmile` and keeps that package's rules: unknown is never treated
as allowed, the customer's pin is never moved, and nothing is uploaded.

Applications call :func:`run_case`; ``spec/fieldkit/v1`` describes its JSON. The
functions below it are public for Python users. See ``docs/FIELDKIT.md``.
"""

from .coverage import Coverage, coverage
from .dataset import Dataset, list_datasets, load_dataset, open_dataset, save_dataset
from .manifest import DatasetError, DatasetManifest, Source
from .pins import PinFinding, PinModel, PinReport, check_pin
from .regions import REGIONS, GeoBox, Region, region
from .routing import FastRouter, RoutingIndex, ride_and_walk
from .service import run_case
from .traces import SmoothingConfig, smooth
from .trips import ConsentError, FieldTrip, TripStore, new_trip_id

__all__ = [
    "REGIONS", "ConsentError", "Coverage", "Dataset", "DatasetError", "DatasetManifest", "FastRouter",
    "FieldTrip", "GeoBox", "PinFinding", "PinModel", "PinReport", "Region", "RoutingIndex",
    "SmoothingConfig", "Source", "TripStore", "check_pin", "coverage", "list_datasets", "load_dataset",
    "new_trip_id", "open_dataset", "region", "ride_and_walk", "run_case", "save_dataset",
    "smooth",
]
