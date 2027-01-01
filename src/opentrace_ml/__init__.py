"""OpenTrace ML public API."""

from .aggregation import (
    AggregateRoadCandidate,
    aggregate_unmatched_traces,
    dp_release_threshold,
    private_aggregate_unmatched_traces,
)
from .baselines import SeasonalNaiveForecaster
from .conformal import ConformalTrafficForecaster, conformal_quantile
from .detectors import RTMDetDetector
from .direct import DirectTrafficForecaster
from .drift import PageHinkleyDetector
from .engine import OpenTrace, PinCheck
from .ensemble import (
    HorizonEnsembleForecaster,
    ModelSelectionPath,
    inverse_mse_weights,
    optimal_model_path,
)
from .evaluation import (
    COCO_IOU_THRESHOLDS,
    AveragePrecisionReport,
    DetectionMetrics,
    IntervalMetrics,
    PerClassDetectionMetrics,
    RegressionMetrics,
    average_precision,
    bounding_box_iou,
    detection_metrics,
    evaluate_stations,
    interval_metrics,
    per_class_detection_metrics,
    precision_recall_curve,
    regression_metrics,
    rolling_backtest,
)
from .forecasting import OnlineTrafficForecaster
from .geo import detections_to_geojson, geolocate_detections, route_to_geojson
from .gpx import load_gpx_points
from .hazards import RoadHazard, cluster_detections, hazard_route_counts, hazards_to_geojson
from .hmm_matching import HMMMapMatcher, RoadEdge, RoadNetwork
from .map_matching import (
    CallableMapMatcher,
    MapMatcher,
    MapMatchObservation,
    MapMatchResult,
    MapMatchSegment,
    RawMapMatch,
)
from .models import BoundingBox, Detection, GeoDetection, GeoPoint
from .neural import NeuralTrafficForecaster
from .portable_ensemble import PortableEnsembleModel
from .portable_forecasting import PortableTrafficModel
from .portable_neural import PortableNeuralModel
from .protocols import CallableDetector, Detector, RawDetection, TrafficForecaster
from .routing import (
    DEFAULT_ROUTE_WEIGHTS,
    RouteScoreWeights,
    RouteSignals,
    fit_route_weights,
    score_route,
)
from .trace import (
    PreparedTrace,
    PreparedTraceSegments,
    TraceCleaningConfig,
    TraceCleaningReport,
    TraceSegmentationReport,
    prepare_trace,
    pseudonymize_trip_id,
)

__all__ = [
    "COCO_IOU_THRESHOLDS",
    "DEFAULT_ROUTE_WEIGHTS",
    "AggregateRoadCandidate",
    "AveragePrecisionReport",
    "BoundingBox",
    "CallableDetector",
    "CallableMapMatcher",
    "ConformalTrafficForecaster",
    "Detection",
    "DetectionMetrics",
    "Detector",
    "DirectTrafficForecaster",
    "GeoDetection",
    "GeoPoint",
    "HMMMapMatcher",
    "HorizonEnsembleForecaster",
    "IntervalMetrics",
    "MapMatchObservation",
    "MapMatchResult",
    "MapMatchSegment",
    "MapMatcher",
    "ModelSelectionPath",
    "NeuralTrafficForecaster",
    "OnlineTrafficForecaster",
    "OpenTrace",
    "PageHinkleyDetector",
    "PerClassDetectionMetrics",
    "PinCheck",
    "PortableEnsembleModel",
    "PortableNeuralModel",
    "PortableTrafficModel",
    "PreparedTrace",
    "PreparedTraceSegments",
    "RTMDetDetector",
    "RawDetection",
    "RawMapMatch",
    "RegressionMetrics",
    "RoadEdge",
    "RoadHazard",
    "RoadNetwork",
    "RouteScoreWeights",
    "RouteSignals",
    "SeasonalNaiveForecaster",
    "TraceCleaningConfig",
    "TraceCleaningReport",
    "TraceSegmentationReport",
    "TrafficForecaster",
    "aggregate_unmatched_traces",
    "average_precision",
    "bounding_box_iou",
    "cluster_detections",
    "conformal_quantile",
    "detection_metrics",
    "detections_to_geojson",
    "dp_release_threshold",
    "evaluate_stations",
    "fit_route_weights",
    "geolocate_detections",
    "hazard_route_counts",
    "hazards_to_geojson",
    "interval_metrics",
    "inverse_mse_weights",
    "load_gpx_points",
    "optimal_model_path",
    "per_class_detection_metrics",
    "precision_recall_curve",
    "prepare_trace",
    "private_aggregate_unmatched_traces",
    "pseudonymize_trip_id",
    "regression_metrics",
    "rolling_backtest",
    "route_to_geojson",
    "score_route",
]

__version__ = "0.2.0a1"
