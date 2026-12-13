"""Reproducible evaluation helpers for detection and traffic baselines."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ._temporal import positive_frequency, positive_integer, validated_traffic_frame
from .models import BoundingBox, Detection
from .protocols import TrafficForecaster


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Common point-forecast metrics."""

    mae: float
    rmse: float
    mape_percent: float
    samples: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    """Single-threshold object-detection metrics."""

    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True, eq=False)
class PerClassDetectionMetrics(Mapping[str, DetectionMetrics]):
    """Deterministic per-label detection metrics at one evaluation threshold.

    ``metrics_by_label`` includes labels present in ground truth and labels with
    at least one prediction at or above the configured confidence threshold.
    Standard mapping operations such as iteration and ``items()`` are supported.
    Call :meth:`as_dict` to create a JSON-serializable report.
    """

    metrics_by_label: dict[str, DetectionMetrics]

    def __getitem__(self, label: str) -> DetectionMetrics:
        """Return metrics for one detection label."""

        return self.metrics_by_label[label]

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.metrics_by_label))

    def __len__(self) -> int:
        return len(self.metrics_by_label)

    def as_dict(self) -> dict[str, dict[str, float | int]]:
        """Return an ordered, JSON-serializable per-label report."""

        return {
            label: metrics.as_dict()
            for label, metrics in sorted(self.metrics_by_label.items())
        }


def regression_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    mape_epsilon: float = 1.0,
) -> RegressionMetrics:
    """Calculate MAE, RMSE, and a zero-safe MAPE percentage."""

    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("actual and predicted must be one-dimensional")
    if len(actual_values) == 0:
        raise ValueError("At least one sample is required")
    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted must contain the same number of samples")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("actual and predicted must contain only finite values")
    if not math.isfinite(mape_epsilon) or mape_epsilon <= 0:
        raise ValueError("mape_epsilon must be positive and finite")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        errors = np.abs(predicted_values - actual_values)
        denominator = np.maximum(np.abs(actual_values), mape_epsilon)
        maximum = float(np.max(errors))
        mae = float(np.sum(errors / len(errors)))
        rmse = maximum * float(np.sqrt(np.mean((errors / maximum) ** 2))) if maximum else 0.0
        mape = float(np.mean(errors / denominator) * 100)
    if not all(math.isfinite(value) for value in (mae, rmse, mape)):
        raise ValueError("Regression metrics exceed the supported numeric range")
    return RegressionMetrics(
        mae=mae,
        rmse=rmse,
        mape_percent=mape,
        samples=len(actual_values),
    )


def bounding_box_iou(left: BoundingBox, right: BoundingBox) -> float:
    """Calculate intersection-over-union for two pixel-space boxes."""

    intersection_width = max(0.0, min(left.xmax, right.xmax) - max(left.xmin, right.xmin))
    intersection_height = max(0.0, min(left.ymax, right.ymax) - max(left.ymin, right.ymin))
    intersection = intersection_width * intersection_height
    left_area = (left.xmax - left.xmin) * (left.ymax - left.ymin)
    right_area = (right.xmax - right.xmin) * (right.ymax - right.ymin)
    union = left_area + right_area - intersection
    if not all(math.isfinite(v) for v in (intersection, left_area, right_area, union)):
        raise ValueError("Bounding box area exceeds the supported numeric range")
    return intersection / union if union > 0 else 0.0


def detection_metrics(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    *,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.0,
) -> DetectionMetrics:
    """Greedily match predictions by label, frame, and IoU at one threshold."""

    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")

    candidates = sorted(
        (item for item in predictions if item.confidence >= confidence_threshold),
        key=lambda item: item.confidence,
        reverse=True,
    )
    matched_ground_truth: set[int] = set()
    true_positives = 0

    for prediction in candidates:
        possible_matches: list[tuple[float, int]] = []
        for index, expected in enumerate(ground_truth):
            if index in matched_ground_truth or prediction.label != expected.label:
                continue
            has_frame = prediction.frame_id is not None or expected.frame_id is not None
            if has_frame and prediction.frame_id != expected.frame_id:
                continue
            iou = bounding_box_iou(prediction.bbox, expected.bbox)
            if iou >= iou_threshold:
                possible_matches.append((iou, index))
        if possible_matches:
            _, best_index = max(possible_matches)
            matched_ground_truth.add(best_index)
            true_positives += 1

    false_positives = len(candidates) - true_positives
    false_negatives = len(ground_truth) - true_positives
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return DetectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def per_class_detection_metrics(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    *,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.0,
) -> PerClassDetectionMetrics:
    """Report label-specific metrics using the same frame- and IoU-aware matching.

    Predictions below ``confidence_threshold`` do not introduce a prediction-only
    label. Labels present in ground truth are always reported, including when the
    model makes no prediction for them.
    """

    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")

    labels = sorted(
        {item.label for item in ground_truth}
        | {item.label for item in predictions if item.confidence >= confidence_threshold}
    )
    return PerClassDetectionMetrics(
        metrics_by_label={
            label: detection_metrics(
                [item for item in ground_truth if item.label == label],
                [item for item in predictions if item.label == label],
                iou_threshold=iou_threshold,
                confidence_threshold=confidence_threshold,
            )
            for label in labels
        }
    )


def rolling_backtest(
    frame: pd.DataFrame,
    *,
    forecaster_factory: Callable[[], TrafficForecaster],
    initial_window: int,
    horizon: int,
    step: int | None = None,
    frequency: str = "h",
    timestamp_column: str = "date_time",
    target_column: str = "traffic_volume",
) -> pd.DataFrame:
    """Evaluate fresh models on strictly later, timestamp-aligned observations.

    Inputs are sorted but must have unique, non-missing timestamps on the exact
    ``frequency`` grid and finite non-negative targets. Gaps and duplicates must
    be resolved explicitly by the caller. Forecasts must include ``timestamp``
    and ``predicted_traffic_volume`` columns covering exactly the test timestamps;
    their row order is irrelevant. The factory must return a fresh model per fold.
    """

    positive_integer(initial_window, "initial_window", minimum=2)
    positive_integer(horizon, "horizon")
    step = horizon if step is None else step
    positive_integer(step, "step")
    offset = positive_frequency(frequency)
    ordered = validated_traffic_frame(frame, timestamp_column, target_column)
    if initial_window + horizon > len(ordered):
        raise ValueError("The frame is too short for the requested initial window and horizon")
    timestamps = pd.DatetimeIndex(ordered[timestamp_column])
    expected = pd.date_range(timestamps[0], periods=len(timestamps), freq=offset)
    if not timestamps.equals(expected):
        raise ValueError("Timestamps must form an uninterrupted grid at the requested frequency")

    folds: list[pd.DataFrame] = []
    final_split = len(ordered) - horizon
    split_points = range(initial_window, final_split + 1, step)
    for fold_number, split in enumerate(split_points, start=1):
        train = ordered.iloc[:split]
        test = ordered.iloc[split : split + horizon]
        model = forecaster_factory().fit_frame(
            train.copy(),
            timestamp_column=timestamp_column,
            target_column=target_column,
        )
        forecast = model.forecast(
            test.iloc[0][timestamp_column],
            periods=len(test),
            frequency=frequency,
        )
        forecast = validated_traffic_frame(forecast, "timestamp", "predicted_traffic_volume")
        test_timestamps = pd.DatetimeIndex(test[timestamp_column])
        if not pd.DatetimeIndex(forecast["timestamp"]).equals(test_timestamps):
            raise ValueError("Forecast timestamps must match the test window exactly")
        aligned = forecast.set_index("timestamp").reindex(test_timestamps)
        folds.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "timestamp": test[timestamp_column].to_numpy(),
                    "actual": test[target_column].astype(float).to_numpy(),
                    "predicted": aligned["predicted_traffic_volume"].to_numpy(),
                }
            )
        )
    return pd.concat(folds, ignore_index=True)


@dataclass(frozen=True, slots=True)
class IntervalMetrics:
    """Empirical quality of prediction intervals at a nominal coverage."""

    coverage: float
    nominal_coverage: float
    mean_width: float
    interval_score: float
    samples: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def interval_metrics(
    actual: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    nominal_coverage: float,
) -> IntervalMetrics:
    """Report empirical coverage, mean width, and the Winkler interval score.

    The interval score (Gneiting and Raftery, 2007) is the width plus
    ``2 / alpha`` times each miss distance, with ``alpha = 1 - nominal_coverage``.
    Lower is better; it rewards narrow intervals only when they still cover.
    """

    values = [np.asarray(item, dtype=float) for item in (actual, lower, upper)]
    if any(item.ndim != 1 for item in values) or len({item.shape for item in values}) != 1:
        raise ValueError("actual, lower, and upper must be one-dimensional and equally long")
    if values[0].size == 0:
        raise ValueError("At least one sample is required")
    if not all(np.isfinite(item).all() for item in values):
        raise ValueError("Interval inputs must be finite")
    y, low, high = values
    if (low > high).any():
        raise ValueError("Lower bounds cannot exceed upper bounds")
    if not 0 < nominal_coverage < 1:
        raise ValueError("nominal_coverage must be between 0 and 1")
    alpha = 1 - nominal_coverage
    width = high - low
    score = width + (2 / alpha) * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
    return IntervalMetrics(
        coverage=float(np.mean((y >= low) & (y <= high))),
        nominal_coverage=float(nominal_coverage),
        mean_width=float(width.mean()),
        interval_score=float(score.mean()),
        samples=int(y.size),
    )


COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def _match_label(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    iou_thresholds: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return prediction scores and a (threshold, prediction) true-positive matrix.

    Matching follows COCO: within each frame, predictions are visited by
    descending confidence and claim the unmatched ground-truth box with the
    highest IoU at or above the threshold.
    """

    frames: dict[str | None, tuple[list[Detection], list[Detection]]] = {}
    for item in ground_truth:
        frames.setdefault(item.frame_id, ([], []))[0].append(item)
    for item in predictions:
        frames.setdefault(item.frame_id, ([], []))[1].append(item)
    scores: list[float] = []
    hits: list[np.ndarray] = []
    # Like COCO, break score ties by image ID, then stable detection order.
    # Building the order from ground truth would favor positive images.
    for frame_id in sorted(frames, key=lambda key: (key is not None, key or "")):
        truths, guesses = frames[frame_id]
        ranked = sorted(range(len(guesses)), key=lambda i: -guesses[i].confidence)
        guesses = [guesses[i] for i in ranked]
        overlap = np.asarray(
            [[bounding_box_iou(g.bbox, t.bbox) for t in truths] for g in guesses],
            dtype=float,
        ).reshape(len(guesses), len(truths))
        frame_hits = np.zeros((len(iou_thresholds), len(guesses)), dtype=bool)
        for row, threshold in enumerate(iou_thresholds):
            taken = np.zeros(len(truths), dtype=bool)
            for index in range(len(guesses)):
                candidates = np.where(~taken & (overlap[index] >= threshold))[0]
                if candidates.size:
                    best = candidates[np.argmax(overlap[index, candidates])]
                    taken[best] = True
                    frame_hits[row, index] = True
        scores.extend(g.confidence for g in guesses)
        hits.append(frame_hits)
    if not scores:
        return np.zeros(0), np.zeros((len(iou_thresholds), 0), dtype=bool)
    score_array = np.asarray(scores, dtype=float)
    order = np.argsort(-score_array, kind="mergesort")
    return score_array[order], np.concatenate(hits, axis=1)[:, order]


def _curve(hits: np.ndarray, positives: int) -> tuple[np.ndarray, np.ndarray]:
    true_positive = np.cumsum(hits)
    false_positive = np.cumsum(~hits)
    recall = true_positive / positives
    precision = true_positive / np.maximum(true_positive + false_positive, np.finfo(float).eps)
    return precision, recall


def _interpolated_ap(precision: np.ndarray, recall: np.ndarray) -> float:
    """COCO 101-point interpolated average precision."""
    if precision.size == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recall, points, side="left")
    sampled = np.where(indices < envelope.size, envelope[np.minimum(indices, envelope.size - 1)], 0)
    return float(sampled.mean())


def _validate_ap_inputs(iou_thresholds: Sequence[float], confidence_threshold: float) -> None:
    if not iou_thresholds or any(not 0 < float(t) <= 1 for t in iou_thresholds):
        raise ValueError("iou_thresholds must be non-empty values in (0, 1]")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")


def precision_recall_curve(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    *,
    label: str,
    iou_threshold: float = 0.5,
) -> pd.DataFrame:
    """Return precision and recall at each distinct confidence for one label.

    Columns are ``confidence``, ``precision``, and ``recall``. Each row describes
    the operating point that keeps every prediction at or above that confidence.
    """

    _validate_ap_inputs([iou_threshold], 0.0)
    truths = [item for item in ground_truth if item.label == label]
    guesses = [item for item in predictions if item.label == label]
    scores, hits = _match_label(truths, guesses, [iou_threshold])
    if not truths:
        raise ValueError(f"No ground-truth boxes have label {label!r}")
    precision, recall = _curve(hits[0], len(truths))
    curve = pd.DataFrame({"confidence": scores, "precision": precision, "recall": recall})
    return curve.drop_duplicates("confidence", keep="last").reset_index(drop=True)


@dataclass(frozen=True, slots=True)
class AveragePrecisionReport:
    """COCO-style average precision per label and IoU threshold.

    ``ap_by_label[label][i]`` is AP at ``iou_thresholds[i]``. Labels with no
    ground truth are excluded from means, as in COCO; labels with ground truth
    but no predictions score zero.
    """

    iou_thresholds: tuple[float, ...]
    ap_by_label: dict[str, tuple[float, ...]]

    def _mean(self, column: int | None) -> float:
        if not self.ap_by_label:
            return 0.0
        rows = np.asarray(list(self.ap_by_label.values()))
        return float(rows.mean() if column is None else rows[:, column].mean())

    def ap_at(self, iou_threshold: float) -> dict[str, float]:
        """AP for every label at one of the evaluated IoU thresholds."""
        column = self.iou_thresholds.index(iou_threshold)
        return {label: values[column] for label, values in sorted(self.ap_by_label.items())}

    def map_at(self, iou_threshold: float) -> float:
        """Mean AP across labels at one evaluated IoU threshold (e.g. mAP@0.5)."""
        return self._mean(self.iou_thresholds.index(iou_threshold))

    @property
    def mean_average_precision(self) -> float:
        """Mean over labels and all thresholds (COCO's AP@[.5:.95] by default)."""
        return self._mean(None)

    def as_dict(self) -> dict[str, object]:
        report: dict[str, object] = {
            "iou_thresholds": list(self.iou_thresholds),
            "mean_average_precision": self.mean_average_precision,
            "per_label": {
                label: dict(zip((f"{t:.2f}" for t in self.iou_thresholds), values))
                for label, values in sorted(self.ap_by_label.items())
            },
        }
        if 0.5 in self.iou_thresholds:
            report["map50"] = self.map_at(0.5)
        return report


def average_precision(
    ground_truth: Sequence[Detection],
    predictions: Sequence[Detection],
    *,
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    confidence_threshold: float = 0.0,
) -> AveragePrecisionReport:
    """Compute COCO-style 101-point interpolated AP per label and IoU threshold.

    The defaults reproduce COCO's AP@[.5:.95] for the "all areas" range without a
    per-image detection limit. Equal scores use lexicographic frame ID order
    (None first), then input order within a frame. Zero-pad numeric frame IDs
    for parity with numeric sorting. ``report.map_at(0.5)`` gives mAP@0.5 (PASCAL-style
    threshold, COCO interpolation), comparable with RDD2022 papers that report
    COCO metrics.
    """

    thresholds = tuple(float(t) for t in iou_thresholds)
    _validate_ap_inputs(thresholds, confidence_threshold)
    kept = [item for item in predictions if item.confidence >= confidence_threshold]
    report: dict[str, tuple[float, ...]] = {}
    for label in sorted({item.label for item in ground_truth}):
        truths = [item for item in ground_truth if item.label == label]
        _, hits = _match_label(truths, [item for item in kept if item.label == label], thresholds)
        report[label] = tuple(
            _interpolated_ap(*_curve(row, len(truths))) for row in hits
        )
    return AveragePrecisionReport(thresholds, report)


def evaluate_stations(
    frames: Mapping[str, pd.DataFrame],
    candidates: Mapping[str, Callable[[], TrafficForecaster]],
    *,
    initial_window: int,
    horizon: int,
    step: int | None = None,
    frequency: str = "h",
    timestamp_column: str = "date_time",
    target_column: str = "traffic_volume",
) -> pd.DataFrame:
    """Backtest every candidate on every station with identical folds.

    Returns one row per (station, model) with MAE, RMSE, MAPE, sample count, and
    the model's MAE rank at that station (1 is best). A model that wins on one
    road but not others does not generalize; summarize with
    ``result.groupby("model")[["mae", "rank"]].mean()``. Failures are raised with
    the station and model name rather than silently skipped.
    """

    if not frames or not candidates:
        raise ValueError("frames and candidates must be non-empty mappings")
    rows: list[dict[str, object]] = []
    for station, frame in frames.items():
        for model, factory in candidates.items():
            try:
                folds = rolling_backtest(
                    frame,
                    forecaster_factory=factory,
                    initial_window=initial_window,
                    horizon=horizon,
                    step=step,
                    frequency=frequency,
                    timestamp_column=timestamp_column,
                    target_column=target_column,
                )
            except Exception as error:
                raise RuntimeError(f"{model!r} failed on station {station!r}: {error}") from error
            metrics = regression_metrics(
                folds["actual"].to_numpy().tolist(), folds["predicted"].to_numpy().tolist()
            )
            rows.append({"station": str(station), "model": str(model), **metrics.as_dict()})
    result = pd.DataFrame(rows)
    result["rank"] = result.groupby("station")["mae"].rank(method="min").astype(int)
    return result
