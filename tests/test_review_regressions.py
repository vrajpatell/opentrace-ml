"""Regression tests for forecasting, privacy, detection and spatial correctness."""

import json

import numpy as np
import pandas as pd
import pytest

import opentrace_ml as ot
from opentrace_ml.cli import evaluation_report
from opentrace_ml.geo import haversine_distance_m


@pytest.fixture
def traffic():
    return pd.DataFrame(
        {
            "date_time": pd.date_range("2025-01-01", periods=48, freq="h"),
            "traffic_volume": np.arange(48.0) ** 2,
        }
    )


def box(frame):
    return ot.Detection("D40", 0.8, ot.BoundingBox(0, 0, 10, 10), 0, frame)


def test_unsupported_privacy_budget_fails_closed():
    # At epsilon/k=40, 1-exp(-epsilon/k) rounds to 1 in binary64.
    # Reject this range before looking at any private records.
    with pytest.raises(ValueError):
        ot.private_aggregate_unmatched_traces(
            [], epsilon=40.0, max_cells_per_trip=1, consent_granted=True
        )


@pytest.mark.parametrize("start,freq", [("2025-02-01", "h"), ("2025-01-03", "D")])
def test_conformal_requires_the_calibrated_horizon(traffic, start, freq):
    model = ot.ConformalTrafficForecaster(
        lambda: ot.OnlineTrafficForecaster(lags=2), horizon=2
    ).fit_frame(traffic)
    with pytest.raises(ValueError):
        model.forecast(start, periods=2, frequency=freq)


class ReversedSeasonal(ot.SeasonalNaiveForecaster):
    def forecast(self, *args, **kwargs):
        # A timestamped forecast in reverse row order is valid in rolling_backtest.
        return super().forecast(*args, **kwargs).iloc[::-1]


def test_interval_radii_follow_timestamps(traffic):
    model = ot.ConformalTrafficForecaster(
        lambda: ReversedSeasonal(season_length=1), horizon=2
    ).fit_frame(traffic)
    result = model.forecast("2025-01-03", periods=2).sort_values("timestamp")
    radii = result.upper_traffic_volume - result.predicted_traffic_volume
    np.testing.assert_allclose(radii, model.calibration_report["lead_radius"])


@pytest.mark.parametrize("coverage", [0.0, -0.2, 1.0])
def test_public_quantile_rejects_bad_coverage(coverage):
    with pytest.raises(ValueError):
        ot.conformal_quantile(np.arange(1.0, 5.0), coverage)


def test_ap_ties_use_frame_order_independent_of_ground_truth():
    # pycocotools 2.0.11 gives 0.5 for image IDs 1 and 2, one truth on
    # image 2, and one equally scored prediction on each image.
    negative, positive = box("001.jpg"), box("002.jpg")
    report = ot.average_precision([positive], [negative, positive])
    assert report.map_at(0.5) == pytest.approx(0.5)


def test_equal_scores_have_one_attainable_operating_point():
    negative, positive = box("001.jpg"), box("002.jpg")
    curve = ot.precision_recall_curve([positive], [negative, positive], label="D40")
    assert curve.to_dict("records") == [{"confidence": 0.8, "precision": 0.5, "recall": 1.0}]


def test_distinct_relative_paths_do_not_score_as_the_same_frame():
    report = evaluation_report(
        [box("validation/x.jpg")],
        [box("train/x.jpg")],
        iou_threshold=0.5,
        confidence_threshold=0.0,
    )
    assert report["average_precision"]["map50"] == 0.0


def test_hazard_location_near_antimeridian():
    items = [ot.GeoDetection(box("a"), 0, 179.99998), ot.GeoDetection(box("b"), 0, -179.99998)]
    (hazard,) = ot.cluster_detections(items)
    assert abs(hazard.longitude) == pytest.approx(180, abs=1e-6)


@pytest.mark.parametrize(
    "edge_coords,point,radius",
    [
        (((0, 179.99998), (0, 179.99999)), ot.GeoPoint(0, -179.99999, 0), 50),
        (((0.002, 0), (0.002, 0.001)), ot.GeoPoint(-0.0000001, 0, 0), 222.5),
    ],
)
def test_nearby_edge_survives_grid_filtering(edge_coords, point, radius):
    edge = ot.RoadEdge("e", "a", "b", edge_coords)
    assert min(haversine_distance_m(point, ot.GeoPoint(*p, 0)) for p in edge_coords) < radius
    assert ot.RoadNetwork([edge]).candidates(point, radius, 8)


def test_blend_uses_fitted_candidate_order(traffic):
    model = ot.HorizonEnsembleForecaster(
        {
            "a": lambda: ot.SeasonalNaiveForecaster(season_length=1),
            "b": lambda: ot.SeasonalNaiveForecaster(season_length=10),
        },
        horizon=2,
        validation_folds=4,
        combination="blend",
    ).fit_frame(traffic)
    expected = model.forecast("2025-01-03", periods=2)
    model.candidates["a"] = model.candidates.pop("a")
    pd.testing.assert_frame_equal(model.forecast("2025-01-03", periods=2), expected)


def test_small_finite_mse_weights():
    weights = ot.inverse_mse_weights(np.array([[1e-310, 2e-310]]))
    np.testing.assert_allclose(weights, [[2 / 3, 1 / 3]])


def test_datetime_index_is_an_iterable_of_holidays():
    holidays = pd.date_range("2025-01-01", periods=2)
    model = ot.DirectTrafficForecaster(holidays=holidays)
    assert model.holidays == frozenset(holidays.date)


def test_privacy_checks_precede_consuming_records():
    def private_input():
        raise AssertionError("Unexpected record access")
        yield

    for epsilon in (1e-18, 40.0, 1000.0):
        with pytest.raises(ValueError, match="noise range"):
            ot.private_aggregate_unmatched_traces(
                private_input(), consent_granted=True, epsilon=epsilon, max_cells_per_trip=1
            )
        with pytest.raises(ValueError, match="noise range"):
            ot.dp_release_threshold(epsilon, 1e-6, 1)
    assert ot.dp_release_threshold(1.0, 1e-6, 5) == 76
    assert ot.dp_release_threshold(1, 5e-324, 5) > 3000


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "shifted", "nonfinite"])
def test_interval_rejects_invalid_inference_grid(traffic, fault):
    class InvalidForecast(ot.SeasonalNaiveForecaster):
        def forecast(self, *args, **kwargs):
            result = super().forecast(*args, **kwargs)
            if result.timestamp.iloc[0] < pd.Timestamp("2025-01-03"):
                return result  # Calibration is valid.
            if fault == "missing":
                return result.iloc[:1]
            if fault == "extra":
                extra = result.iloc[-1:].copy()
                extra["timestamp"] += pd.Timedelta(hours=1)
                return pd.concat([result, extra])
            if fault == "duplicate":
                result.loc[1, "timestamp"] = result.timestamp.iloc[0]
            if fault == "shifted":
                result["timestamp"] += pd.Timedelta(hours=1)
            if fault == "nonfinite":
                result.loc[0, "predicted_traffic_volume"] = np.inf
            return result

    model = ot.ConformalTrafficForecaster(lambda: InvalidForecast(1), horizon=2).fit_frame(traffic)
    with pytest.raises(ValueError):
        model.forecast("2025-01-03", periods=2)


def test_ap_ties_are_independent_of_prediction_and_truth_frame_insertion_order():
    negative, positive = box("001.jpg"), box("002.jpg")
    assert ot.average_precision([positive], [positive, negative]).map_at(0.5) == 0.5
    assert ot.precision_recall_curve([positive], [], label="D40").empty


def test_split_cli_disambiguates_reused_image_names(tmp_path, monkeypatch, capsys):
    from opentrace_ml.cli import main
    from opentrace_ml.detectors import RTMDetDetector

    class Detector:
        def predict(self, image, *, frame_id):
            return [box(frame_id)] if "train" in image.relative_to(tmp_path).parts else []

    monkeypatch.setattr(RTMDetDetector, "from_config", lambda *a, **kw: Detector())
    split = {}
    for subset in ("train", "validation"):
        ann = tmp_path / subset / "annotations/xmls/x.xml"
        image = tmp_path / subset / "images/x.jpg"
        image.parent.mkdir(parents=True)
        image.touch()
        ann.parent.mkdir(parents=True)
        ann.write_text(
            "<annotation><filename>x.jpg</filename><object><name>D40</name><bndbox>"
            "<xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax>"
            "</bndbox></object></annotation>"
        )
        split[subset] = [ann.relative_to(tmp_path).as_posix()]
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps(split))
    predictions = tmp_path / "predictions.json"
    main(
        [
            "predict-detections",
            "--images",
            str(tmp_path),
            "--config",
            "stub",
            "--checkpoint",
            "stub",
            "--output",
            str(predictions),
        ]
    )
    records = json.loads(predictions.read_text())
    assert records[0]["frame_id"] == "train/images/x.jpg"
    evaluate = [
        "evaluate-detections",
        "--annotations",
        str(tmp_path),
        "--predictions",
        str(predictions),
        "--split",
        str(manifest),
    ]
    main(evaluate)
    report = json.loads(capsys.readouterr().out)
    assert report["ignored_predicted_boxes"] == 1
    assert report["average_precision"]["map50"] == 0.0
    main([*evaluate, "--subset", "train"])
    assert json.loads(capsys.readouterr().out)["average_precision"]["map50"] == 1.0
    records[0]["frame_id"] = "x.jpg"
    predictions.write_text(json.dumps(records))
    with pytest.raises(SystemExit):
        main(evaluate)
    assert "Ambiguous frame" in capsys.readouterr().err


def test_dateline_segment_projection_on_indexed_network():
    crossing = ot.RoadEdge("cross", "a", "b", ((0, 179.999), (0, -179.999)))
    # Populate enough unrelated cells for the grid path to be cheaper than a scan.
    other = ot.RoadEdge("other", "c", "d", ((5, 2), (5, 2.2)))
    network = ot.RoadNetwork([crossing, other])
    for longitude in (179.9998, -179.9998):
        (candidate,) = network.candidates(ot.GeoPoint(0, longitude, 0), 50, 8)
        assert candidate.longitude == pytest.approx(longitude, abs=1e-8)
        assert candidate.distance_m == pytest.approx(0, abs=1e-6)
    assert network.candidates(ot.GeoPoint(0, 0, 0), 50, 8) == []


def test_sensor_index_rejects_row_numbers_and_missing_times():
    from opentrace_ml.datasets import wide_sensor_frames

    frame = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="datetime index"):
        wide_sensor_frames(frame)
    frame["time"] = ["2025-01-01", None]
    with pytest.raises(ValueError, match="missing"):
        wide_sensor_frames(frame, timestamp_column="time")
    frame["time"] = ["2025-01-01", "2025-01-02"]
    assert len(wide_sensor_frames(frame, timestamp_column="time")["a"]) == 2


def test_benchmark_intervals_use_only_completed_folds(monkeypatch):
    import runpy
    from pathlib import Path

    benchmark = runpy.run_path(
        str(Path(__file__).parents[1] / "examples/benchmark_traffic_models.py")
    )
    interval_check = benchmark["interval_check"]
    # Ten calibration windows, then two held-out windows. The first held-out
    # outlier must miss its own interval but widen the following interval.
    errors = [1.0, 2.0] * 10 + [100.0, 2.0, 50.0, 2.0]

    def folds(frame, **kwargs):
        assert kwargs["initial_window"] == 30
        return pd.DataFrame({"actual": np.array(errors) + 200, "predicted": 200.0})

    monkeypatch.setitem(interval_check.__globals__, "rolling_backtest", folds)
    result = interval_check(
        pd.DataFrame(), initial_window=50, horizon=2, seed=1, holidays=frozenset()
    )
    assert result["samples"] == 4
    assert result["coverage"] == 0.75
    assert result["by_lead"]["1"]["coverage"] == 0.5
    assert result["by_lead"]["2"]["coverage"] == 1.0
