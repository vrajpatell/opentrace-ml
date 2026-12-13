"""AP metrics, hazard clustering, HMM matching, route weights, DP aggregation, CLI."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from opentrace_ml import (
    DEFAULT_ROUTE_WEIGHTS,
    BoundingBox,
    Detection,
    GeoDetection,
    GeoPoint,
    HMMMapMatcher,
    MapMatchResult,
    RoadEdge,
    RoadNetwork,
    RouteScoreWeights,
    RouteSignals,
    aggregate_unmatched_traces,
    average_precision,
    cluster_detections,
    dp_release_threshold,
    fit_route_weights,
    hazard_route_counts,
    hazards_to_geojson,
    precision_recall_curve,
    prepare_trace,
    private_aggregate_unmatched_traces,
    score_route,
)
from opentrace_ml.cli import main as cli_main
from opentrace_ml.cli import split_annotations

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "test-secret-key-with-enough-length"


def box(x, y, size=10.0):
    return BoundingBox(x, y, x + size, y + size)


def det(label, confidence, x, y, frame="f1", t=0.0):
    return Detection(label, confidence, box(x, y), t, frame)


# --- average precision ---------------------------------------------------------------


def test_average_precision_hand_example():
    truth = [det("D40", 1, 0, 0), det("D40", 1, 100, 100)]
    predictions = [
        det("D40", 0.9, 0, 0),  # TP
        det("D40", 0.8, 50, 50),  # FP
        det("D40", 0.7, 100, 100),  # TP
    ]
    report = average_precision(truth, predictions, iou_thresholds=[0.5])
    # Envelope precision is 1.0 up to recall 0.5, then 2/3 up to recall 1.0.
    expected = (51 * 1.0 + 50 * (2 / 3)) / 101
    assert report.ap_by_label["D40"][0] == pytest.approx(expected)
    curve = precision_recall_curve(truth, predictions, label="D40")
    assert curve["precision"].tolist() == pytest.approx([1.0, 0.5, 2 / 3])
    assert curve["recall"].tolist() == [0.5, 0.5, 1.0]


def test_average_precision_edge_cases_and_report():
    truth = [det("D00", 1, 0, 0), det("D10", 1, 0, 0, frame="f2")]
    perfect = [det("D00", 0.5, 0, 0)]
    report = average_precision(truth, perfect + [det("D20", 0.9, 0, 0)])
    assert report.ap_by_label["D00"] == (1.0,) * 10
    assert report.ap_by_label["D10"] == (0.0,) * 10  # ground truth but no predictions
    assert "D20" not in report.ap_by_label  # no ground truth: excluded, as in COCO
    assert report.map_at(0.5) == 0.5 and report.mean_average_precision == 0.5
    data = report.as_dict()
    assert data["map50"] == 0.5 and set(data["per_label"]) == {"D00", "D10"}
    shifted = [det("D00", 0.9, 3, 0)]  # IoU = 70/130 ~ 0.54: hit at 0.5 only
    assert average_precision(truth[:1], shifted).ap_at(0.55)["D00"] == 0.0
    assert average_precision(truth[:1], shifted).ap_at(0.5)["D00"] == 1.0
    assert average_precision(truth, perfect, confidence_threshold=0.6).ap_at(0.5)["D00"] == 0
    with pytest.raises(ValueError):
        average_precision(truth, perfect, iou_thresholds=[])


# --- hazard clustering ---------------------------------------------------------------


def geo(label, lat, lon, *, frame, t, confidence=0.8):
    return GeoDetection(det(label, confidence, 0, 0, frame=frame, t=t), lat, lon)


def test_repeated_frames_of_one_pothole_become_one_hazard():
    meter = 1 / 111_320
    sightings = [geo("D40", 22.3 + i * meter, 73.18, frame=f"f{i}", t=i) for i in range(10)]
    other_pothole = geo("D40", 22.3 + 100 * meter, 73.18, frame="f50", t=50)
    crack = geo("D00", 22.3, 73.18, frame="f0", t=0)
    hazards = cluster_detections([*sightings, other_pothole, crack], radius_m=3)
    assert [(h.label, h.detections, h.frames) for h in hazards] == [
        ("D00", 1, 1), ("D40", 10, 10), ("D40", 1, 1)
    ]
    assert hazard_route_counts(hazards) == (2, 1)
    assert hazard_route_counts(cluster_detections(sightings + [other_pothole], radius_m=3,
                                                  min_detections=2)) == (1, 0)
    assert len(cluster_detections(sightings, radius_m=3, max_gap_seconds=0.5)) == 10
    collection = hazards_to_geojson(hazards)
    assert collection["features"][1]["properties"]["detections"] == 10
    assert collection["features"][1]["geometry"]["coordinates"][0] == pytest.approx(73.18)
    with pytest.raises(ValueError):
        cluster_detections(sightings, radius_m=0)


def _brute_force_clusters(items, radius_m, max_gap_seconds=None):
    """Reference single-linkage clustering that compares every same-label pair."""
    from opentrace_ml.geo import haversine_distance_m

    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, left in enumerate(items):
        for j in range(i + 1, len(items)):
            right = items[j]
            if left.detection.label != right.detection.label:
                continue
            gap = abs(left.detection.timestamp_seconds - right.detection.timestamp_seconds)
            if max_gap_seconds is not None and gap > max_gap_seconds:
                continue
            if haversine_distance_m(
                GeoPoint(left.latitude, left.longitude, 0.0),
                GeoPoint(right.latitude, right.longitude, 0.0),
            ) <= radius_m:
                parent[find(i)] = find(j)
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item.detection.frame_id)
    return sorted(sorted(group) for group in groups.values())


def _cluster_frames(hazards_input, **kwargs):
    # Recover membership by clustering with unique frame IDs and matching counts.
    from opentrace_ml import hazards as hazards_module

    found = []
    original = hazards_module._summarize

    def capture(label, members):
        found.append(sorted(item.detection.frame_id for item in members))
        return original(label, members)

    hazards_module._summarize = capture
    try:
        cluster_detections(hazards_input, **kwargs)
    finally:
        hazards_module._summarize = original
    return sorted(found)


@pytest.mark.parametrize(
    ("lat", "lon", "spread"),
    [
        (22.3, 73.18, 0.0004),  # city block
        (0.0, 179.9998, 0.0004),  # straddles the antimeridian
        (69.6, 18.9, 0.0004),  # high latitude, wide longitude windows
        (89.99995, 0.0, 180.0),  # at the pole the grid falls back to latitude bands
    ],
)
@pytest.mark.parametrize("max_gap_seconds", [None, 3.0])
def test_grid_clustering_matches_all_pairs_reference(lat, lon, spread, max_gap_seconds):
    rng = np.random.default_rng(11)
    items = []
    for i in range(300):
        item_lon = (lon + rng.uniform(-spread, spread) + 180) % 360 - 180
        item_lat = min(90.0, lat + rng.uniform(-0.0004, 0.0004))
        label = "D40" if i % 3 else "D00"
        items.append(geo(label, item_lat, item_lon, frame=f"f{i}", t=float(rng.integers(0, 30))))
    expected = _brute_force_clusters(items, 6.0, max_gap_seconds)
    assert len(expected) < len(items)  # the data really has clusters to find
    assert _cluster_frames(items, radius_m=6.0, max_gap_seconds=max_gap_seconds) == expected


def test_detections_exactly_radius_apart_north_south_join():
    # A 1-degree latitude step is R * pi / 180 metres under the haversine radius.
    from opentrace_ml.geo import EARTH_RADIUS_M

    step = 5.0 / (EARTH_RADIUS_M * math.pi / 180) * (1 - 1e-12)
    hazards = cluster_detections(
        [geo("D40", 10.0, 20.0, frame="a", t=0), geo("D40", 10.0 + step, 20.0, frame="b", t=1)],
        radius_m=5.0,
    )
    assert [hazard.detections for hazard in hazards] == [2]


def test_east_west_road_clustering_is_not_quadratic(monkeypatch):
    from opentrace_ml import hazards as hazards_module

    calls = 0
    original = hazards_module.haversine_distance_m

    def counting(left, right):
        nonlocal calls
        calls += 1
        return original(left, right)

    monkeypatch.setattr(hazards_module, "haversine_distance_m", counting)
    # 5,000 detections 20 m apart along one parallel: no two are neighbors.
    meters_per_degree_lon = 111_195 * math.cos(math.radians(40.0))
    items = [
        geo("D40", 40.0, -74.0 + i * 20 / meters_per_degree_lon, frame=f"f{i}", t=float(i))
        for i in range(5_000)
    ]
    hazards = cluster_detections(items, radius_m=8.0)
    assert len(hazards) == 5_000
    # The old latitude-only window compared all 12,497,500 pairs.
    assert calls < 3 * len(items)


# --- HMM map matching ----------------------------------------------------------------


def grid_network(lat0=22.30, lon0=73.18, size=5, spacing=100.0):
    dlat = spacing / 111_320
    dlon = spacing / (111_320 * math.cos(math.radians(lat0)))
    node = lambda r, c: (lat0 + r * dlat, lon0 + c * dlon)
    edges = []
    for r in range(size):
        for c in range(size):
            if c < size - 1:
                edges.append(RoadEdge(f"h{r}{c}", f"n{r}{c}", f"n{r}{c + 1}",
                                      (node(r, c), node(r, c + 1))))
            if r < size - 1:
                edges.append(RoadEdge(f"v{r}{c}", f"n{r}{c}", f"n{r + 1}{c}",
                                      (node(r, c), node(r + 1, c))))
    return RoadNetwork(edges, bidirectional=True), dlat, dlon


def test_hmm_matcher_recovers_noisy_route_and_flags_off_road_points():
    network, dlat, dlon = grid_network()
    rng = np.random.default_rng(2)
    points = []
    for step in range(5, 36):  # east along row 1 from 55 m to 355 m, between intersections
        points.append(GeoPoint(22.30 + dlat + rng.normal(0, 3) / 111_320,
                               73.18 + (step + 0.5) / 10 * dlon, float(step)))
    # Mid-block, 25 m off the road, between the samples at 145 m and 155 m.
    points.insert(10, GeoPoint(22.30 + dlat + 25 / 111_320, 73.18 + 1.5 * dlon, 14.5))
    trace = prepare_trace(points, trip_id="hmm", secret_key=KEY, consent_granted=True)
    result = HMMMapMatcher(network, search_radius_m=15).match(trace)
    assert isinstance(result, MapMatchResult)
    assert result.unmatched_count == 1 and not result.observations[10].is_matched
    edges = [o.edge_id for o in result.observations if o.is_matched]
    assert edges == ["h10"] * 5 + ["h11"] * 10 + ["h12"] * 10 + ["h13"] * 6
    assert all(0 < o.confidence <= 1 for o in result.observations if o.is_matched)
    for observation in result.observations:
        if observation.is_matched:
            assert observation.matched_point.latitude == pytest.approx(22.30 + dlat, abs=1e-7)


def test_road_network_validation():
    with pytest.raises(ValueError):
        RoadEdge("e", "a", "b", ((0.0, 0.0),))
    with pytest.raises(ValueError, match="unique"):
        RoadNetwork([RoadEdge("e", "a", "b", ((0, 0), (0, 0.001)))] * 2)
    network, _, _ = grid_network(size=2)
    with pytest.raises(ValueError):
        HMMMapMatcher(network, sigma_m=0)


def test_osmnx_fixture_builds_a_matchable_network():
    ox = pytest.importorskip("osmnx")
    graph = ox.graph_from_xml(FIXTURES / "original-road.osm", bidirectional=True, simplify=False)
    network = RoadNetwork.from_osmnx(graph)
    assert len(network.edges) == graph.number_of_edges()
    u, v = next(iter(graph.edges()))
    a, b = graph.nodes[u], graph.nodes[v]
    points = [GeoPoint(a["y"] + (b["y"] - a["y"]) * f, a["x"] + (b["x"] - a["x"]) * f, i)
              for i, f in enumerate((0.2, 0.4, 0.6))]
    trace = prepare_trace(points, trip_id="osm", secret_key=KEY, consent_granted=True)
    assert HMMMapMatcher(network).match(trace).matched_count == 3


# --- route weights -------------------------------------------------------------------


SIGNALS = RouteSignals("weighted", 1100, 1000, potholes=2, other_hazards=1,
                       traffic_ratio=0.5, unmatched_ratio=0.25)


def test_route_weights_default_and_custom_match_go():
    assert score_route(SIGNALS) == score_route(SIGNALS, DEFAULT_ROUTE_WEIGHTS)
    custom = RouteScoreWeights(pothole=10, other_hazard=1, damage_cap=100, traffic=10,
                               map_uncertainty=4, detour=20, detour_cap=1)
    # Same numbers as go/routing_test.go TestScoreRouteWithWeightsMatchesDefaultsAndPython.
    assert score_route(SIGNALS, custom) == {
        "route_id": "weighted", "reliability_score": 72.0,
        "penalties": {"damage": 21.0, "traffic": 5.0, "map_uncertainty": 1.0, "detour": 1.0},
    }
    with pytest.raises(ValueError):
        RouteScoreWeights(traffic=-1)
    with pytest.raises(TypeError):
        score_route(SIGNALS, {"traffic": 1})  # type: ignore[arg-type]


def test_fit_route_weights_recovers_linear_penalties():
    truth = RouteScoreWeights(pothole=5, other_hazard=2, damage_cap=1e6, traffic=20,
                              map_uncertainty=10, detour=40, detour_cap=1e6)
    rng = np.random.default_rng(0)
    signals = [
        RouteSignals(f"r{i}", 1000 * (1 + rng.uniform(0, 0.3)), 1000,
                     potholes=int(rng.integers(0, 4)), other_hazards=int(rng.integers(0, 4)),
                     traffic_ratio=float(rng.uniform()), unmatched_ratio=float(rng.uniform(0, .5)))
        for i in range(40)
    ]
    scores = [score_route(s, truth)["reliability_score"] for s in signals]
    fitted = fit_route_weights(signals, scores, caps_from=truth)
    for name in ("pothole", "other_hazard", "traffic", "map_uncertainty", "detour"):
        assert getattr(fitted, name) == pytest.approx(getattr(truth, name), abs=0.1)
    with pytest.raises(ValueError):
        fit_route_weights(signals[:2], scores[:2])


# --- differential privacy ------------------------------------------------------------


def unmatched_result(trip, cells, grid=0.001):
    points = [GeoPoint((lat + 0.5) * grid, (lon + 0.5) * grid, float(i))
              for i, (lat, lon) in enumerate(cells)]
    from opentrace_ml.map_matching import MapMatchObservation

    observations = tuple(
        MapMatchObservation(i, p, None, 0.0, None) for i, p in enumerate(points)
    )
    pseudonym = "trip_" + format(abs(hash(trip)) % 16**64, "064x")
    return MapMatchResult(pseudonym, observations)


def test_dp_threshold_bounds_singleton_release_probability():
    for epsilon, delta, k in ((1.0, 1e-6, 5), (0.5, 1e-5, 1), (2.0, 1e-8, 3)):
        threshold = dp_release_threshold(epsilon, delta, k)
        a = math.exp(-epsilon / k)
        assert k * a ** (threshold - 1) / (1 + a) <= delta
        assert k * a ** (threshold - 2) / (1 + a) > delta or threshold == 2


def test_private_aggregation_bounds_contributions_and_adds_noise():
    crowded = [unmatched_result(f"crowd{i}", [(10, 20)]) for i in range(400)]
    loner = unmatched_result("loner", [(10 + i, 30) for i in range(50)])
    retry = unmatched_result("crowd0", [(10, 20)])  # same pseudonym counts once
    results = [*crowded, loner, retry]
    released = private_aggregate_unmatched_traces(
        results, epsilon=1.0, delta=1e-6, consent_granted=True, rng=np.random.default_rng(0)
    )
    assert [(c.cell_lat, c.cell_lon) for c in released] == [(10, 20)]
    candidate = released[0]
    assert candidate.noisy and candidate.minimum_contributors == dp_release_threshold(1, 1e-6, 5)
    assert abs(candidate.contributors - 400) < 60
    from dataclasses import replace

    properties = replace(candidate, human_reviewed=True).to_geojson()["properties"]
    assert properties["noisy_count"] is True and properties["dp_epsilon"] == 1.0
    again = private_aggregate_unmatched_traces(
        results, epsilon=1.0, consent_granted=True, rng=np.random.default_rng(0)
    )
    assert again == released
    with pytest.raises(PermissionError):
        private_aggregate_unmatched_traces(results, epsilon=1.0, consent_granted=False)
    with pytest.raises(ValueError):
        private_aggregate_unmatched_traces(results, epsilon=0, consent_granted=True)
    # The non-private API still exposes exact counts above its threshold.
    assert aggregate_unmatched_traces(results, consent_granted=True)[0].contributors == 400


def test_discrete_laplace_noise_has_expected_spread():
    rng = np.random.default_rng(1)
    a = math.exp(-1.0)
    noise = rng.geometric(1 - a, 200_000) - rng.geometric(1 - a, 200_000)
    assert np.mean(noise == 0) == pytest.approx((1 - a) / (1 + a), abs=0.01)
    assert np.var(noise) == pytest.approx(2 * a / (1 - a) ** 2, rel=0.05)


# --- CLI and XML safety --------------------------------------------------------------


def test_rdd_split_is_stable_and_cli_evaluates_predictions(tmp_path, capsys):
    root = tmp_path / "train"
    for country in ("India", "Japan"):
        (root / country).mkdir(parents=True)
        for i in range(20):
            text = (FIXTURES / "rdd_sample.xml").read_text().replace(
                "India_000001.jpg", f"{country}_{i:06d}.jpg"
            )
            (root / country / f"{country}_{i:06d}.xml").write_text(text)
    first = split_annotations(root, validation_fraction=0.25, seed=7)
    assert first == split_annotations(root, validation_fraction=0.25, seed=7)
    assert len(first["train"]) + len(first["validation"]) == 40
    assert set(first["counts"]) == {"India", "Japan"}
    split_path = tmp_path / "split.json"
    cli_main(["rdd2022-split", "--root", str(root), "--seed", "7",
              "--validation-fraction", "0.25", "--output", str(split_path)])
    validation = json.loads(split_path.read_text())["validation"]
    predictions = [
        {"frame_id": Path(name).stem + ".jpg", "label": "D40", "confidence": 0.9,
         "bbox": [100, 200, 250, 360]}
        for name in validation
    ]
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(json.dumps(predictions))
    cli_main(["evaluate-detections", "--annotations", str(root), "--predictions",
              str(predictions_path), "--split", str(split_path)])
    report = json.loads(capsys.readouterr().out)
    assert report["ground_truth_boxes"] == len(validation)
    assert report["average_precision"]["map50"] == 1.0
    assert report["operating_point"]["per_label"]["D40"]["recall"] == 1.0
    # Predictions for training images are ignored and counted, not scored.
    train_prediction = {"frame_id": Path(first["train"][0]).stem + ".jpg", "label": "D40",
                        "confidence": 0.9, "bbox": [0, 0, 10, 10]}
    predictions_path.write_text(json.dumps([*predictions, train_prediction]))
    cli_main(["evaluate-detections", "--annotations", str(root), "--predictions",
              str(predictions_path), "--split", str(split_path)])
    report = json.loads(capsys.readouterr().out)
    assert report["average_precision"]["map50"] == 1.0
    assert report["predictions_for_unknown_frames"] == 1
    assert report["ignored_predicted_boxes"] == 1
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}')
    with pytest.raises(SystemExit) as exit_info:
        cli_main(["evaluate-detections", "--annotations", str(root), "--predictions", str(bad)])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("filename_element", [True, False])
def test_predictions_on_negative_images_count_as_false_positives(
    tmp_path, capsys, filename_element
):
    root = tmp_path / "annotations"
    root.mkdir()
    (root / "positive.xml").write_text(
        (FIXTURES / "rdd_sample.xml").read_text().replace("India_000001.jpg", "positive.jpg")
    )
    # An image with no road damage: no <object> elements, optionally no <filename>.
    filename = "<filename>negative.jpg</filename>" if filename_element else ""
    (root / "negative.xml").write_text(f"<annotation>{filename}</annotation>")
    hit = {"label": "D40", "confidence": 0.9, "bbox": [100, 200, 250, 360]}
    predictions_path = tmp_path / "predictions.json"
    # predict-detections writes image.name, extension included.
    predictions_path.write_text(json.dumps([
        {**hit, "frame_id": "positive.jpg"},
        {**hit, "frame_id": "negative.jpg", "confidence": 0.95},
    ]))
    cli_main(["evaluate-detections", "--annotations", str(root), "--predictions",
              str(predictions_path), "--confidence", "0.5"])
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 2
    assert report["predicted_boxes"] == 2
    assert report["ignored_predicted_boxes"] == 0
    d40 = report["operating_point"]["per_label"]["D40"]
    assert d40["precision"] == pytest.approx(0.5)
    assert d40["recall"] == 1.0
    # The false positive outranks the true positive, so AP@0.5 drops to 0.5.
    assert report["average_precision"]["map50"] == pytest.approx(0.5, abs=0.01)


def test_frame_key_joins_annotation_and_prediction_names():
    from opentrace_ml.cli import frame_key
    from opentrace_ml.vision import read_pascal_voc

    assert frame_key("Japan_000042.jpg") == frame_key("Japan_000042") == "Japan_000042"
    assert frame_key("images/Japan_000042.JPG") == "Japan_000042"
    assert frame_key("trip.000123") == "trip.000123"  # not an image suffix
    assert read_pascal_voc(FIXTURES / "rdd_sample.xml")[0] == "India_000001.jpg"


@pytest.mark.parametrize("suffix", ["gpx", "xml"])
def test_xml_entity_expansion_is_rejected(tmp_path, suffix):
    from opentrace_ml import load_gpx_points
    from opentrace_ml.vision import parse_pascal_voc

    bomb = ('<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaaaaaa">'
            '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]><r>&b;</r>')
    path = tmp_path / f"bomb.{suffix}"
    path.write_text(bomb)
    loader = load_gpx_points if suffix == "gpx" else parse_pascal_voc
    with pytest.raises(ValueError, match="forbidden"):
        loader(path)


def test_single_version_source_matches_metadata_and_citation():
    import importlib.metadata
    import subprocess
    import sys

    import opentrace_ml

    root = Path(__file__).parents[1]
    printed = subprocess.check_output(
        [sys.executable, str(root / "scripts/project_version.py")], text=True
    ).strip()
    assert printed == opentrace_ml.__version__ == importlib.metadata.version("opentrace-ml")
    assert f"version: {printed}" in (root / "CITATION.cff").read_text()
