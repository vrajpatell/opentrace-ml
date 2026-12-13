"""Conformal intervals, direct multi-horizon models, early stopping, blending, drift."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from opentrace_ml import (
    ConformalTrafficForecaster,
    DirectTrafficForecaster,
    HorizonEnsembleForecaster,
    NeuralTrafficForecaster,
    OnlineTrafficForecaster,
    PageHinkleyDetector,
    SeasonalNaiveForecaster,
    TrafficForecaster,
    conformal_quantile,
    interval_metrics,
    inverse_mse_weights,
    rolling_backtest,
)


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


def series(samples=24 * 21, *, seed=0, noise=20.0, tz="UTC", holidays=()):
    timestamps = pd.date_range("2024-01-01", periods=samples, freq="h", tz=tz)
    hours = np.arange(samples)
    values = 800 + 400 * np.sin(2 * np.pi * hours / 24)
    values = values + np.random.default_rng(seed).normal(0, noise, samples)
    dates = pd.Index(timestamps.date)
    values = np.where(dates.isin(list(holidays)), values * 0.3, values)
    return pd.DataFrame({"date_time": timestamps, "traffic_volume": np.maximum(values, 0)})


# --- conformal -------------------------------------------------------------------------


def test_conformal_quantile_uses_finite_sample_rank():
    scores = np.arange(1.0, 10.0)  # nine scores
    assert conformal_quantile(scores, 0.9) == 9.0  # ceil(10 * 0.9) = 9th smallest
    assert conformal_quantile(scores, 0.5) == 5.0
    with pytest.raises(ValueError, match="at least 19"):
        conformal_quantile(scores, 0.95)
    with pytest.raises(ValueError, match="non-negative"):
        conformal_quantile(np.array([-1.0]), 0.5)


def test_conformal_intervals_wrap_any_forecaster_and_cover_held_out_data():
    frame = series(24 * 40, noise=40)
    lower, upper, actual = [], [], []
    for split in range(24 * 30, len(frame) - 23, 24):
        model = ConformalTrafficForecaster(
            lambda: SeasonalNaiveForecaster(24), coverage=0.8, calibration_windows=10
        ).fit_frame(frame.iloc[:split])
        assert isinstance(model, TrafficForecaster)
        test = frame.iloc[split : split + 24]
        result = model.forecast(test["date_time"].iloc[0], periods=24)
        assert list(result.columns) == [
            "timestamp", "predicted_traffic_volume", "lower_traffic_volume", "upper_traffic_volume"
        ]
        assert (result["lower_traffic_volume"] >= 0).all()
        assert (result["lower_traffic_volume"] <= result["upper_traffic_volume"]).all()
        lower += result["lower_traffic_volume"].tolist()
        upper += result["upper_traffic_volume"].tolist()
        actual += test["traffic_volume"].tolist()
    metrics = interval_metrics(actual, lower, upper, nominal_coverage=0.8)
    assert metrics.samples == 240
    assert 0.7 <= metrics.coverage <= 0.95
    report = model.calibration_report
    assert report["calibration_windows"] == 10 and len(report["lead_radius"]) == 24


def test_conformal_validates_settings_and_periods():
    with pytest.raises(ValueError, match="at least 9"):
        ConformalTrafficForecaster(lambda: SeasonalNaiveForecaster(24), calibration_windows=5)
    with pytest.raises(TypeError):
        ConformalTrafficForecaster("not callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Need more"):
        ConformalTrafficForecaster(
            lambda: SeasonalNaiveForecaster(24), calibration_windows=10
        ).fit_frame(series(24 * 10))
    model = ConformalTrafficForecaster(
        lambda: SeasonalNaiveForecaster(24), horizon=6, calibration_windows=9, step=6
    ).fit_frame(series(24 * 5))
    with pytest.raises(ValueError, match="horizon"):
        model.forecast("2024-01-06", periods=7)


def test_interval_metrics_match_hand_calculation():
    metrics = interval_metrics([5, 15, 25], [0, 10, 10], [10, 20, 20], nominal_coverage=0.8)
    assert metrics.coverage == pytest.approx(2 / 3)
    assert metrics.mean_width == 10
    # Third point misses by 5: penalty 2 / 0.2 * 5 = 50.
    assert metrics.interval_score == pytest.approx((10 + 10 + 60) / 3)
    with pytest.raises(ValueError, match="exceed"):
        interval_metrics([1], [2], [1], nominal_coverage=0.9)


# --- direct multi-horizon ------------------------------------------------------------


def test_direct_model_forecasts_all_leads_and_works_in_backtests():
    frame = series()
    model = DirectTrafficForecaster(lags=24, horizon=24).fit_frame(frame.iloc[:-24])
    assert isinstance(model._model, MultiOutputRegressor)  # HGB is single-output
    forecast = model.forecast(frame["date_time"].iloc[-24], periods=24)
    error = np.abs(forecast["predicted_traffic_volume"] - frame["traffic_volume"].iloc[-24:].values)
    assert error.mean() < 80
    folds = rolling_backtest(
        frame,
        forecaster_factory=lambda: DirectTrafficForecaster(Ridge(), lags=24, horizon=12),
        initial_window=24 * 14,
        horizon=12,
    )
    assert np.isfinite(folds["predicted"]).all()
    with pytest.raises(ValueError, match="horizon"):
        model.forecast(frame["date_time"].iloc[-24], periods=25)


def test_direct_model_keeps_multioutput_estimators_joint_and_clones_them():
    template = MLPRegressor(hidden_layer_sizes=(8,), max_iter=50, random_state=0)
    model = DirectTrafficForecaster(template, lags=6, horizon=4).fit_frame(series(200))
    assert isinstance(model._model, MLPRegressor) and model._model is not template
    assert not hasattr(template, "coefs_")


def test_holidays_are_known_future_features():
    holidays = {pd.Timestamp("2024-01-08").date(), pd.Timestamp("2024-01-15").date(),
                pd.Timestamp("2024-01-22").date(), pd.Timestamp("2024-01-29").date()}
    frame = series(24 * 30, noise=5, holidays=holidays)
    train, test = frame.iloc[: 24 * 28], frame.iloc[24 * 28 : 24 * 29]  # Jan 29 is a holiday
    errors = {}
    for name, days in (("with", holidays), ("without", ())):
        model = DirectTrafficForecaster(Ridge(alpha=1.0), lags=24, horizon=24, holidays=days)
        forecast = model.fit_frame(train).forecast(test["date_time"].iloc[0], periods=24)
        errors[name] = np.abs(
            forecast["predicted_traffic_volume"].values - test["traffic_volume"].values
        ).mean()
    assert errors["with"] < errors["without"] / 2


def test_covariates_must_cover_targets_and_match_timezone():
    frame = series(24 * 6)
    covariates = pd.DataFrame(
        {"date_time": frame["date_time"], "temp": np.linspace(0, 1, len(frame))}
    )
    model = DirectTrafficForecaster(Ridge(), lags=6, horizon=6, covariates=covariates)
    assert model.covariate_columns == ("temp",)
    model.fit_frame(frame.iloc[:-6])
    model.forecast(frame["date_time"].iloc[-6], periods=6)
    with pytest.raises(ValueError, match="do not cover"):
        model.fit_frame(frame).forecast(frame["date_time"].iloc[-1] + pd.Timedelta(hours=1),
                                        periods=1)
    naive = covariates.assign(date_time=covariates["date_time"].dt.tz_localize(None))
    with pytest.raises(ValueError, match="timezone"):
        DirectTrafficForecaster(Ridge(), lags=6, horizon=6, covariates=naive).fit_frame(frame)
    with pytest.raises(ValueError, match="finite"):
        DirectTrafficForecaster(covariates=covariates.assign(temp=np.nan))
    with pytest.raises(ValueError, match="numeric"):
        DirectTrafficForecaster(covariates=covariates.assign(temp="warm"))


# --- neural early stopping -----------------------------------------------------------


def test_neural_training_report_and_chronological_early_stopping():
    frame = series(24 * 12)
    default = NeuralTrafficForecaster(lags=24, hidden_layer_sizes=(8,), max_iter=20)
    default.fit_frame(frame)
    assert default.training_report == {
        "solver": "lbfgs", "iterations": 20, "max_iter": 20, "converged": False,
        "early_stopping": False,
    }
    model = NeuralTrafficForecaster(
        lags=24, hidden_layer_sizes=(8,), early_stopping=True, n_iter_no_change=5
    ).fit_frame(frame)
    report = model.training_report
    assert report["solver"] == "adam" and report["early_stopping"] is True
    assert report["validation_examples"] == round((len(frame) - 24) * 0.15)
    assert 1 <= report["best_epoch"] == report["iterations"] <= report["epochs_evaluated"]
    assert math.isfinite(report["validation_mae"])
    exported = model.export_model()
    start = frame["date_time"].iloc[-1] + pd.Timedelta(hours=1)
    times = pd.date_range(start, periods=6, freq="h")
    np.testing.assert_allclose(
        exported.forecast(times), model.forecast(start, periods=6)["predicted_traffic_volume"],
        rtol=1e-10, atol=1e-8,
    )


def test_neural_early_stopping_validation():
    with pytest.raises(TypeError):
        NeuralTrafficForecaster(early_stopping="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="validation_fraction"):
        NeuralTrafficForecaster(validation_fraction=1.0)
    with pytest.raises(RuntimeError, match="Fit"):
        NeuralTrafficForecaster().training_report  # noqa: B018


# --- ensemble blending ---------------------------------------------------------------


def test_inverse_mse_weights():
    weights = inverse_mse_weights(np.array([[1.0, 3.0], [0.0, 2.0], [0.0, 0.0]]))
    np.testing.assert_allclose(weights, [[0.75, 0.25], [1.0, 0.0], [0.5, 0.5]])
    with pytest.raises(ValueError):
        inverse_mse_weights(np.array([[np.nan, 1.0]]))


def test_blend_forecast_is_the_weighted_average_of_candidates():
    frame = series(24 * 10)
    candidates = {
        "seasonal": lambda: SeasonalNaiveForecaster(24),
        "persistence": lambda: SeasonalNaiveForecaster(1),
    }
    ensemble = HorizonEnsembleForecaster(
        candidates, horizon=24, validation_folds=3, combination="blend"
    ).fit_frame(frame)
    report = ensemble.selection_report
    weights = np.column_stack([report["blend_weights"][name] for name in candidates])
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    start = frame["date_time"].iloc[-1] + pd.Timedelta(hours=1)
    parts = [factory().fit_frame(frame).forecast(start, periods=24) for factory in candidates.values()]
    expected = sum(
        weights[:, i] * part["predicted_traffic_volume"].to_numpy() for i, part in enumerate(parts)
    )
    np.testing.assert_allclose(
        ensemble.forecast(start, periods=24)["predicted_traffic_volume"], expected
    )
    with pytest.raises(ValueError, match="no v1 export"):
        ensemble.export_model()
    with pytest.raises(ValueError, match="switch_penalty"):
        HorizonEnsembleForecaster(candidates, combination="blend", switch_penalty=1.0)
    with pytest.raises(ValueError, match="combination"):
        HorizonEnsembleForecaster(candidates, combination="stack")


# --- drift ---------------------------------------------------------------------------


def test_page_hinkley_detects_sustained_increase_only():
    detector = PageHinkleyDetector(delta=1.0, threshold=50.0, min_samples=10)
    rng = np.random.default_rng(0)
    assert not any(detector.update(v) for v in rng.normal(10, 1, 500))
    alarms = [i for i, v in enumerate(rng.normal(40, 1, 50)) if detector.update(v)]
    assert alarms and alarms[0] < 5
    with pytest.raises(ValueError):
        PageHinkleyDetector(threshold=0)
    with pytest.raises(ValueError):
        detector.update(math.inf)


def test_online_forecaster_records_prequential_residuals_and_drift():
    frame = series(24 * 30, noise=10)
    frame.loc[24 * 20 :, "traffic_volume"] += 1500
    model = OnlineTrafficForecaster(
        lags=24,
        drift_detector=PageHinkleyDetector(delta=10, threshold=3000, min_samples=48),
    ).fit_frame(frame)
    change = frame["date_time"].iloc[24 * 20]
    assert any(change <= event <= change + pd.Timedelta(hours=6) for event in model.drift_events)
    assert model.last_residual is not None and math.isfinite(model.last_residual)
    with pytest.raises(TypeError):
        OnlineTrafficForecaster(drift_detector=object())  # type: ignore[arg-type]


# --- multi-station and dataset helpers -----------------------------------------------


def test_evaluate_stations_ranks_models_per_station():
    from opentrace_ml import evaluate_stations

    frames = {"a": series(24 * 8, seed=1), "b": series(24 * 8, seed=2)}
    result = evaluate_stations(
        frames,
        {"seasonal": lambda: SeasonalNaiveForecaster(24),
         "persistence": lambda: SeasonalNaiveForecaster(1)},
        initial_window=24 * 6, horizon=24,
    )
    assert set(result["station"]) == {"a", "b"} and len(result) == 4
    assert (result.loc[result["model"] == "seasonal", "rank"] == 1).all()
    with pytest.raises(RuntimeError, match="'seasonal' failed on station 'short'"):
        evaluate_stations({"short": series(30)}, {"seasonal": lambda: SeasonalNaiveForecaster(24)},
                          initial_window=24, horizon=24)


def test_wide_sensor_frames_and_regular_windows():
    from opentrace_ml.datasets import select_regular_window, wide_sensor_frames

    wide = pd.DataFrame(
        {101: [1.0, 0.0, 3.0, 4.0], "b": [4.0, 5.0, np.nan, 6.0]},
        index=pd.date_range("2024-01-01", periods=4, freq="5min"),
    )
    frames = wide_sensor_frames(wide, missing_values=(0,))
    assert frames["101"]["traffic_volume"].tolist() == [1.0, 3.0, 4.0]
    assert frames["b"]["traffic_volume"].tolist() == [4.0, 5.0, 6.0]
    window = select_regular_window(frames["101"], samples=2, frequency="5min")
    assert window["traffic_volume"].tolist() == [3.0, 4.0]
    with pytest.raises(ValueError, match="No uninterrupted"):
        select_regular_window(frames["101"], samples=4, frequency="5min")
    with pytest.raises(ValueError, match="Unknown stations"):
        wide_sensor_frames(wide, stations=["missing"])


def test_uci_covariates_merge_weather_rows_and_expand_holidays():
    from opentrace_ml.datasets import uci_covariates

    raw = pd.DataFrame({
        "date_time": ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 01:00",
                      "2024-01-02 00:00"],
        "holiday": ["New Years Day", "None", "None", None],
        "temp": [270, 271, 271, 260], "rain_1h": [0, 0, 0, 1], "snow_1h": [0, 0, 0, 0],
        "clouds_all": [10, 90, 90, 0], "weather_main": ["Clear", "Mist", "Fog", "Rain"],
    })
    covariates, holidays = uci_covariates(raw)
    assert holidays == frozenset({pd.Timestamp("2024-01-01").date()})
    assert len(covariates) == 3
    merged = covariates.iloc[1]
    assert merged["weather_Mist"] == merged["weather_Fog"] == 1.0
    with pytest.raises(ValueError, match="Missing UCI columns"):
        uci_covariates(raw.drop(columns="temp"))
