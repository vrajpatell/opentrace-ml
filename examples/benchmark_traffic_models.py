"""Compare point forecasters on identical chronological traffic windows.

Run with --synthetic-demo (offline), --uci, or --csv /path/to/download.csv.
Prints a JSON report; no datasets, weights, or forecasts are written to the repo.
Add --intervals to also check empirical coverage of 90% conformal intervals
around the direct gradient-boosted model (slower: it refits per calibration window).
"""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from collections import Counter
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from opentrace_ml import (
    DirectTrafficForecaster,
    NeuralTrafficForecaster,
    OnlineTrafficForecaster,
    SeasonalNaiveForecaster,
    TrafficForecaster,
    conformal_quantile,
    interval_metrics,
    regression_metrics,
    rolling_backtest,
)
from opentrace_ml.datasets import (
    PUBLIC_DATASETS,
    fetch_uci_traffic_volume,
    select_hourly_traffic_window,
    uci_covariates,
)


def synthetic_traffic(samples: int, seed: int) -> pd.DataFrame:
    """Original synthetic hourly counts, for demonstration rather than accuracy claims."""

    timestamps = pd.date_range("2024-01-01", periods=samples, freq="h")
    hours = timestamps.hour.to_numpy()
    weekday_scale = np.where(timestamps.day_of_week.to_numpy() < 5, 1.0, 0.7)
    commute = 900 * np.exp(-((hours - 8) / 2) ** 2) + 1100 * np.exp(-((hours - 17) / 3) ** 2)
    noise = np.random.default_rng(seed).normal(0, 25, samples)
    values = np.maximum(0, 300 + weekday_scale * commute + noise)
    return pd.DataFrame({"date_time": timestamps, "traffic_volume": values})


def factories_for(
    horizon: int, seed: int, holidays: frozenset
) -> dict[str, Callable[[], TrafficForecaster]]:
    return {
        "persistence": lambda: SeasonalNaiveForecaster(season_length=1),
        "seasonal_24h": lambda: SeasonalNaiveForecaster(season_length=24),
        "online_linear": lambda: OnlineTrafficForecaster(lags=24, random_state=seed),
        "neural_mlp": lambda: NeuralTrafficForecaster(lags=24, random_state=seed),
        "neural_early_stopping": lambda: NeuralTrafficForecaster(
            lags=24, random_state=seed, early_stopping=True
        ),
        # Holidays are known in advance; observed weather would be an oracle.
        "direct_gbm_holidays": lambda: DirectTrafficForecaster(
            lags=24, horizon=horizon, holidays=holidays, random_state=seed
        ),
    }


def interval_check(
    frame: pd.DataFrame, *, initial_window: int, horizon: int, seed: int, holidays: frozenset
) -> dict[str, object]:
    """Reuse identical expanding-window predictions across calibration folds."""
    windows = 10
    # The seeded model is deterministic for a given training prefix. Each
    # origin is fitted once, with no observations from its forecast window.
    with threadpool_limits(limits=1):
        folds = rolling_backtest(
            frame,
            forecaster_factory=factories_for(horizon, seed, holidays)["direct_gbm_holidays"],
            initial_window=initial_window - windows * horizon,
            horizon=horizon,
            step=horizon,
        )
    actual = folds["actual"].to_numpy().reshape(-1, horizon)
    point = folds["predicted"].to_numpy().reshape(-1, horizon)
    errors = np.abs(actual - point)
    radii = np.array([
        [conformal_quantile(errors[i - windows:i, j], 0.9) for j in range(horizon)]
        for i in range(windows, len(errors))
    ])
    actual, point = actual[windows:], point[windows:]
    low, high = np.maximum(0, point - radii), point + radii
    overall = interval_metrics(actual.ravel(), low.ravel(), high.ravel(), nominal_coverage=0.9)
    return {
        **overall.as_dict(),
        "by_lead": {
            str(j + 1): interval_metrics(
                actual[:, j], low[:, j], high[:, j], nominal_coverage=0.9
            ).as_dict()
            for j in range(horizon)
        },
    }


def benchmark(
    frame: pd.DataFrame,
    *,
    initial_window: int,
    horizon: int,
    seed: int,
    holidays: frozenset = frozenset(),
) -> dict[str, object]:
    factories = factories_for(horizon, seed, holidays)
    results = {}
    # Avoid platform-dependent BLAS thread oversubscription on this small task.
    with threadpool_limits(limits=1):
        for name, factory in factories.items():
            with warnings.catch_warnings(record=True) as training_warnings:
                warnings.simplefilter("always")
                predictions = rolling_backtest(
                    frame,
                    forecaster_factory=factory,
                    initial_window=initial_window,
                    horizon=horizon,
                    step=horizon,
                )
            predictions["lead"] = predictions.groupby("fold").cumcount() + 1
            results[name] = {
                "folds": int(predictions["fold"].nunique()),
                "warnings": dict(Counter(w.category.__name__ for w in training_warnings)),
                "warning_messages": sorted({str(w.message) for w in training_warnings}),
                "overall": regression_metrics(
                    predictions["actual"], predictions["predicted"]
                ).as_dict(),
                "by_lead": {
                    str(lead): regression_metrics(rows["actual"], rows["predicted"]).as_dict()
                    for lead, rows in predictions.groupby("lead")
                },
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-demo", action="store_true")
    source.add_argument("--uci", action="store_true", help="Download UCI dataset 492 (data extra)")
    source.add_argument("--csv", type=Path, help="CSV with date_time and traffic_volume columns")
    parser.add_argument("--samples", type=int, default=720)
    parser.add_argument("--initial-window", type=int, default=480)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intervals", action="store_true", help="Also score 90%% conformal intervals")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("horizon must be positive")
    minimum = max(27, 25 + args.horizon) + (10 * args.horizon if args.intervals else 0)
    if args.initial_window < minimum:
        parser.error(f"initial-window must be at least {minimum} for this configuration")
    if args.samples < args.initial_window + args.horizon or args.seed < 0:
        parser.error("samples must cover training plus one horizon; seed must be non-negative")

    if args.synthetic_demo:
        raw = synthetic_traffic(args.samples, args.seed)
        source_info = {"name": "Original synthetic demonstration", "synthetic": True}
    elif args.uci:
        raw = fetch_uci_traffic_volume()
        info = PUBLIC_DATASETS["uci_traffic_volume"]
        source_info = {
            "name": info.key, "url": info.homepage, "license": info.license_name,
            "attribution": info.attribution, "synthetic": False,
        }
    else:
        raw = pd.read_csv(args.csv)
        source_info = {"name": "User-supplied CSV; attribution required from caller", "synthetic": False}
    holidays: frozenset = frozenset()
    if "holiday" in raw.columns and "weather_main" in raw.columns:
        holidays = uci_covariates(raw)[1]
    frame = select_hourly_traffic_window(raw, samples=args.samples)
    holidays = holidays.intersection(frame["date_time"].dt.date)
    report = {
        "source": source_info,
        "selection": "Latest uninterrupted hourly window; collapse agreeing duplicate readings; no imputation",
        "data": {
            "raw_rows": len(raw), "selected_rows": len(frame),
            "start": frame["date_time"].iloc[0].isoformat(),
            "end": frame["date_time"].iloc[-1].isoformat(),
        },
        "evaluation": {
            "initial_window": args.initial_window, "horizon": args.horizon,
            "step": args.horizon, "frequency": "h", "seed": args.seed,
            "strategy": "Expanding training windows; fresh model per fold; no tuning on test folds",
        },
        "neural_config": {
            "lags": 24, "hidden_layer_sizes": [32, 16], "activation": "relu",
            "solver": "lbfgs", "alpha": 0.01, "max_iter": 500,
            "scaling": "Training-only input and target StandardScaler",
        },
        "runtime": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "opentrace-ml")},
        },
        "holidays_used": len(holidays),
        "limitations": [
            "One selected window is not evidence of generalization to other roads or seasons.",
            "Recursive models can accumulate error with lead time; the direct model avoids feedback.",
            "Training warning counts are recorded per model; inspect convergence before interpreting scores.",
        ],
        "models": benchmark(
            frame, initial_window=args.initial_window, horizon=args.horizon, seed=args.seed,
            holidays=holidays,
        ),
    }
    if args.intervals:
        report["conformal_90_direct_gbm"] = interval_check(
            frame, initial_window=args.initial_window, horizon=args.horizon, seed=args.seed,
            holidays=holidays,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
