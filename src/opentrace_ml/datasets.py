"""Public dataset catalog and optional loaders.

Dataset files are intentionally not vendored with the Apache-2.0-licensed source code.
Each source keeps its own licence and attribution requirements.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ._temporal import positive_frequency, positive_integer, validated_traffic_frame
from .vision import parse_pascal_voc


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    key: str
    purpose: str
    homepage: str
    license_name: str
    attribution: str


PUBLIC_DATASETS = {
    "rdd2022": DatasetInfo(
        key="rdd2022",
        purpose="Road-crack and pothole object detection",
        homepage="https://figshare.com/articles/dataset/21431547",
        license_name="CC BY 4.0",
        attribution="Arya et al., RDD2022",
    ),
    "uci_traffic_volume": DatasetInfo(
        key="uci_traffic_volume",
        purpose="Hourly traffic-volume forecasting",
        homepage="https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume",
        license_name="CC BY 4.0",
        attribution="Hogue (2019), UCI Machine Learning Repository",
    ),
    "openstreetmap": DatasetInfo(
        key="openstreetmap",
        purpose="Road-network geometry and routing features",
        homepage="https://www.openstreetmap.org/copyright",
        license_name="ODbL 1.0",
        attribution="© OpenStreetMap contributors",
    ),
}


def list_public_datasets() -> list[dict[str, str]]:
    """Return serializable metadata for supported public datasets."""

    return [asdict(info) for info in PUBLIC_DATASETS.values()]


def fetch_uci_traffic_volume() -> pd.DataFrame:
    """Fetch and normalize UCI dataset 492 using the optional data dependency."""

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError("Install the data extra: pip install 'opentrace-ml[data]'") from exc

    dataset = fetch_ucirepo(id=492)
    frame = dataset.data.features.copy()
    target = dataset.data.targets
    if isinstance(target, pd.DataFrame):
        frame["traffic_volume"] = target.iloc[:, 0].to_numpy()
    else:
        frame["traffic_volume"] = pd.Series(target).to_numpy()
    frame["date_time"] = pd.to_datetime(frame["date_time"])
    return frame


def select_hourly_traffic_window(frame: pd.DataFrame, *, samples: int) -> pd.DataFrame:
    """Select the latest uninterrupted window of ``samples`` hourly observations.

    Expects ``date_time`` and ``traffic_volume``. Identical readings repeated at
    one timestamp are collapsed; conflicting readings are rejected. No gaps are
    filled. Only the timestamp and target columns are returned, and the input is
    unchanged. Selection is based on timestamps and availability, not model scores.
    """

    return select_regular_window(frame, samples=samples, frequency="h")


def select_regular_window(
    frame: pd.DataFrame,
    *,
    samples: int,
    frequency: str = "h",
    timestamp_column: str = "date_time",
    target_column: str = "traffic_volume",
) -> pd.DataFrame:
    """Select the latest uninterrupted window of ``samples`` rows at ``frequency``.

    Generalizes :func:`select_hourly_traffic_window` to any fixed cadence (for
    example ``"5min"`` for loop-detector data). Agreeing duplicates collapse,
    conflicting duplicates are rejected, and gaps are never filled.
    """

    positive_integer(samples, "samples", minimum=2)
    try:
        step = pd.Timedelta(positive_frequency(frequency).nanos, unit="ns")
    except ValueError as error:
        raise ValueError("frequency must be a fixed duration such as 'h' or '5min'") from error
    ordered = validated_traffic_frame(
        frame, timestamp_column, target_column, allow_duplicates=True
    )
    if (ordered.groupby(timestamp_column)[target_column].nunique() > 1).any():
        raise ValueError("Conflicting traffic values share a timestamp")
    ordered = ordered.drop_duplicates(timestamp_column).reset_index(drop=True)
    runs = ordered[timestamp_column].diff().ne(step).cumsum()
    lengths = runs.groupby(runs).size()
    eligible = lengths[lengths >= samples]
    if eligible.empty:
        raise ValueError(f"No uninterrupted {frequency} window contains {samples} observations")
    return ordered.loc[runs == eligible.index[-1]].tail(samples).reset_index(drop=True)


def wide_sensor_frames(
    frame: pd.DataFrame,
    *,
    timestamp_column: str | None = None,
    stations: Sequence[str] | None = None,
    missing_values: Iterable[float] = (),
) -> dict[str, pd.DataFrame]:
    """Split a wide sensor table (one column per station) into per-station frames.

    Loop-detector benchmarks such as METR-LA and PEMS-BAY are distributed as a
    table indexed by timestamp with one column per sensor. Each returned frame
    has ``date_time`` and ``traffic_volume`` columns, with missing readings
    dropped (not imputed), ready for :func:`select_regular_window`. METR-LA
    encodes missing speeds as 0, so pass ``missing_values=(0,)`` for it. Note
    that those datasets measure speed, not volume; the column name is kept for
    API compatibility only.
    """

    table = frame.copy()
    if timestamp_column is not None:
        table = table.set_index(timestamp_column)
    if pd.api.types.infer_dtype(table.index, skipna=True) not in {
        "datetime", "datetime64", "date", "string"
    }:
        raise ValueError("Provide a datetime index or timestamp column, not numeric row IDs")
    try:
        index = pd.DatetimeIndex(pd.to_datetime(table.index))
    except (TypeError, ValueError) as error:
        raise ValueError("Wide sensor tables need a datetime index or timestamp column") from error
    if index.hasnans:
        raise ValueError("Sensor timestamps cannot be missing")
    names = [str(c) for c in table.columns] if stations is None else [str(s) for s in stations]
    table = table.rename(columns=str)
    if missing := sorted(set(names).difference(table.columns)):
        raise ValueError(f"Unknown stations: {missing[:5]}")
    sentinel = [float(value) for value in missing_values]
    result: dict[str, pd.DataFrame] = {}
    for name in names:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)
        keep = np.isfinite(values) & ~np.isin(values, sentinel)
        result[name] = pd.DataFrame(
            {"date_time": index[keep], "traffic_volume": values[keep]}
        ).reset_index(drop=True)
    return result


_UCI_NUMERIC = ("temp", "rain_1h", "snow_1h", "clouds_all")


def uci_covariates(frame: pd.DataFrame) -> tuple[pd.DataFrame, frozenset[date]]:
    """Derive hourly covariates and holiday dates from the raw UCI table.

    Returns ``(covariates, holidays)`` for :class:`DirectTrafficForecaster`.
    ``covariates`` has one row per timestamp with temperature, rain, snow, cloud
    cover, and one-hot ``weather_main`` columns; rows that UCI repeats for
    several weather conditions are merged (numeric mean, condition maximum).
    UCI marks a holiday only on its midnight row, so every hour of that date is
    treated as a holiday. Observed weather is an oracle for future hours: for
    honest evaluation, replace it with weather forecasts or use holidays only.
    """

    required = {"date_time", "holiday", "weather_main", *_UCI_NUMERIC}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing UCI columns: {sorted(missing)}")
    timestamps = pd.to_datetime(frame["date_time"])
    labels = frame["holiday"]
    marked = labels.notna() & labels.astype(str).str.strip().ne("None") & labels.astype(
        str
    ).str.strip().ne("")
    holidays = frozenset(timestamps[marked].dt.date)
    numeric = frame.loc[:, list(_UCI_NUMERIC)].apply(pd.to_numeric, errors="raise")
    weather = pd.get_dummies(frame["weather_main"].astype(str), prefix="weather", dtype=float)
    table = pd.concat([numeric, weather], axis=1)
    table.insert(0, "date_time", timestamps)
    grouped = table.groupby("date_time", sort=True)
    merged = grouped[list(_UCI_NUMERIC)].mean().join(grouped[list(weather.columns)].max())
    return merged.reset_index(), holidays


def load_rdd2022_annotations(root: str | Path) -> pd.DataFrame:
    """Read all Pascal VOC XML annotations below an extracted RDD2022 folder."""

    records: list[dict[str, object]] = []
    for annotation in sorted(Path(root).rglob("*.xml")):
        for detection in parse_pascal_voc(annotation):
            records.append(
                {
                    "annotation_path": str(annotation),
                    "frame_id": detection.frame_id,
                    "label": detection.label,
                    "xmin": detection.bbox.xmin,
                    "ymin": detection.bbox.ymin,
                    "xmax": detection.bbox.xmax,
                    "ymax": detection.bbox.ymax,
                }
            )
    return pd.DataFrame.from_records(records)


def fetch_osm_drive_graph(place: str, *, simplify: bool = True):
    """Download an OpenStreetMap driving graph using the optional geo dependency."""

    try:
        import osmnx as ox
    except ImportError as exc:
        raise ImportError("Install the geo extra: pip install 'opentrace-ml[geo]'") from exc
    return ox.graph.graph_from_place(place, network_type="drive", simplify=simplify)
