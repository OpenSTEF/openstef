# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Shared workloads and isolated benchmark worker for the Narwhals experiment."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypedDict, cast, override
from unittest.mock import patch

import narwhals as nw
import pandas as pd

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import into_narwhals_timeseries, to_native_timeseries
from openstef_core.mixins import TransformPipeline
from openstef_core.testing import load_liander_dataset
from openstef_core.transforms import TimeSeriesTransform
from openstef_core.types import LeadTime, Q
from openstef_models.presets import ForecastingWorkflowConfig, create_forecasting_workflow
from openstef_models.presets.forecasting_workflow import GBLinearForecaster
from openstef_models.transforms.energy_domain import WindPowerFeatureAdder
from openstef_models.transforms.general import Imputer, Scaler
from openstef_models.transforms.time_domain import (
    CyclicFeaturesAdder,
    DatetimeFeaturesAdder,
    HolidayFeatureAdder,
    LagsAdder,
)
from openstef_models.transforms.validation import CompletenessChecker
from openstef_models.transforms.weather_domain import DaylightFeatureAdder
from openstef_models.utils.feature_selection import Exclude

if TYPE_CHECKING:
    from openstef_models.workflows.custom_forecasting_workflow import CustomForecastingWorkflow

type Backend = Literal["pandas", "polars", "polars_lazy", "polars_scan_collect"]
type Workload = Literal["preprocessing", "workflow"]

SOURCE_WINDOW_START = datetime.fromisoformat("2024-03-01T00:00:00+00:00")
SOURCE_WINDOW = timedelta(days=60)


class BenchmarkResult(TypedDict):
    """Timing and output-size details for one backend workload."""

    workload: Workload
    backend: Backend
    scale_factor: int
    input_collect_seconds: list[float]
    input_collect_calls: list[int]
    pipeline_call_seconds: list[float]
    internal_collect_seconds: list[float]
    internal_collect_calls: list[int]
    collect_seconds: list[float]
    fit_seconds: list[float]
    predict_seconds: list[float]
    total_seconds: list[float]
    row_count: int
    column_count: int


@contextmanager
def _track_lazyframe_collections(backend: Backend, durations: list[float]) -> Iterator[None]:
    """Record Polars lazy collection durations within the context."""
    if backend != "polars_lazy":
        yield
        return

    import polars as pl  # noqa: PLC0415 - Polars is an optional benchmark backend.

    original_collect = cast(Callable[..., pl.DataFrame], pl.LazyFrame.collect)

    def timed_collect(frame: pl.LazyFrame, *args: object, **kwargs: object) -> pl.DataFrame:
        started = perf_counter()
        try:
            return original_collect(frame, *args, **kwargs)
        finally:
            durations.append(perf_counter() - started)

    with patch.object(pl.LazyFrame, "collect", new=timed_collect):
        yield


class _RateOfChangeAdder(BaseConfig, TimeSeriesTransform):
    feature: str = "load"
    window: int = 4

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        pass

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        frame, index_column = into_narwhals_timeseries(data.data)
        rate = nw.col(self.feature) - nw.col(self.feature).shift(self.window).over(order_by=index_column)
        transformed_data = to_native_timeseries(
            data.data, frame.with_columns(rate.alias(f"{self.feature}_roc")), index_column
        )
        return data.copy_with(data=transformed_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return [f"{self.feature}_roc"]


def load_source_dataset(*, scale_factor: int = 1, lazy: bool = False) -> TimeSeriesDataset:
    """Load the tutorial fixture and repeat its fixed 60-day window for larger cases."""
    if scale_factor < 1:
        raise ValueError("scale_factor must be at least one")

    source = load_liander_dataset(lazy=lazy)
    base = source.filter_by_range(start=SOURCE_WINDOW_START, end=SOURCE_WINDOW_START + SOURCE_WINDOW)
    import polars as pl  # noqa: PLC0415 - Polars is the canonical benchmark source backend.

    native_base = base.to_native()
    if not isinstance(native_base, pl.DataFrame | pl.LazyFrame):
        raise TypeError("The Liander benchmark fixture must load as a Polars DataFrame or LazyFrame.")
    if scale_factor == 1:
        return base

    span = SOURCE_WINDOW
    repeated = [
        native_base.with_columns((pl.col("timestamp") + offset * span).alias("timestamp"))
        for offset in range(scale_factor)
    ]
    expanded = pl.concat(repeated).sort("timestamp")
    return TimeSeriesDataset(data=expanded, sample_interval=base.sample_interval, is_sorted=True)


def dataset_for_backend(source: TimeSeriesDataset, backend: Backend) -> TimeSeriesDataset:
    """Build a fresh dataset in the requested backend before a timed workload."""
    if backend == "pandas":
        native_pandas = source.to_pandas()
        if not isinstance(native_pandas, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame for the pandas benchmark case.")
        return TimeSeriesDataset(data=native_pandas, sample_interval=source.sample_interval, is_sorted=True)

    import polars as pl  # noqa: PLC0415 - Polars is an optional benchmark backend.

    if backend in ("polars_lazy", "polars_scan_collect"):
        native_data = source.to_native()
        if isinstance(native_data, pl.DataFrame):
            native_data = native_data.lazy()
        elif not isinstance(native_data, pl.LazyFrame):
            raise TypeError("Benchmark source data must be Polars-backed before backend conversion.")
    else:
        native_data = source.to_native(collect=True)
        if not isinstance(native_data, pl.DataFrame):
            raise TypeError("Benchmark source data must be Polars-backed before backend conversion.")
    return TimeSeriesDataset(data=native_data, sample_interval=source.sample_interval, is_sorted=True)


def materialize_dataset(dataset: TimeSeriesDataset) -> TimeSeriesDataset:
    """Collect a Polars LazyFrame once while preserving dataset metadata."""
    import polars as pl  # noqa: PLC0415 - Polars is an optional benchmark backend.

    native_data = dataset.to_native()
    if not isinstance(native_data, pl.LazyFrame):
        raise TypeError("Expected a Polars LazyFrame to materialize.")
    return dataset.copy_with(data=native_data.collect(), is_sorted=True)


def preprocessing_input(source: TimeSeriesDataset, backend: Backend, *, scale_factor: int) -> TimeSeriesDataset:
    """Return the tutorial-sized preprocessing window in the requested backend."""
    dataset = dataset_for_backend(source, backend)
    return dataset.filter_by_range(
        start=SOURCE_WINDOW_START,
        end=SOURCE_WINDOW_START + timedelta(days=30 * scale_factor),
    )


def workflow_inputs(
    source: TimeSeriesDataset, backend: Backend, *, scale_factor: int
) -> tuple[TimeSeriesDataset, TimeSeriesDataset, datetime]:
    """Return quickstart-shaped training and prediction windows."""
    dataset = dataset_for_backend(source, backend)
    train_start = SOURCE_WINDOW_START
    forecast_start = train_start + timedelta(days=45 * scale_factor)
    forecast_end = forecast_start + timedelta(days=7)
    train_data = dataset.filter_by_range(start=train_start, end=forecast_start)
    predict_data = dataset.filter_by_range(
        start=forecast_start - timedelta(days=14),
        end=forecast_end,
    )
    return train_data, predict_data, forecast_start


def build_preprocessing_pipeline() -> TransformPipeline[TimeSeriesDataset]:
    """Build the complete preprocessing pipeline from tutorial section 8."""
    return TransformPipeline(
        transforms=[
            CompletenessChecker(completeness_threshold=0.5),
            CyclicFeaturesAdder(),
            HolidayFeatureAdder(country_code="NL"),
            DatetimeFeaturesAdder(),
            DaylightFeatureAdder(coordinate=(52.0, 5.9)),
            LagsAdder(
                history_available=timedelta(days=14),
                horizons=[LeadTime.from_string("PT36H")],
                add_trivial_lags=False,
                target_column="load",
                custom_lags=[timedelta(days=7)],
                lag_fallback_offset=timedelta(days=7),
            ),
            WindPowerFeatureAdder(windspeed_reference_column="wind_speed_10m"),
            _RateOfChangeAdder(feature="load"),
            Imputer(selection=Exclude("load"), imputation_strategy="mean"),
            Scaler(selection=Exclude("load"), method="standard"),
        ]
    )


def build_workflow() -> CustomForecastingWorkflow:
    """Build the deterministic CPU GBLinear workflow used by the quickstart."""
    return create_forecasting_workflow(
        config=ForecastingWorkflowConfig(
            model_id="narwhals-backend-benchmark",
            model="gblinear",
            horizons=[LeadTime.from_string("PT36H")],
            quantiles=[Q(0.5), Q(0.1), Q(0.9)],
            target_column="load",
            temperature_column="temperature_2m",
            relative_humidity_column="relative_humidity_2m",
            wind_speed_column="wind_speed_10m",
            radiation_column="shortwave_radiation",
            pressure_column="surface_pressure",
            verbosity=0,
            mlflow_storage=None,
            gblinear_hyperparams=GBLinearForecaster.HyperParams(
                n_steps=50,
                updater="coord_descent",
                feature_selector="cyclic",
                random_state=42,
                early_stopping_rounds=None,
            ),
        )
    )


def to_pandas(dataset: TimeSeriesDataset) -> pd.DataFrame:
    """Return a timestamp-indexed pandas copy for correctness comparisons."""
    frame = dataset.to_pandas().sort_index()
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = frame.index.as_unit("ns")
    return frame


def _materialized_shape(dataset: TimeSeriesDataset, backend: Backend) -> tuple[int, int]:
    frame = dataset.to_native()
    if backend == "pandas":
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame for the pandas benchmark case.")
        return frame.shape[0], frame.shape[1] - 1

    import polars as pl  # noqa: PLC0415 - Polars is an optional benchmark backend.

    if backend == "polars_lazy":
        if not isinstance(frame, pl.LazyFrame):
            raise TypeError("Expected a Polars LazyFrame for the lazy benchmark case.")
        materialized = frame.collect()
        return materialized.height, materialized.width - 1
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("Expected a Polars DataFrame for the eager benchmark case.")
    return frame.height, frame.width - 1


def run_preprocessing_benchmark(
    backend: Backend,
    *,
    scale_factor: int,
    warmups: int,
    repeats: int,
) -> BenchmarkResult:
    """Measure the tutorial preprocessing call and explicit final collection."""
    if warmups < 0 or repeats < 1:
        raise ValueError("warmups must be non-negative and repeats must be at least one")

    source = load_source_dataset(scale_factor=scale_factor, lazy=backend in ("polars_lazy", "polars_scan_collect"))
    dataset = preprocessing_input(source, backend, scale_factor=scale_factor)
    input_collect_seconds: list[float] = []
    input_collect_calls: list[int] = []
    if backend == "polars_scan_collect":
        input_collect_started = perf_counter()
        dataset = materialize_dataset(dataset)
        input_collect_seconds.append(perf_counter() - input_collect_started)
        input_collect_calls.append(1)

    pipeline_call_seconds: list[float] = []
    internal_collect_seconds: list[float] = []
    internal_collect_calls: list[int] = []
    collect_seconds: list[float] = []
    total_seconds: list[float] = []
    row_count = 0
    column_count = 0

    for iteration in range(warmups + repeats):
        iteration_collect_durations: list[float] = []
        started = perf_counter()
        with _track_lazyframe_collections(backend, iteration_collect_durations):
            result = build_preprocessing_pipeline().fit_transform(dataset)
        pipeline_call_elapsed = perf_counter() - started

        collection_started = perf_counter()
        row_count, column_count = _materialized_shape(result, backend)
        collection_elapsed = perf_counter() - collection_started if backend == "polars_lazy" else 0.0
        if iteration >= warmups:
            pipeline_call_seconds.append(pipeline_call_elapsed)
            internal_collect_seconds.append(sum(iteration_collect_durations))
            internal_collect_calls.append(len(iteration_collect_durations))
            collect_seconds.append(collection_elapsed)
            total_seconds.append(pipeline_call_elapsed + collection_elapsed)

    return {
        "workload": "preprocessing",
        "backend": backend,
        "scale_factor": scale_factor,
        "input_collect_seconds": input_collect_seconds,
        "input_collect_calls": input_collect_calls,
        "pipeline_call_seconds": pipeline_call_seconds,
        "internal_collect_seconds": internal_collect_seconds,
        "internal_collect_calls": internal_collect_calls,
        "collect_seconds": collect_seconds,
        "fit_seconds": [],
        "predict_seconds": [],
        "total_seconds": total_seconds,
        "row_count": row_count,
        "column_count": column_count,
    }


def run_workflow_benchmark(
    backend: Backend,
    *,
    scale_factor: int,
    warmups: int,
    repeats: int,
) -> BenchmarkResult:
    """Measure quickstart workflow fit, prediction, and output collection."""
    if warmups < 0 or repeats < 1:
        raise ValueError("warmups must be non-negative and repeats must be at least one")

    source = load_source_dataset(scale_factor=scale_factor, lazy=backend in ("polars_lazy", "polars_scan_collect"))
    input_collect_seconds: list[float] = []
    input_collect_calls: list[int] = []
    if backend == "polars_scan_collect":
        input_collect_started = perf_counter()
        eager_source = materialize_dataset(source)
        prepared_inputs = workflow_inputs(eager_source, "polars", scale_factor=scale_factor)
        input_collect_seconds.append(perf_counter() - input_collect_started)
        input_collect_calls.append(1)
    else:
        prepared_inputs = workflow_inputs(source, backend, scale_factor=scale_factor)

    fit_seconds: list[float] = []
    predict_seconds: list[float] = []
    internal_collect_seconds: list[float] = []
    internal_collect_calls: list[int] = []
    collect_seconds: list[float] = []
    total_seconds: list[float] = []
    row_count = 0
    column_count = 0

    for iteration in range(warmups + repeats):
        train_data, predict_data, forecast_start = prepared_inputs

        workflow = build_workflow()
        iteration_collect_durations: list[float] = []
        with _track_lazyframe_collections(backend, iteration_collect_durations):
            fit_started = perf_counter()
            workflow.fit(train_data)
            fit_elapsed = perf_counter() - fit_started

            predict_started = perf_counter()
            forecast = workflow.predict(predict_data, forecast_start=forecast_start)
            predict_elapsed = perf_counter() - predict_started

        collection_started = perf_counter()
        row_count, column_count = _materialized_shape(forecast, backend)
        collection_elapsed = perf_counter() - collection_started if backend == "polars_lazy" else 0.0
        if iteration >= warmups:
            fit_seconds.append(fit_elapsed)
            predict_seconds.append(predict_elapsed)
            internal_collect_seconds.append(sum(iteration_collect_durations))
            internal_collect_calls.append(len(iteration_collect_durations))
            collect_seconds.append(collection_elapsed)
            total_seconds.append(fit_elapsed + predict_elapsed + collection_elapsed)

    return {
        "workload": "workflow",
        "backend": backend,
        "scale_factor": scale_factor,
        "input_collect_seconds": input_collect_seconds,
        "input_collect_calls": input_collect_calls,
        "pipeline_call_seconds": [],
        "internal_collect_seconds": internal_collect_seconds,
        "internal_collect_calls": internal_collect_calls,
        "collect_seconds": collect_seconds,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "total_seconds": total_seconds,
        "row_count": row_count,
        "column_count": column_count,
    }


def run_benchmark(
    workload: Workload,
    backend: Backend,
    *,
    scale_factor: int,
    warmups: int,
    repeats: int,
) -> BenchmarkResult:
    """Run one benchmark case; the CLI invokes this in a fresh worker process."""
    if workload == "preprocessing":
        return run_preprocessing_benchmark(
            backend,
            scale_factor=scale_factor,
            warmups=warmups,
            repeats=repeats,
        )
    return run_workflow_benchmark(
        backend,
        scale_factor=scale_factor,
        warmups=warmups,
        repeats=repeats,
    )


def main() -> None:
    """Parse worker options, run the selected case, and emit its JSON result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("preprocessing", "workflow"), required=True)
    parser.add_argument(
        "--backend",
        choices=("pandas", "polars", "polars_lazy", "polars_scan_collect"),
        required=True,
    )
    parser.add_argument("--scale-factor", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args()
    result = run_benchmark(
        cast(Workload, arguments.workload),
        cast(Backend, arguments.backend),
        scale_factor=arguments.scale_factor,
        warmups=arguments.warmups,
        repeats=arguments.repeats,
    )
    print(json.dumps(result, sort_keys=True))


__all__ = [
    "Backend",
    "BenchmarkResult",
    "Workload",
    "build_preprocessing_pipeline",
    "build_workflow",
    "dataset_for_backend",
    "load_source_dataset",
    "main",
    "materialize_dataset",
    "preprocessing_input",
    "run_benchmark",
    "to_pandas",
    "workflow_inputs",
]


if __name__ == "__main__":
    main()
