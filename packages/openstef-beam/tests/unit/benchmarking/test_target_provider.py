# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, override

import narwhals as nw
import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_extra_types.coordinate import Latitude, Longitude

from openstef_beam.benchmarking.models import BenchmarkTarget
from openstef_beam.benchmarking.target_provider import (
    DataFrameMode,
    SimpleTargetProvider,
    _find_flatline_chunks,
    filter_away_flatline_chunks,
)
from openstef_core.datasets import VersionedTimeSeriesDataset


@pytest.mark.parametrize(
    ("benchmark_start_str", "benchmark_end_str", "train_start_str", "expected_valid"),
    [
        pytest.param("2023-01-15", "2023-02-15", "2023-01-01", True, id="valid-time-ranges"),
        pytest.param("2023-01-15", "2023-01-15", "2023-01-01", False, id="invalid-benchmark-end-equals-start"),
    ],
)
def test_temporal_validation(
    benchmark_start_str: str, benchmark_end_str: str, train_start_str: str, expected_valid: bool
):
    """Test that temporal constraints are properly validated."""
    # Arrange
    benchmark_start = datetime.fromisoformat(benchmark_start_str)
    benchmark_end = datetime.fromisoformat(benchmark_end_str)
    train_start = datetime.fromisoformat(train_start_str)

    # Act & Assert
    if expected_valid:
        BenchmarkTarget(
            name="test_target",
            description="Test target",
            latitude=Latitude(52.0),
            longitude=Longitude(5.0),
            limit=100.0,
            benchmark_start=benchmark_start,
            benchmark_end=benchmark_end,
            train_start=train_start,
        )
    else:
        with pytest.raises(ValidationError):
            BenchmarkTarget(
                name="test_target",
                description="Test target",
                latitude=Latitude(52.0),
                longitude=Longitude(5.0),
                limit=100.0,
                benchmark_start=benchmark_start,
                benchmark_end=benchmark_end,
                train_start=train_start,
            )


@pytest.fixture
def test_target() -> BenchmarkTarget:
    """Create a list of test targets."""
    return BenchmarkTarget(
        name="location2",
        description="Test location 2",
        latitude=Latitude(53.0),
        longitude=Longitude(6.0),
        limit=200.0,
        benchmark_start=datetime.fromisoformat("2023-01-15"),
        benchmark_end=datetime.fromisoformat("2023-02-15"),
        train_start=datetime.fromisoformat("2023-01-01"),
    )


def test_get_predictors_for_target(tmp_path: Path, test_target: BenchmarkTarget):
    """Test that predictors are correctly concatenated from multiple sources."""
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    interval = timedelta(hours=1)

    weather = VersionedTimeSeriesDataset.from_dataframe(
        pd.DataFrame({"timestamp": index, "temp": range(3), "available_at": index}), sample_interval=interval
    )
    profiles = VersionedTimeSeriesDataset.from_dataframe(
        pd.DataFrame({"timestamp": index, "prof": range(3), "available_at": index}), sample_interval=interval
    )
    prices = VersionedTimeSeriesDataset.from_dataframe(
        pd.DataFrame({"timestamp": index, "price": range(3), "available_at": index}), sample_interval=interval
    )

    class TestProvider(SimpleTargetProvider[BenchmarkTarget, None]):
        @override
        def get_weather_for_target(self, target: BenchmarkTarget) -> VersionedTimeSeriesDataset:
            return weather

        @override
        def get_profiles(self) -> VersionedTimeSeriesDataset:
            return profiles

        @override
        def get_prices(self) -> VersionedTimeSeriesDataset:
            return prices

    provider = TestProvider(data_dir=tmp_path, use_profiles=True, use_prices=True)

    # Act
    result = provider.get_predictors_for_target(test_target)

    # Assert
    assert isinstance(result, VersionedTimeSeriesDataset)
    assert {"temp", "prof", "price"} <= set(result.feature_names)
    assert len(result.index) == 3


@pytest.mark.parametrize(
    ("dataframe_mode", "expected_backend", "expected_lazy"),
    [
        pytest.param("pandas", "pandas", False, id="pandas"),
        pytest.param("polars", "polars", False, id="polars"),
        pytest.param("polars_scan_collect", "polars", False, id="polars-scan-collect"),
        pytest.param("polars_lazy", "polars", True, id="polars-lazy"),
    ],
)
def test_measurements_and_evaluation_mask_support_dataframe_modes(
    tmp_path: Path,
    test_target: BenchmarkTarget,
    dataframe_mode: DataFrameMode,
    expected_backend: str,
    expected_lazy: bool,
) -> None:
    """Load measurements in each backend mode and return backend-neutral evaluation timestamps."""
    # Arrange
    timestamps = pd.date_range("2023-01-01", periods=3, freq="h")
    measurements = VersionedTimeSeriesDataset.from_dataframe(
        pd.DataFrame({"timestamp": timestamps, "load": [1.0, 2.0, 3.0], "available_at": timestamps}),
        sample_interval=timedelta(hours=1),
    )
    provider = SimpleTargetProvider(
        data_dir=tmp_path,
        measurements_path_template="measurements_{name}.parquet",
        data_sample_interval=timedelta(hours=1),
        dataframe_mode=dataframe_mode,
    )
    measurements_path = provider._get_measurements_path_for_target(test_target)
    measurements_path.parent.mkdir(parents=True, exist_ok=True)
    measurements.to_parquet(measurements_path)
    predictor_paths = [
        (provider._get_weather_path_for_target(test_target), "temperature"),
        (tmp_path / provider.profiles_path, "profile"),
        (tmp_path / provider.prices_path, "price"),
    ]
    for path, feature_name in predictor_paths:
        predictor_dataset = VersionedTimeSeriesDataset.from_dataframe(
            pd.DataFrame({"timestamp": timestamps, feature_name: [1.0, 2.0, 3.0], "available_at": timestamps}),
            sample_interval=timedelta(hours=1),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        predictor_dataset.to_parquet(path)

    # Act
    loaded = provider.get_measurements_for_target(test_target)
    predictors = provider.get_predictors_for_target(test_target)
    evaluation_mask = provider.get_evaluation_mask_for_target(test_target)

    # Assert
    assert all(part.data.implementation.value == expected_backend for part in loaded.data_parts)
    assert all(isinstance(part.data, nw.LazyFrame) is expected_lazy for part in loaded.data_parts)
    assert {"temperature", "profile", "price"} <= set(predictors.feature_names)
    assert all(part.data.implementation.value == expected_backend for part in predictors.data_parts)
    assert all(isinstance(part.data, nw.LazyFrame) is expected_lazy for part in predictors.data_parts)
    assert evaluation_mask == timestamps.to_list()


@pytest.mark.parametrize(
    (
        "values",
        "min_length",
        "threshold",
        "expected",
    ),
    [
        pytest.param(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 6.0, 6.0, 7.0, 8.0],
            3,
            0.1,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, float("nan"), float("nan"), float("nan"), 7.0, 8.0],
            id="flatline-chunk-masked",
        ),
        pytest.param(
            [1.0, 2.0, 3.0, 4.0],
            2,
            0.1,
            [1.0, 2.0, 3.0, 4.0],
            id="no-flatline",
        ),
    ],
)
@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_filter_away_flatline_chunks_expected_series(
    values: list[float],
    min_length: int,
    threshold: float,
    expected: list[float],
    backend: Literal["pandas", "polars"],
) -> None:
    """Compare flatline suppression results across Narwhals backends."""
    # Arrange
    series = nw.new_series("load", values, backend=backend)

    # Act
    filtered = filter_away_flatline_chunks(series, min_length=min_length, threshold=threshold)

    # Assert
    assert filtered.name == series.name
    assert filtered.implementation == series.implementation
    assert filtered.to_list() == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_find_flatline_chunks_matches_existing_detection(backend: Literal["pandas", "polars"]) -> None:
    """Detect the same flatline interval with each Narwhals backend."""
    # Arrange
    measurement_series = nw.new_series(
        "load",
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 6.0, 6.0, 7.0, 8.0],
        backend=backend,
    )

    # Act
    chunks = _find_flatline_chunks(measurement_series, min_length=3, threshold=0.1)

    # Assert
    assert chunks == [(6, 9)]
