# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for VersionedTimeSeriesDataset parquet serialization."""

from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Literal

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets import TimeSeriesDataset, VersionedTimeSeriesDataset, validate_horizons_present
from openstef_core.datasets.dataframe import collect_if_lazy
from openstef_core.exceptions import TimeSeriesValidationError
from openstef_core.testing import create_timeseries_dataset
from openstef_core.types import AvailableAt, LeadTime


@pytest.fixture
def dataset_part_a() -> TimeSeriesDataset:
    return create_timeseries_dataset(
        feature_a=[20.0, 22.0, 24.0, 23.0],
        available_ats=pd.to_datetime(
            [
                "2023-01-01T10:05:00",
                "2023-01-01T11:05:00",
                "2023-01-01T12:05:00",
                "2023-01-01T13:05:00",
            ]
        ),
        index=pd.to_datetime(
            [
                "2023-01-01T10:00:00",
                "2023-01-01T11:00:00",
                "2023-01-01T12:00:00",
                "2023-01-01T13:00:00",
            ]
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def dataset_part_b() -> TimeSeriesDataset:
    return create_timeseries_dataset(
        feature_b=[100.0, 120.0, 110.0, 105.0, 125.0],
        available_ats=pd.to_datetime(
            [
                "2023-01-01T10:10:00",
                "2023-01-01T11:10:00",
                "2023-01-01T12:10:00",
                "2023-01-01T13:10:00",
                "2023-01-01T14:15:00",
            ]
        ),
        index=pd.to_datetime(
            [
                "2023-01-01T10:00:00",
                "2023-01-01T11:00:00",
                "2023-01-01T12:00:00",
                "2023-01-01T13:00:00",
                "2023-01-01T14:00:00",  # Additional timestamp with delayed availability
            ]
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def versioned_dataset() -> VersionedTimeSeriesDataset:
    index = pd.to_datetime(
        [
            "2023-01-01T10:00:00",
            "2023-01-01T10:00:00",
            "2023-01-01T11:00:00",
            "2023-01-01T11:00:00",
            "2023-01-01T12:00:00",
            "2023-01-01T12:00:00",
            "2023-01-01T13:00:00",
            "2023-01-01T14:00:00",
        ]
    )

    part_a = create_timeseries_dataset(
        index=index,
        available_ats=pd.to_datetime(
            [
                "2023-01-01T10:20:00",
                "2023-01-01T10:05:00",
                "2023-01-01T11:30:00",
                "2023-01-01T11:12:00",
                "2023-01-01T12:45:00",
                "2023-01-01T12:10:00",
                "2023-01-01T13:15:00",
                "2023-01-01T14:20:00",
            ]
        ),
        feature_a=[100, 150, 200, 250, 275, 300, 330, 360],
    )

    part_b = create_timeseries_dataset(
        index=index,
        available_ats=pd.to_datetime(
            [
                "2023-01-01T10:40:00",
                "2023-01-01T10:18:00",
                "2023-01-01T11:50:00",
                "2023-01-01T11:22:00",
                "2023-01-01T12:20:00",
                "2023-01-01T12:08:00",
                "2023-01-01T13:10:00",
                "2023-01-01T14:12:00",
            ]
        ),
        feature_b=[1.0, 1.6, 2.0, 2.6, 3.2, 3.8, 4.2, 4.8],
    )

    return VersionedTimeSeriesDataset([part_a, part_b])


def test_initialization_with_multiple_parts(dataset_part_a: TimeSeriesDataset, dataset_part_b: TimeSeriesDataset):
    # Act
    dataset = VersionedTimeSeriesDataset([dataset_part_a, dataset_part_b])

    # Assert
    assert len(dataset.data_parts) == 2
    assert dataset.sample_interval == timedelta(hours=1)
    assert sorted(dataset.feature_names) == ["feature_a", "feature_b"]
    assert isinstance(dataset.index, nw.Series)
    assert len(dataset.index) == 5  # Union of both parts' indices


def test_from_dataframe_accepts_explicit_custom_timestamp_column():
    timestamps = [datetime(2025, 1, 1, hour=10), datetime(2025, 1, 1, hour=11)]
    data = pl.DataFrame(
        {
            "valid_time": timestamps,
            "available_at": [timestamp + timedelta(minutes=5) for timestamp in timestamps],
            "load": [100.0, 110.0],
        }
    )

    dataset = VersionedTimeSeriesDataset.from_dataframe(
        data,
        sample_interval=timedelta(hours=1),
        timestamp_column="valid_time",
    )

    assert dataset.index.to_list() == timestamps
    assert dataset.data_parts[0].data.columns == ["timestamp", "available_at", "load"]


def test_concat_left_and_inner_modes_use_timestamp_values(
    dataset_part_a: TimeSeriesDataset, dataset_part_b: TimeSeriesDataset
):
    first = VersionedTimeSeriesDataset([dataset_part_b])
    second = VersionedTimeSeriesDataset([dataset_part_a])

    left = VersionedTimeSeriesDataset.concat([first, second], mode="left")
    inner = VersionedTimeSeriesDataset.concat([first, second], mode="inner")

    assert left.index.to_list() == dataset_part_b.index.to_list()
    assert inner.index.to_list() == dataset_part_a.index.to_list()


def test_select_version_normalizes_mixed_timestamp_precision():
    timestamp = datetime(2025, 1, 1, tzinfo=UTC)
    available_at = timestamp + timedelta(minutes=5)
    microsecond_part = TimeSeriesDataset(
        pl.DataFrame(
            {
                "timestamp": pl.Series("timestamp", [timestamp], dtype=pl.Datetime("us", "UTC")),
                "available_at": pl.Series("available_at", [available_at], dtype=pl.Datetime("us", "UTC")),
                "load": [100.0],
            }
        ),
        sample_interval=timedelta(hours=1),
    )
    nanosecond_part = TimeSeriesDataset(
        pl.DataFrame(
            {
                "timestamp": pl.Series("timestamp", [timestamp], dtype=pl.Datetime("ns", "UTC")),
                "available_at": pl.Series("available_at", [available_at], dtype=pl.Datetime("ns", "UTC")),
                "temperature": [20.0],
            }
        ),
        sample_interval=timedelta(hours=1),
    )
    versioned_dataset = VersionedTimeSeriesDataset.concat(
        [VersionedTimeSeriesDataset([microsecond_part]), VersionedTimeSeriesDataset([nanosecond_part])],
        mode="left",
    )

    snapshot = versioned_dataset.select_version().to_native()

    assert snapshot.get_column("load").to_list() == [100.0]
    assert snapshot.get_column("temperature").to_list() == [20.0]


def test_initialization_with_empty_parts():
    # Act & Assert
    with pytest.raises(TimeSeriesValidationError, match="At least one data part must be provided"):
        VersionedTimeSeriesDataset([])


def test_initialization_with_mismatched_sample_intervals(
    dataset_part_a: TimeSeriesDataset, dataset_part_b: TimeSeriesDataset
):
    # Arrange
    dataset_part_b._sample_interval = timedelta(minutes=30)  # Different interval

    # Act & Assert
    with pytest.raises(TimeSeriesValidationError, match="Datasets have different sample intervals"):
        VersionedTimeSeriesDataset([dataset_part_a, dataset_part_b])


def test_initialization_with_overlapping_features(dataset_part_a: TimeSeriesDataset):
    # Act & Assert
    with pytest.raises(TimeSeriesValidationError, match="Datasets have overlapping feature names"):
        VersionedTimeSeriesDataset([dataset_part_a, dataset_part_a])


@pytest.mark.parametrize("backend", ["pandas", "polars", "polars_lazy"], ids=["pandas", "polars", "polars_lazy"])
def test_filter_by_range(versioned_dataset: VersionedTimeSeriesDataset, backend: str):
    """Filter dataset to a specific timestamp window."""
    # Arrange
    dataset = versioned_dataset
    if backend != "pandas":
        parts = []
        for part in versioned_dataset.data_parts:
            data = pl.from_pandas(part.data.to_native())
            if backend == "polars_lazy":
                data = data.lazy()
            parts.append(TimeSeriesDataset(data=data, sample_interval=part.sample_interval))
        dataset = VersionedTimeSeriesDataset(parts)
    start = pd.Timestamp("2023-01-01T10:00:00")
    end = pd.Timestamp("2023-01-01T13:00:00")

    # Act
    filtered = dataset.filter_by_range(start=start, end=end)
    filtered_parts = [collect_if_lazy(part.data) for part in filtered.data_parts]

    # Assert - keeps 10:00-12:00 window, retaining both versions per timestamp in lead-time order
    np.testing.assert_array_equal(filtered_parts[0].get_column("feature_a").to_list(), [100, 150, 200, 250, 275, 300])
    np.testing.assert_array_equal(filtered_parts[1].get_column("feature_b").to_list(), [1.0, 1.6, 2.0, 2.6, 3.2, 3.8])


def test_filter_by_available_before(versioned_dataset: VersionedTimeSeriesDataset):
    """Filter dataset based on absolute availability cut-off."""
    # Arrange
    cutoff = pd.Timestamp("2023-01-01T12:30:00")

    # Act
    filtered = versioned_dataset.filter_by_available_before(cutoff)

    # Assert - drops forecasts arriving after 12:30 (feature_a value 275 and later)
    np.testing.assert_array_equal(filtered.data_parts[0].data["feature_a"].to_list(), [100, 150, 200, 250, 300])
    np.testing.assert_array_equal(filtered.data_parts[1].data["feature_b"].to_list(), [1.0, 1.6, 2.0, 2.6, 3.2, 3.8])


@pytest.mark.parametrize("backend", ["pandas", "polars", "polars_lazy"], ids=["pandas", "polars", "polars_lazy"])
def test_filter_by_range_and_available_before_matches_chained_filters(
    versioned_dataset: VersionedTimeSeriesDataset,
    backend: str,
):
    # Arrange
    dataset = versioned_dataset
    if backend != "pandas":
        parts = []
        for part in versioned_dataset.data_parts:
            data = pl.from_pandas(part.data.to_native())
            if backend == "polars_lazy":
                data = data.lazy()
            parts.append(TimeSeriesDataset(data=data, sample_interval=part.sample_interval))
        dataset = VersionedTimeSeriesDataset(parts)
    start = pd.Timestamp("2023-01-01T10:00:00")
    end = pd.Timestamp("2023-01-01T13:00:00")
    available_before = pd.Timestamp("2023-01-01T12:30:00")
    expected = dataset.filter_by_range(start, end).filter_by_available_before(available_before)

    # Act
    actual = dataset.filter_by_range_and_available_before(start, end, available_before)

    # Assert
    assert actual.index.to_list() == expected.index.to_list()
    for actual_part, expected_part in zip(actual.data_parts, expected.data_parts, strict=True):
        actual_frame = collect_if_lazy(actual_part.data)
        expected_frame = collect_if_lazy(expected_part.data)
        assert actual_frame.columns == expected_frame.columns
        for column in actual_frame.columns:
            assert actual_frame.get_column(column).to_list() == expected_frame.get_column(column).to_list()


def test_filter_by_available_at(versioned_dataset: VersionedTimeSeriesDataset):
    """Filter dataset using relative availability definition."""
    # Arrange
    available_at = AvailableAt(day_offset=0, time_of_day=time(13, 0))

    # Act
    filtered = versioned_dataset.filter_by_available_at(available_at)

    # Assert - keeps forecasts available before 13:00 while retaining both versions per timestamp
    np.testing.assert_array_equal(filtered.data_parts[0].data["feature_a"].to_list(), [100, 150, 200, 250, 275, 300])
    np.testing.assert_array_equal(filtered.data_parts[1].data["feature_b"].to_list(), [1.0, 1.6, 2.0, 2.6, 3.2, 3.8])


def test_filter_by_lead_time(versioned_dataset: VersionedTimeSeriesDataset):
    """Filter dataset based on latest permissible lead time."""
    # Act
    filtered = versioned_dataset.filter_by_lead_time(lead_time=LeadTime(timedelta(minutes=-10)))

    # Assert - keeps only data with lead_time >= -10 minutes (available at or before 10 minutes after timestamp)
    # Part A: row 1 (10:00/10:05, lead=-5min) and row 5 (12:00/12:10, lead=-10min) → values 150, 300
    # Part B: row 5 (12:00/12:08, lead=-8min) and row 6 (13:00/13:10, lead=-10min) → values 3.8, 4.2
    assert filtered.data_parts[0].data["feature_a"].to_list() == [150, 300]
    assert filtered.data_parts[1].data["feature_b"].to_list() == [3.8, 4.2]


def test_select_version(versioned_dataset: VersionedTimeSeriesDataset):
    """Select latest available version across all data parts."""
    # Act
    selected = versioned_dataset.select_version()

    # Assert - older forecasts (100, 200, 275 for feature_a) are dropped in favor of fresher updates
    native_selected = nw.from_native(selected.to_native(collect=True))
    assert native_selected.get_column("timestamp").to_list() == versioned_dataset.index.to_list()
    assert sorted(selected.feature_names) == ["feature_a", "feature_b"]
    np.testing.assert_array_equal(native_selected.get_column("feature_a").to_list(), [100, 200, 275, 330, 360])
    np.testing.assert_array_equal(native_selected.get_column("feature_b").to_list(), [1.0, 2.0, 3.2, 4.2, 4.8])
    assert not selected.is_versioned


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_select_version_preserves_polars_backend_and_laziness(lazy: bool):
    timestamps = [datetime(2025, 1, 1, hour, tzinfo=UTC) for hour in range(2)]
    versioned_timestamps = [timestamp for timestamp in timestamps for _ in range(2)]
    available_at = [timestamp + timedelta(minutes=minutes) for timestamp in timestamps for minutes in (5, 10)]
    part_a = pl.DataFrame(
        {
            "timestamp": versioned_timestamps,
            "available_at": available_at,
            "feature_a": [1.0, 2.0, 3.0, 4.0],
        }
    )
    part_b = pl.DataFrame(
        {
            "timestamp": versioned_timestamps,
            "available_at": available_at,
            "feature_b": [5.0, 6.0, 7.0, 8.0],
        }
    )
    if lazy:
        part_a = part_a.lazy()
        part_b = part_b.lazy()

    versioned = VersionedTimeSeriesDataset(
        [
            TimeSeriesDataset(part_a, sample_interval=timedelta(hours=1)),
            TimeSeriesDataset(part_b, sample_interval=timedelta(hours=1)),
        ]
    )

    selected = versioned.select_version()

    assert isinstance(selected.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_data = selected.to_native()
    assert isinstance(native_data, pl.LazyFrame if lazy else pl.DataFrame)
    materialized = native_data.collect() if lazy else native_data
    assert materialized.columns.count("timestamp") == 1
    assert materialized.get_column("feature_a").to_list() == [2.0, 4.0]
    assert materialized.get_column("feature_b").to_list() == [6.0, 8.0]


def test_to_horizons_returns_expected_labels_when_splitting_versions():
    """Verify that to_horizons slices forecasts at requested lead times."""
    # Arrange - dataset with clearly differentiated horizons encoded in string labels
    timestamps = pd.date_range("2025-01-01T10:00:00", periods=4, freq="1h")
    index = pd.DatetimeIndex(timestamps.tolist() * 3, name="timestamp")
    available_ats = pd.to_datetime(
        [ts - pd.Timedelta(hours=1) for ts in timestamps]
        + [ts - pd.Timedelta(hours=2) for ts in timestamps]
        + [ts - pd.Timedelta(hours=24) for ts in timestamps]
    )
    feature_values = [
        "short_h1",
        "short_h2",
        "short_h3",
        "short_h4",
        "medium_h1",
        "medium_h2",
        "medium_h3",
        "medium_h4",
        "long_h1",
        "long_h2",
        "long_h3",
        "long_h4",
    ]
    sample_interval = timedelta(hours=1)
    dataset = VersionedTimeSeriesDataset(
        [
            create_timeseries_dataset(
                index=index,
                available_ats=available_ats,
                feature=feature_values,
                sample_interval=sample_interval,
            )
        ]
    )

    horizons = [
        LeadTime.from_string("PT1H"),
        LeadTime.from_string("PT2H"),
        LeadTime.from_string("PT24H"),
    ]

    # Act
    horizon_dataset = dataset.to_horizons(horizons)

    # Assert - dataset stays versioned with all timestamps represented per horizon
    assert isinstance(horizon_dataset, TimeSeriesDataset)
    assert horizon_dataset.sample_interval == sample_interval
    assert horizon_dataset.is_versioned
    horizon_data = horizon_dataset.to_native(collect=True)
    assert len(horizon_data) == len(horizons) * 4
    assert set(horizon_data["horizon"].unique()) == {h.value for h in horizons}

    expected_labels = {
        horizons[0]: "short",
        horizons[1]: "medium",
        horizons[2]: "long",
    }
    for horizon, label in expected_labels.items():
        # Assert - only matching horizon rows remain after filtering and version selection
        horizon_mask = horizon_data["horizon"] == horizon.value
        values = horizon_data.loc[horizon_mask, "feature"].tolist()
        assert values == [f"{label}_h{i}" for i in range(1, 5)]


def test_filter_by_available_before_realistic_energy_forecasting_scenario():
    """Integration-style check using realistic forecast and actual availability patterns."""
    # Arrange - simulate hourly forecasts ready 30 minutes ahead and actuals with 1-hour delay
    timestamps = pd.date_range("2023-01-01T10:00:00", periods=6, freq="1h")
    forecast_part = create_timeseries_dataset(
        index=timestamps,
        available_ats=timestamps - pd.Timedelta(minutes=30),
        forecast=[100, 95, 105, 110, 98, 102],
    )
    actual_part = create_timeseries_dataset(
        index=timestamps,
        available_ats=timestamps + pd.Timedelta(hours=1),
        actual=[102, 97, 108, 107, 96, 104],
    )
    dataset = VersionedTimeSeriesDataset([forecast_part, actual_part])

    # Act - select what is known by noon
    available_before_noon = pd.Timestamp("2023-01-01T12:00:00")
    available_at_noon = dataset.filter_by_available_before(available_before_noon).select_version()

    # Assert - full horizon preserved while later forecasts remain NaN
    available_data = available_at_noon.to_native(collect=True)
    assert len(available_data) == 6
    assert available_data["forecast"].iloc[:3].notna().all()
    assert available_data["forecast"].iloc[3:].isna().all()

    # Assert - first two actuals are available (delivered by 11:00 and 12:00), later ones still pending
    assert available_data["actual"].iloc[:2].notna().all()
    assert available_data["actual"].iloc[2:].isna().all()


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_parquet_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Literal["pandas", "polars"]):
    """Test that parquet roundtrip preserves data, structure, and version selection."""
    # Arrange - weather and load data with different availability times
    weather_data = pd.DataFrame(
        {
            "temperature": [20.0, 21.5, 19.0],
            "wind_speed": [5.0, 6.2, 4.8],
            "available_at": pd.date_range("2025-01-01T10:05", periods=3, freq="1h"),
        },
        index=pd.date_range("2025-01-01T10:00", periods=3, freq="1h"),
    )
    load_data = pd.DataFrame(
        {
            "load": [100.0, 110.0, 105.0],
            "available_at": pd.date_range("2025-01-02T10:05", periods=3, freq="1h"),
        },
        index=pd.date_range("2025-01-01T10:00", periods=3, freq="1h"),
    )

    original = VersionedTimeSeriesDataset(
        data_parts=[
            TimeSeriesDataset(weather_data, sample_interval=timedelta(hours=1)),
            TimeSeriesDataset(load_data, sample_interval=timedelta(hours=1)),
        ]
    )

    # Act
    parquet_path = tmp_path / "versioned_dataset.parquet"
    original.to_parquet(parquet_path)
    loaded = VersionedTimeSeriesDataset.read_parquet(parquet_path, backend=backend)

    collect_calls = 0
    original_collect = pl.LazyFrame.collect

    def track_collect(frame: pl.LazyFrame) -> pl.DataFrame:
        nonlocal collect_calls
        collect_calls += 1
        return original_collect(frame)

    monkeypatch.setattr(pl.LazyFrame, "collect", track_collect)
    lazy_loaded = VersionedTimeSeriesDataset.read_parquet(parquet_path, lazy=True)
    lazy_concatenated = VersionedTimeSeriesDataset.concat(
        [
            VersionedTimeSeriesDataset(data_parts=[lazy_loaded.data_parts[0]]),
            VersionedTimeSeriesDataset(data_parts=[lazy_loaded.data_parts[1]]),
        ],
        mode="left",
    )

    # Assert - metadata preserved
    assert loaded.sample_interval == original.sample_interval
    assert loaded.is_versioned == original.is_versioned
    assert loaded.feature_names == original.feature_names
    assert len(loaded.data_parts) == len(original.data_parts)
    assert all(part.data.implementation.value == backend for part in loaded.data_parts)
    assert all(isinstance(part.data, nw.LazyFrame) for part in lazy_loaded.data_parts)
    assert collect_calls == 0

    # Assert - each part's data preserved
    monkeypatch.setattr(pl.LazyFrame, "collect", original_collect)
    for orig_part, loaded_part in zip(original.data_parts, loaded.data_parts, strict=True):
        assert loaded_part.feature_names == orig_part.feature_names
        assert loaded_part.sample_interval == orig_part.sample_interval
        loaded_frame = nw.from_native(loaded_part.to_native(collect=True))
        original_frame = nw.from_native(orig_part.to_native(collect=True))
        assert loaded_frame.to_dict(as_series=False) == original_frame.to_dict(as_series=False)

    lazy_snapshot = lazy_concatenated.select_version()
    assert isinstance(lazy_snapshot.data, nw.LazyFrame)
    assert lazy_snapshot.data.collect().to_dict(as_series=False) == loaded.select_version().data.to_dict(as_series=False)


def test_validate_horizons_present_raises_when_requested_horizon_missing():
    """validate_horizons_present flags horizons absent from the dataset.

    Regression test: the check previously compared the requested horizons
    against themselves, so a missing horizon was never detected.
    """
    # Arrange - a horizon-versioned dataset that provides PT1H, PT2H and PT24H
    timestamps = pd.date_range("2025-01-01T10:00:00", periods=4, freq="1h")
    index = pd.DatetimeIndex(timestamps.tolist() * 3, name="timestamp")
    available_ats = pd.to_datetime(
        [ts - pd.Timedelta(hours=1) for ts in timestamps]
        + [ts - pd.Timedelta(hours=2) for ts in timestamps]
        + [ts - pd.Timedelta(hours=24) for ts in timestamps]
    )
    dataset = VersionedTimeSeriesDataset(
        [
            create_timeseries_dataset(
                index=index,
                available_ats=available_ats,
                feature=[float(i) for i in range(12)],
                sample_interval=timedelta(hours=1),
            )
        ]
    )
    present = [
        LeadTime.from_string("PT1H"),
        LeadTime.from_string("PT2H"),
        LeadTime.from_string("PT24H"),
    ]
    horizon_dataset = dataset.to_horizons(present)
    assert horizon_dataset.horizons is not None
    assert set(horizon_dataset.horizons) == set(present)

    # Act / Assert - a horizon the dataset does not provide is reported as missing
    missing = LeadTime.from_string("PT48H")
    with pytest.raises(TimeSeriesValidationError, match="Missing forecast horizons"):
        validate_horizons_present(horizon_dataset, [present[0], missing])

    # Act / Assert - requesting only horizons that exist does not raise
    validate_horizons_present(horizon_dataset, [present[0]])
    validate_horizons_present(horizon_dataset, present)


def test_validate_horizons_present_allows_single_horizon_for_non_versioned_dataset():
    """A non-versioned dataset (horizons is None) can satisfy a single-horizon request."""
    dataset = create_timeseries_dataset(
        index=pd.date_range("2025-01-01T10:00:00", periods=4, freq="1h"),
        feature=[1.0, 2.0, 3.0, 4.0],
        sample_interval=timedelta(hours=1),
    )
    assert dataset.horizons is None
    validate_horizons_present(dataset, [LeadTime.from_string("PT1H")])
