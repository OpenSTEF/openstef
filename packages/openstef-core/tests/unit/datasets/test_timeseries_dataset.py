# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for TimeSeriesDataset parquet serialization."""

from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import narwhals as nw
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets.dataframe import collect_if_lazy, hstack_columns
from openstef_core.datasets.timeseries_dataset import TimeSeriesDataset
from openstef_core.exceptions import InvalidColumnTypeError
from openstef_core.testing import create_timeseries_dataset
from openstef_core.types import AvailableAt, LeadTime


@pytest.fixture
def simple_dataset() -> TimeSeriesDataset:
    return TimeSeriesDataset(
        data=pd.DataFrame(
            data={
                "timestamp": pd.to_datetime(
                    [
                        "2023-01-01T10:00:00",
                        "2023-01-01T11:00:00",
                        "2023-01-01T12:00:00",
                        "2023-01-01T13:00:00",
                        "2023-01-01T14:00:00",
                        "2023-01-01T14:00:00",
                    ]
                ),
                "available_at": pd.to_datetime(
                    [
                        "2023-01-01T09:50:00",  # lead time = 10:00 - 09:50 = +10min
                        "2023-01-01T10:55:00",  # lead time = 11:00 - 10:55 = +5min
                        "2023-01-01T12:10:00",  # lead time = 12:00 - 12:10 = -10min
                        "2023-01-01T13:20:00",  # lead time = 13:00 - 13:20 = -20min
                        "2023-01-01T14:15:00",  # lead time = 14:00 - 14:15 = -15min
                        "2023-01-01T14:30:00",  # lead time = 14:00 - 14:30 = -30min
                    ]
                ),
                "value1": [10, 20, 30, 40, 50, 55],  # 55 should override 50 for 14:00
            },
        ),
        sample_interval=timedelta(hours=1),
    )


def test_copy_with_tracks_new_internal_columns_without_mutating_source() -> None:
    # Arrange
    timestamps = pd.date_range("2025-01-01", periods=2, freq="h")
    dataset = TimeSeriesDataset(
        data=pd.DataFrame({"timestamp": timestamps, "value": [1.0, 2.0]}),
        sample_interval=timedelta(hours=1),
    )
    copied_data = dataset.data.with_columns(nw.lit(True).alias("__internal_flag"))

    # Act
    copied = dataset.copy_with(data=copied_data, is_sorted=True)

    # Assert
    assert dataset.feature_names == ["value"]
    assert copied.feature_names == ["value"]


@pytest.mark.parametrize(
    ("horizons_input", "expected_horizons"),
    [
        pytest.param(
            [timedelta(hours=1), timedelta(hours=1), timedelta(hours=2), timedelta(hours=2)],
            [LeadTime(timedelta(hours=1)), LeadTime(timedelta(hours=2))],
            id="multiple_unique_horizons",
        ),
        pytest.param(
            [timedelta(hours=3)] * 4,
            [LeadTime(timedelta(hours=3))],
            id="single_unique_horizon",
        ),
    ],
)
def test_horizons_property_parses_correctly(horizons_input: list[timedelta], expected_horizons: list[LeadTime]):
    """Horizons property returns unique LeadTime objects parsed from horizon column."""
    # Arrange
    index = pd.to_datetime(["2023-01-01T10:00:00", "2023-01-01T11:00:00", "2023-01-01T12:00:00", "2023-01-01T13:00:00"])
    horizons_series = pd.Series(horizons_input, index=index)
    dataset = create_timeseries_dataset(
        values=[10, 20, 30, 40],
        index=index,
        horizons=horizons_series,
    )

    # Act
    parsed_horizons = dataset.horizons

    # Assert - horizons property contains unique LeadTime objects in sorted order
    assert parsed_horizons is not None
    assert len(parsed_horizons) == len(expected_horizons)
    assert set(parsed_horizons) == set(expected_horizons)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(
    ("version_column", "invalid_value", "expected_type"),
    [
        pytest.param("horizon", 1, "timedelta", id="horizon"),
        pytest.param("available_at", "not-a-datetime", "datetime", id="available_at"),
    ],
)
def test_version_column_dtype_is_validated_for_polars(
    lazy: bool,
    version_column: str,
    invalid_value: int | str,
    expected_type: str,
) -> None:
    # Arrange
    timestamps = [datetime(2025, 1, 1, tzinfo=UTC)]
    frame = pl.DataFrame({"timestamp": timestamps, "load": [1.0], version_column: [invalid_value]})
    data = frame.lazy() if lazy else frame

    # Act & Assert
    with pytest.raises(InvalidColumnTypeError, match=expected_type):
        TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))


@pytest.mark.parametrize("backend", ["pandas", "polars", "polars_lazy"], ids=["pandas", "polars", "polars_lazy"])
@pytest.mark.parametrize(
    ("start", "end", "expected_values"),
    [
        (datetime.fromisoformat("2023-01-01T10:00:00"), datetime.fromisoformat("2023-01-01T13:00:00"), [10, 20, 30]),
        (None, datetime.fromisoformat("2023-01-01T13:00:00"), [10, 20, 30]),
        (datetime.fromisoformat("2023-01-01T11:00:00"), None, [20, 30, 40, 55, 50]),
    ],
)
def test_filter_by_range(
    simple_dataset: TimeSeriesDataset,
    backend: str,
    start: datetime | None,
    end: datetime | None,
    expected_values: list[int],
):
    # Arrange
    data = simple_dataset.data.to_native()
    if backend != "pandas":
        data = pl.from_pandas(data)
        if backend == "polars_lazy":
            data = data.lazy()
    dataset = TimeSeriesDataset(data=data, sample_interval=simple_dataset.sample_interval)

    # Act
    filtered = dataset.filter_by_range(start, end)

    # Assert
    assert collect_if_lazy(filtered.data).get_column("value1").to_list() == expected_values


@pytest.mark.parametrize(
    ("available_before", "expected_values"),
    [
        (datetime.fromisoformat("2023-01-01T12:15:00"), [10, 20, 30]),
        (datetime.fromisoformat("2023-01-01T14:15:00"), [10, 20, 30, 40, 50]),
        (datetime.fromisoformat("2023-01-01T14:30:00"), [10, 20, 30, 40, 55, 50]),
    ],
)
def test_filter_by_available_before(
    simple_dataset: TimeSeriesDataset, available_before: datetime, expected_values: list[int]
):
    # Act
    filtered = simple_dataset.filter_by_available_before(available_before)

    # Assert
    assert list(filtered.data["value1"]) == expected_values


@pytest.mark.parametrize(
    ("available_at", "expected_values"),
    [
        (AvailableAt(day_offset=0, time_of_day=time(13, 0)), [10, 20, 30]),
        (AvailableAt(day_offset=0, time_of_day=time(15, 0)), [10, 20, 30, 40, 55, 50]),
    ],
)
def test_filter_by_available_at(
    simple_dataset: TimeSeriesDataset, available_at: AvailableAt, expected_values: list[int]
):
    # Act
    filtered = simple_dataset.filter_by_available_at(available_at)

    # Assert
    assert list(filtered.data["value1"]) == expected_values


def test_filter_by_available_at_dst_aware():
    """Cutoff shifts by 1h across CET→CEST transition (2026-03-29)."""

    available_at = AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("Europe/Amsterdam"))

    dataset = TimeSeriesDataset(
        data=pd.DataFrame(
            data={
                "timestamp": pd.to_datetime(
                    [
                        "2026-03-29T12:00:00+00:00",
                        "2026-03-30T12:00:00+00:00",
                    ]
                ),
                "available_at": pd.to_datetime(
                    [
                        "2026-03-28T04:30:00+00:00",  # before cutoff 05:00 UTC → kept
                        "2026-03-29T04:30:00+00:00",  # after  cutoff 04:00 UTC → filtered
                    ]
                ),
                "value": [1, 2],
            },
        ),
        sample_interval=timedelta(hours=24),
    )

    filtered = dataset.filter_by_available_at(available_at)

    assert list(filtered.data["value"]) == [1]


@pytest.mark.parametrize(
    ("lead_time", "expected_values"),
    [
        # Keep rows where lead_time >= -15min: keeps +10min, +5min, -10min, -15min but NOT -20min, -30min
        (LeadTime(timedelta(minutes=-15)), [10, 20, 30, 50]),
        # Keep rows where lead_time >= 0min: keeps only +10min, +5min (positive lead times)
        (LeadTime(timedelta(minutes=0)), [10, 20]),
        # Keep rows where lead_time >= +6min: keeps only +10min
        (LeadTime(timedelta(minutes=6)), [10]),
    ],
)
def test_filter_by_lead_time(simple_dataset: TimeSeriesDataset, lead_time: LeadTime, expected_values: list[int]):
    # Act
    filtered = simple_dataset.filter_by_lead_time(lead_time)

    # Assert
    assert list(filtered.data["value1"]) == expected_values


def test_select_version(simple_dataset: TimeSeriesDataset):
    # Act
    selected = simple_dataset.select_version()

    # Assert
    assert list(selected.data["value1"]) == [10, 20, 30, 40, 55]
    assert "available_at" not in selected.data.columns
    assert not selected.is_versioned


@pytest.fixture
def empty_dataset() -> TimeSeriesDataset:
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {
                "timestamp": pd.Series([], dtype="datetime64[ns, UTC]"),
                "value1": pd.Series([], dtype="float64"),
                "available_at": pd.Series([], dtype="datetime64[ns, UTC]"),
            },
        ),
        sample_interval=timedelta(hours=1),
    )


def test_select_version_empty(empty_dataset: TimeSeriesDataset):
    # Act
    selected = empty_dataset.select_version()

    # Assert
    assert len(selected.data) == 0
    assert not selected.is_versioned


def test_available_at_and_lead_time_series_equivalence():
    # Arrange
    index = pd.to_datetime(["2023-01-01T10:00:00", "2023-01-01T11:00:00"])
    available_at_dataset = create_timeseries_dataset(
        values=[10, 20],
        index=index,
        available_ats=cast(pd.Series, index) - timedelta(hours=5),
    )

    horizon_dataset = create_timeseries_dataset(
        values=[10, 20],
        index=index,
        horizons=pd.to_timedelta([5, 5], unit="h"),  # type: ignore
    )

    # Assert
    assert available_at_dataset.available_at_series is not None
    assert horizon_dataset.available_at_series is not None
    assert available_at_dataset.lead_time_series is not None
    assert horizon_dataset.lead_time_series is not None

    assert available_at_dataset.available_at_series.to_list() == horizon_dataset.available_at_series.to_list()
    assert available_at_dataset.lead_time_series.to_list() == horizon_dataset.lead_time_series.to_list()


@pytest.mark.parametrize(
    ("horizon", "expected_values"),
    [
        pytest.param(
            LeadTime(timedelta(hours=1)),
            [10, 20, 30, 40, 50, 55],
            id="select_1h_horizon",
        ),
        pytest.param(
            LeadTime(timedelta(hours=2)),
            [],
            id="select_2h_horizon_no_match",
        ),
    ],
)
def test_select_horizon(horizon: LeadTime, expected_values: list[int]):
    """Filter dataset to include only data for a specific forecast horizon."""
    # Arrange
    index = pd.to_datetime(
        [
            "2023-01-01T10:00:00",
            "2023-01-01T11:00:00",
            "2023-01-01T12:00:00",
            "2023-01-01T13:00:00",
            "2023-01-01T14:00:00",
            "2023-01-01T14:00:00",
        ]
    )
    horizons = pd.Series([timedelta(hours=1)] * 6, index=index)
    dataset = create_timeseries_dataset(
        value1=[10, 20, 30, 40, 50, 55],
        index=index,
        horizons=horizons,
    )

    # Act
    selected = dataset.select_horizon(horizon)

    # Assert - selected dataset contains only rows matching the horizon
    assert list(selected.data["value1"]) == expected_values


def test_select_horizon__no_horizons():
    """Return original dataset when it has no horizons column."""
    # Arrange
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2023-01-01T10:00:00", "2023-01-01T11:00:00", "2023-01-01T12:00:00"]),
            "value1": [10, 20, 30],
            "available_at": pd.to_datetime(["2023-01-01T10:15:00", "2023-01-01T11:15:00", "2023-01-01T12:15:00"]),
        },
    )
    dataset = TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))

    # Act
    selected = dataset.select_horizon(LeadTime(timedelta(hours=1)))

    # Assert - returns the same dataset when no horizons exist
    assert list(selected.data["value1"]) == [10, 20, 30]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_timeseries_dataset_sorts_polars_data_and_preserves_backend(lazy: bool):
    # Arrange
    polars_data = pl.DataFrame(
        {
            "timestamp": [datetime(2025, 1, 1, 2, tzinfo=UTC), datetime(2025, 1, 1, 1, tzinfo=UTC)],
            "load": [2.0, 1.0],
        }
    )
    data = polars_data.lazy() if lazy else polars_data

    # Act
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    # Assert
    assert isinstance(dataset.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_data = dataset.to_native()
    assert isinstance(native_data, pl.LazyFrame if lazy else pl.DataFrame)
    sorted_data = native_data.collect() if lazy else native_data
    assert sorted_data.get_column("timestamp").to_list() == [
        datetime(2025, 1, 1, 1, tzinfo=UTC),
        datetime(2025, 1, 1, 2, tzinfo=UTC),
    ]
    assert dataset.feature_names == ["load"]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_timeseries_dataset_filters_polars_without_eager_collection(lazy: bool):
    # Arrange
    polars_data = pl.DataFrame(
        {
            "timestamp": [
                datetime(2025, 1, 1, 1, tzinfo=UTC),
                datetime(2025, 1, 1, 2, tzinfo=UTC),
                datetime(2025, 1, 1, 3, tzinfo=UTC),
            ],
            "load": [1.0, 2.0, 3.0],
        }
    )
    data = polars_data.lazy() if lazy else polars_data
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    # Act
    filtered = dataset.filter_by_range(
        start=datetime(2025, 1, 1, 2, tzinfo=UTC),
        end=datetime(2025, 1, 1, 4, tzinfo=UTC),
    )

    # Assert
    assert isinstance(filtered.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_data = filtered.to_native()
    assert isinstance(native_data, pl.LazyFrame if lazy else pl.DataFrame)
    filtered_data = native_data.collect() if lazy else native_data
    assert filtered_data.get_column("load").to_list() == [2.0, 3.0]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_hstack_columns_preserves_polars_backend(lazy: bool):
    # Arrange
    data = pl.DataFrame(
        {"timestamp": [datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 2, tzinfo=UTC)], "load": [1.0, 2.0]}
    )
    if lazy:
        data = data.lazy()

    # Act
    result = hstack_columns(data, {"feature": [10.0, 20.0]})

    # Assert
    assert isinstance(result, pl.LazyFrame if lazy else pl.DataFrame)
    result_data = result.collect() if lazy else result
    assert result_data.get_column("feature").to_list() == [10.0, 20.0]


def test_hstack_columns_does_not_collect_lazy_input():
    # Arrange
    input_collected = False

    def mark_collected(frame: pl.DataFrame) -> pl.DataFrame:
        nonlocal input_collected
        input_collected = True
        return frame

    data = pl.DataFrame({"timestamp": [datetime(2025, 1, 1, tzinfo=UTC)], "load": [1.0]}).lazy().map_batches(
        mark_collected
    )

    # Act
    result = hstack_columns(data, {"feature": [10.0]})

    # Assert
    assert isinstance(result, pl.LazyFrame)
    assert not input_collected


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_parquet_roundtrip(tmp_path: Path, backend: Literal["pandas", "polars"]):
    """Test that parquet roundtrip preserves data, metadata, and versioning information."""
    # Arrange - create dataset with available_at versioning
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01T10:00", periods=3, freq="1h"),
            "temperature": [20.0, 21.5, 19.0],
            "wind_speed": [5.0, 6.2, 4.8],
            "load": [100.0, 110.0, 105.0],
            "available_at": pd.date_range("2025-01-01T10:05", periods=3, freq="1h"),
        },
    )
    original = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    # Act
    parquet_path = tmp_path / "timeseries_dataset.parquet"
    original.to_parquet(parquet_path)
    loaded = TimeSeriesDataset.read_parquet(parquet_path, backend=backend)
    lazy_loaded = TimeSeriesDataset.read_parquet(parquet_path, lazy=True)

    # Assert - metadata preserved
    assert loaded.sample_interval == original.sample_interval
    assert loaded.is_versioned == original.is_versioned
    assert loaded.horizon_column == original.horizon_column
    assert loaded.available_at_column == original.available_at_column
    assert loaded.feature_names == original.feature_names
    assert loaded.data.implementation.value == backend
    assert isinstance(lazy_loaded.data, nw.LazyFrame)

    # Assert - data preserved
    assert loaded.data.to_dict(as_series=False) == original.data.to_dict(as_series=False)
    assert lazy_loaded.data.collect().to_dict(as_series=False) == original.data.to_dict(as_series=False)
