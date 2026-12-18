# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for window iteration utilities.

Keep these tests small and deterministic: we only verify the behavior that
matters for production usage ("evaluate one specific window").
"""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from openstef_beam.evaluation.models import Window
from openstef_beam.evaluation.window_iterators import iterate_by_window, iterate_subsets_by_window
from openstef_core.datasets import TimeSeriesDataset


@pytest.fixture
def index() -> list[datetime]:
    start = datetime.fromisoformat("2020-01-01T00:00:00")
    return [start + timedelta(hours=hour) for hour in range(6)]


@pytest.fixture
def window() -> Window:
    return Window(
        lag=timedelta(hours=0),
        size=timedelta(hours=2),
        stride=timedelta(hours=1),
    )


def test_iterate_by_window_returns_expected_windows_when_reference_date_is_none(
    index: list[datetime],
    window: Window,
) -> None:
    # Arrange
    sample_interval = timedelta(hours=1)

    # Act
    windows = list(iterate_by_window(index=index, window=window, sample_interval=sample_interval))

    # Assert
    # index = 00..05, size=2h, stride=1h => ends at 02,03,04,05
    assert len(windows) == 4

    for window_end, window_index in windows:
        start = window_end - window.size
        expected_index = [start + sample_interval * step for step in range(int(window.size / sample_interval))]
        assert window_index == expected_index


def test_iterate_by_window_returns_single_window_when_reference_date_provided(
    index: list[datetime],
    window: Window,
) -> None:
    # Arrange
    sample_interval = timedelta(hours=1)
    reference_date = index[4]  # 2020-01-01 04:00

    # Act
    windows = list(
        iterate_by_window(
            index=index,
            window=window,
            sample_interval=sample_interval,
            reference_date=reference_date,
        )
    )

    # Assert
    assert len(windows) == 1
    window_end, window_index = windows[0]

    start = reference_date - window.size
    expected_index = [start + sample_interval * step for step in range(int(window.size / sample_interval) + 1)]
    assert window_end == reference_date
    assert window_index == expected_index


def test_iterate_by_window_preserves_elapsed_time_across_dst() -> None:
    # Arrange
    timezone = ZoneInfo("Europe/Amsterdam")
    first_timestamp_utc = datetime(2020, 3, 28, 23, tzinfo=UTC)
    index = [(first_timestamp_utc + timedelta(hours=hour)).astimezone(timezone) for hour in range(5)]
    window = Window(lag=timedelta(0), size=timedelta(hours=2), stride=timedelta(hours=1))

    # Act
    windows = list(iterate_by_window(index=index, window=window, sample_interval=timedelta(hours=1)))
    reference_window = list(
        iterate_by_window(
            index=index,
            window=window,
            sample_interval=timedelta(hours=1),
            reference_date=index[-1],
        )
    )

    # Assert
    assert [end for end, _ in windows] == [
        datetime(2020, 3, 29, 3, tzinfo=timezone),
        datetime(2020, 3, 29, 4, tzinfo=timezone),
        datetime(2020, 3, 29, 5, tzinfo=timezone),
    ]
    assert windows[1][1] == [
        datetime(2020, 3, 29, 1, tzinfo=timezone),
        datetime(2020, 3, 29, 3, tzinfo=timezone),
    ]
    assert reference_window == [
        (
            datetime(2020, 3, 29, 5, tzinfo=timezone),
            [
                datetime(2020, 3, 29, 3, tzinfo=timezone),
                datetime(2020, 3, 29, 4, tzinfo=timezone),
                datetime(2020, 3, 29, 5, tzinfo=timezone),
            ],
        )
    ]


@pytest.mark.parametrize("backend", ["pandas", "polars", "polars_lazy"])
def test_iterate_subsets_by_window_preserves_regular_bounds_for_each_backend(backend: str) -> None:
    # Arrange
    timestamps = pd.date_range("2020-01-01T00:00", periods=6, freq="h")
    dataset_timestamps = timestamps.insert(2, timestamps[1] + timedelta(minutes=30))
    if backend == "pandas":
        data = pd.DataFrame({"load": range(len(dataset_timestamps))}, index=dataset_timestamps)
    else:
        polars = pytest.importorskip("polars")
        data = polars.DataFrame(
            {"timestamp": dataset_timestamps.to_pydatetime().tolist(), "load": range(len(dataset_timestamps))}
        )
        if backend == "polars_lazy":
            data = data.lazy()
    subset = TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))
    window = Window(lag=timedelta(0), size=timedelta(hours=2), stride=timedelta(hours=1))

    # Act
    windows = list(iterate_subsets_by_window(subset=subset, window=window))

    # Assert
    expected_windows = list(
        iterate_by_window(
            index=timestamps,
            window=window,
            sample_interval=timedelta(hours=1),
        )
    )
    assert [window_end for window_end, _ in windows] == [window_end for window_end, _ in expected_windows]
    assert [window_subset.index.to_list() for _, window_subset in windows] == [
        window_index for _, window_index in expected_windows
    ]


@pytest.mark.parametrize("backend", ["pandas", "polars", "polars_lazy"])
def test_iterate_subsets_by_window_includes_reference_endpoint_for_each_backend(backend: str) -> None:
    # Arrange
    timestamps = pd.date_range("2020-01-01T00:00", periods=6, freq="h")
    if backend == "pandas":
        data = pd.DataFrame({"load": range(len(timestamps))}, index=timestamps)
    else:
        polars = pytest.importorskip("polars")
        data = polars.DataFrame({"timestamp": timestamps.to_pydatetime().tolist(), "load": range(len(timestamps))})
        if backend == "polars_lazy":
            data = data.lazy()
    subset = TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))
    window = Window(lag=timedelta(0), size=timedelta(hours=2), stride=timedelta(hours=1))

    # Act
    windows = list(
        iterate_subsets_by_window(
            subset=subset,
            window=window,
            reference_date=timestamps[4].to_pydatetime(),
        )
    )

    # Assert
    assert len(windows) == 1
    window_end, window_subset = windows[0]
    assert window_end == timestamps[4].to_pydatetime()
    assert window_subset.index.to_list() == timestamps[2:5].to_list()
