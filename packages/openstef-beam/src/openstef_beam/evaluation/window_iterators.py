# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Window-based iteration utilities for evaluation data segmentation.

Provides functions to create sliding time windows and filter evaluation subsets
across different time dimensions. Enables systematic analysis of model performance
over rolling time periods.
"""

from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta

import narwhals as nw
from narwhals.typing import IntoSeries

from openstef_beam.evaluation.models import Window
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy
from openstef_core.utils import align_datetime


def iterate_by_window(
    index: nw.Series[IntoSeries] | Iterable[datetime],
    window: Window,
    sample_interval: timedelta,
    reference_date: datetime | None = None,
) -> Iterator[tuple[datetime, list[datetime]]]:
    """Yields fixed-size sliding windows over a time series index.

    Guarantees:

    - Windows are aligned to the window stride
    - Windows cover the entire range from index.min() + window.size to index.max()
    - Window timestamps are returned as Python datetimes
    - Window indices include timestamps from (end - window.size) to end (exclusive)

    Args:
        index: Narwhals timestamp Series or iterable of timestamps to create windows from
        window: Window specification with size, stride parameters
        sample_interval: Time interval between consecutive samples
        reference_date: Reference date for single window evaluation. When provided, yields
            a single window based on the reference date instead of all available windows.

    Yields:
        Iterator of (window end time, window timestamps) tuples
    """
    if reference_date is not None:
        end = _shift_datetime(_normalize_datetime(reference_date), -window.lag)
        start = _shift_datetime(end, -window.size)
        yield end, list(_datetime_range(start, end, sample_interval, inclusive_end=True))
        return

    raw_timestamps = index.to_list() if isinstance(index, nw.Series) else list(index)
    timestamps = [_normalize_datetime(timestamp) for timestamp in raw_timestamps]
    if not timestamps:
        return

    first_end = align_datetime(_shift_datetime(min(timestamps), window.size), window.stride, mode="ceil")
    last_end = align_datetime(max(timestamps), window.stride, mode="floor")
    for end in _datetime_range(first_end, last_end, window.stride, inclusive_end=True):
        start = _shift_datetime(end, -window.size)
        yield end, list(_datetime_range(start, end, sample_interval, inclusive_end=False))


def _normalize_datetime(timestamp: datetime) -> datetime:
    return datetime.combine(timestamp.date(), timestamp.time(), tzinfo=timestamp.tzinfo).replace(fold=timestamp.fold)


def _shift_datetime(timestamp: datetime, interval: timedelta) -> datetime:
    if timestamp.tzinfo is None:
        return timestamp + interval
    return (timestamp.astimezone(UTC) + interval).astimezone(timestamp.tzinfo)


def _datetime_range(
    start: datetime,
    end: datetime,
    interval: timedelta,
    *,
    inclusive_end: bool,
) -> Iterator[datetime]:
    if interval <= timedelta(0):
        raise ValueError("The interval must be positive.")

    if start.tzinfo is None:
        current = start
        while current < end or (inclusive_end and current == end):
            yield current
            current += interval
        return

    current_utc = start.astimezone(UTC)
    end_utc = end.astimezone(UTC)
    while current_utc < end_utc or (inclusive_end and current_utc == end_utc):
        yield current_utc.astimezone(start.tzinfo)
        current_utc += interval


def iterate_subsets_by_window[T: TimeSeriesDataset](
    subset: T,
    window: Window,
    reference_date: datetime | None = None,
) -> Iterator[tuple[datetime, T]]:
    """Yields evaluation subsets for each window with sufficient data coverage.

    Guarantees:

    - Windows with coverage less than window.minimum_coverage are skipped
    - Each yielded subset contains only timestamps present in window, ground truth and predictions
    - All yielded subsets maintain the original sample interval

    Args:
        subset: The evaluation subset to iterate over
        window: Window specification with size, stride, and minimum coverage parameters
        reference_date: Reference date for single window evaluation. When provided, yields
            a single windowed subset based on the reference date instead of all available windows.

    Yields:
        Iterator of (window end time, windowed evaluation subset) tuples
    """
    bounds = collect_if_lazy(
        subset.data.select(
            nw.col(subset.index_name).min().alias("window_min"),
            nw.col(subset.index_name).max().alias("window_max"),
        )
    )
    minimum_timestamp = bounds.get_column("window_min").to_list()[0]
    maximum_timestamp = bounds.get_column("window_max").to_list()[0]
    if not isinstance(minimum_timestamp, datetime) or not isinstance(maximum_timestamp, datetime):
        return

    timestamp_bounds = [minimum_timestamp, maximum_timestamp]
    for window_timestamp, window_index in iterate_by_window(
        index=timestamp_bounds,
        window=window,
        sample_interval=subset.sample_interval,
        reference_date=reference_date,
    ):
        window_data = subset.filter_index(window_index)

        # If there is not enough data in the window, then skip it
        window_coverage = window_data.calculate_time_coverage() / window.size
        if window_coverage < window.minimum_coverage:
            continue

        yield (window_timestamp, window_data)


__all__ = [
    "iterate_by_window",
    "iterate_subsets_by_window",
]
