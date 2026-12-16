# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Internal adapters for pandas and Polars dataframe inputs."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

import narwhals as nw
import pandas as pd

if TYPE_CHECKING:
    import polars as pl

    DataFrameType: TypeAlias = pd.DataFrame | pl.DataFrame | pl.LazyFrame
    SeriesType: TypeAlias = pd.Series | pl.Series | pl.LazyFrame
else:
    DataFrameType: TypeAlias = object
    SeriesType: TypeAlias = object


def into_narwhals(data: DataFrameType) -> nw.DataFrame | nw.LazyFrame:
    """Wrap a supported native dataframe without changing its execution mode."""
    return cast("nw.DataFrame | nw.LazyFrame", nw.from_native(data, eager_only=False))


def into_narwhals_timeseries(data: DataFrameType) -> tuple[nw.DataFrame | nw.LazyFrame, str]:
    """Expose a time-series timestamp as a Narwhals column while preserving pandas' native index."""
    frame = into_narwhals(data)
    if not isinstance(data, pd.DataFrame):
        return frame, "timestamp"

    index_column = "__narwhals_timestamp__"
    while index_column in frame.columns:
        index_column = f"_{index_column}"
    timestamp = nw.new_series(index_column, data.index, backend=frame.implementation)
    return frame.with_columns(timestamp), index_column


def collect_if_lazy(frame: nw.DataFrame | nw.LazyFrame) -> nw.DataFrame:
    """Collect a lazy frame when callers explicitly need its values."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def frame_columns(frame: nw.DataFrame | nw.LazyFrame) -> list[str]:
    """Return frame columns without triggering Polars lazy-schema warnings."""
    return list(frame.collect_schema()) if isinstance(frame, nw.LazyFrame) else frame.columns


def hstack_columns(data: DataFrameType, columns: Mapping[str, Sequence[object]]) -> DataFrameType:
    """Append row-aligned columns while preserving the input backend and laziness."""
    frame = into_narwhals(data)
    is_lazy = isinstance(frame, nw.LazyFrame)
    frame = collect_if_lazy(frame)
    series = [nw.new_series(name, values, backend=frame.implementation) for name, values in columns.items()]
    result = frame.with_columns(series)
    if is_lazy:
        result = result.lazy()
    return to_native(result)


def to_native(frame: nw.DataFrame | nw.LazyFrame) -> DataFrameType:
    """Return a Narwhals frame in its original native dataframe implementation."""
    return cast("DataFrameType", frame.to_native())


def to_native_timeseries(
    data: DataFrameType, frame: nw.DataFrame | nw.LazyFrame, index_column: str
) -> DataFrameType:
    """Convert a Narwhals time-series frame back without changing a pandas index."""
    if isinstance(data, pd.DataFrame):
        timestamps = frame.get_column(index_column).to_list()
        try:
            index = pd.DatetimeIndex(timestamps, name="timestamp", freq=data.index.freq)
        except ValueError:
            index = pd.DatetimeIndex(timestamps, name="timestamp")
        frame = frame.drop(index_column)
        native_frame = cast("pd.DataFrame", to_native(frame))
        native_frame.index = index
        return native_frame
    return to_native(frame)


__all__ = [
    "DataFrameType",
    "SeriesType",
    "collect_if_lazy",
    "frame_columns",
    "hstack_columns",
    "into_narwhals",
    "into_narwhals_timeseries",
    "to_native",
    "to_native_timeseries",
]
