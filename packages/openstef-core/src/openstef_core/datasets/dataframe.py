# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Adapters for native and Narwhals dataframe inputs."""

from collections.abc import Mapping, Sequence
from typing import cast

import narwhals as nw
from narwhals.typing import Frame, IntoFrame, IntoSeries

type DataFrameType = Frame | IntoFrame
type SeriesType = nw.Series[IntoSeries] | IntoSeries
type FrameInputType = Frame | IntoFrame


def into_narwhals(data: FrameInputType) -> nw.DataFrame | nw.LazyFrame:
    """Return a supported dataframe as a Narwhals frame without changing its execution mode."""
    if isinstance(data, (nw.DataFrame, nw.LazyFrame)):
        return data
    return cast("nw.DataFrame | nw.LazyFrame", nw.from_native(data, eager_only=False))


def into_narwhals_timeseries(data: FrameInputType) -> tuple[nw.DataFrame | nw.LazyFrame, str]:
    """Return a time-series frame whose timestamps are stored in a regular column."""
    frame = into_narwhals(data)
    if "timestamp" not in frame_columns(frame):
        if type(data).__module__.split(".", maxsplit=1)[0] != "pandas":
            raise ValueError("A time-series frame must contain a 'timestamp' column.")
        from openstef_core.datasets.pandas_adapter import indexed_frame_to_narwhals

        frame = indexed_frame_to_narwhals(data, "timestamp")
    return frame, "timestamp"


def collect_if_lazy(frame: nw.DataFrame | nw.LazyFrame) -> nw.DataFrame:
    """Collect a lazy frame when callers explicitly need its values."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def frame_columns(frame: nw.DataFrame | nw.LazyFrame) -> list[str]:
    """Return frame columns without triggering Polars lazy-schema warnings."""
    return list(frame.collect_schema()) if isinstance(frame, nw.LazyFrame) else frame.columns


def hstack_columns(data: FrameInputType, columns: Mapping[str, Sequence[object]]) -> FrameInputType:
    """Append row-aligned columns while preserving the input backend and laziness."""
    frame = into_narwhals(data)
    series = [nw.new_series(name, values, backend=frame.implementation) for name, values in columns.items()]
    result = frame.with_columns(series)
    return result if isinstance(data, (nw.DataFrame, nw.LazyFrame)) else to_native(result)


def to_native(frame: nw.DataFrame | nw.LazyFrame) -> DataFrameType:
    """Return a Narwhals frame in its original native dataframe implementation."""
    return cast("DataFrameType", frame.to_native())


def to_native_timeseries(data: FrameInputType, frame: nw.DataFrame | nw.LazyFrame, index_column: str) -> FrameInputType:
    """Return a transformed frame in its original native backend."""
    del data, index_column
    return to_native(frame)


__all__ = [
    "DataFrameType",
    "FrameInputType",
    "SeriesType",
    "collect_if_lazy",
    "frame_columns",
    "hstack_columns",
    "into_narwhals",
    "into_narwhals_timeseries",
    "to_native",
    "to_native_timeseries",
]
