# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Optional pandas interoperability at dataset boundaries."""

from collections.abc import Mapping
from typing import cast

import narwhals as nw
import pandas as pd

from openstef_core.datasets.dataframe import DataFrameType


def indexed_frame_to_narwhals(data: object, timestamp_column: str) -> nw.DataFrame | nw.LazyFrame:
    """Convert a pandas datetime index into an explicit Narwhals timestamp column."""
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"A time-series frame must contain a '{timestamp_column}' column.")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Pandas time-series input must have a DatetimeIndex or an explicit timestamp column.")
    if timestamp_column in data.columns:
        raise ValueError(f"Pandas input cannot contain '{timestamp_column}' as both a column and an index.")

    frame = nw.from_native(data.reset_index(drop=True), eager_only=False)
    timestamps = nw.new_series(timestamp_column, data.index, backend=frame.implementation)
    return frame.with_columns(timestamps)


def frame_to_pandas(
    frame: nw.DataFrame | nw.LazyFrame,
    timestamp_column: str,
    attrs: Mapping[str, object] | None = None,
) -> DataFrameType:
    """Materialize a Narwhals frame as a pandas DataFrame with timestamps as its index."""
    eager_frame = frame.collect() if isinstance(frame, nw.LazyFrame) else frame
    native_frame = eager_frame.to_native()
    if isinstance(native_frame, pd.DataFrame):
        result = native_frame.copy()
    else:
        result = pd.DataFrame(eager_frame.to_dict(as_series=False))
    if timestamp_column in result.columns:
        result = result.set_index(timestamp_column)
    if attrs is not None:
        result.attrs.update(attrs)
    return cast(DataFrameType, result)


__all__ = ["frame_to_pandas", "indexed_frame_to_narwhals"]
