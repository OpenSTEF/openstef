# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Regular time series dataset implementation.

This module provides the TimeSeriesDataset class, which handles time series data
with consistent sampling intervals. It offers basic operations for data access,
persistence, and temporal metadata management.

The implementation ensures data integrity through automatic sorting and provides
convenient methods for saving/loading datasets while preserving all metadata.
"""

import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import ClassVar, Literal, Self, override

import narwhals as nw
import pyarrow.parquet as pq
from narwhals.typing import IntoSeries
from pydantic import FilePath

from openstef_core.datasets.dataframe import (
    DataFrameType,
    FrameInputType,
    collect_if_lazy,
    frame_columns,
    into_narwhals_timeseries,
)
from openstef_core.datasets.dataframe import (
    to_native as to_native_frame,
)
from openstef_core.datasets.mixins import DatasetMixin, TimeSeriesMixin
from openstef_core.datasets.validation import (
    TimeSeriesValidationError,
    validate_datetime_column,
    validate_timedelta_column,
)
from openstef_core.types import AvailableAt, LeadTime
from openstef_core.utils import timedelta_from_isoformat, timedelta_to_isoformat

_logger = logging.getLogger(__name__)
MINIMUM_FREQUENCY_SAMPLES = 2


def _pandas_range_slice(
    frame: nw.DataFrame,
    index_name: str,
    start: datetime | None,
    end: datetime | None,
) -> nw.DataFrame | None:
    import pandas as pd  # noqa: PLC0415

    native_frame = frame.to_native()
    if not isinstance(native_frame, pd.DataFrame):
        return None
    timestamps = native_frame[index_name]
    if not isinstance(timestamps, pd.Series):
        return None

    start_idx = int(timestamps.searchsorted(start, side="left")) if start is not None else 0
    end_idx = int(timestamps.searchsorted(end, side="left")) if end is not None else len(timestamps)
    return nw.from_native(native_frame.iloc[start_idx:end_idx], eager_only=True)


def _polars_range_slice(
    frame: nw.DataFrame,
    index_name: str,
    start: datetime | None,
    end: datetime | None,
) -> nw.DataFrame | None:
    import numpy as np  # noqa: PLC0415
    import polars as pl  # noqa: PLC0415

    timestamps = frame.get_column(index_name).to_native()
    if not isinstance(timestamps, pl.Series):
        return None

    timestamp_values = timestamps.to_numpy()
    if start is not None:
        normalized_start = start.astimezone(UTC).replace(tzinfo=None) if start.tzinfo is not None else start
        start_idx = int(timestamp_values.searchsorted(np.datetime64(normalized_start, "ns"), side="left"))
    else:
        start_idx = 0
    if end is not None:
        normalized_end = end.astimezone(UTC).replace(tzinfo=None) if end.tzinfo is not None else end
        end_idx = int(timestamp_values.searchsorted(np.datetime64(normalized_end, "ns"), side="left"))
    else:
        end_idx = len(timestamps)
    return frame[start_idx:end_idx]


def _eager_range_slice(
    frame: nw.DataFrame,
    index_name: str,
    start: datetime | None,
    end: datetime | None,
) -> nw.DataFrame | None:
    if frame.implementation == nw.Implementation.PANDAS:
        return _pandas_range_slice(frame, index_name, start, end)
    if frame.implementation == nw.Implementation.POLARS:
        return _polars_range_slice(frame, index_name, start, end)
    return None


class TimeSeriesDataset(TimeSeriesMixin, DatasetMixin):
    """A time series dataset with regular sampling intervals and optional versioning.

    This class represents time series data with a consistent sampling interval
    and provides operations for data access, persistence, and filtering. It supports
    both regular time series and versioned datasets where data availability is tracked
    over time through either a horizon column or an available_at column.

    The dataset automatically detects versioning:

    - If a horizon column exists, data is versioned by forecast horizon
    - If an available_at column exists, data is versioned by availability time
    - Otherwise, data is treated as a regular time series

    Columns whose names start with a double underscore (``__``) are treated as
    internal/system columns: they are kept in ``data`` so transforms can pass
    them along, but are excluded from ``feature_names`` so feature-aware
    transforms ignore them.

    The dataset guarantees:

        - Data is sorted by timestamp in ascending order
        - Consistent sampling interval across all data points
        - Timestamps are stored in an explicit column for temporal operations

    Attributes:
        data: Canonical frame with an explicit timestamp column and feature columns.
        horizon_column: Name of the column storing forecast horizons (if versioned by horizon).
        available_at_column: Name of the column storing availability times (if versioned).

    Example:
        Create a simple time series dataset

        >>> import narwhals as nw
        >>> from datetime import datetime, timedelta
        >>> data = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1), datetime(2025, 1, 1, 0, 15), datetime(2025, 1, 1, 0, 30)],
        ...     'temperature': [20.1, 22.3, 21.5],
        ...     'load': [100, 120, 110]
        ... }, backend='polars')
        >>> dataset = TimeSeriesDataset(data, sample_interval=timedelta(minutes=15))
        >>> dataset.feature_names
        ['temperature', 'load']
        >>> dataset.is_versioned
        False

        Create a versioned dataset with horizons

        >>> data_with_horizon = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1), datetime(2025, 1, 1, 1)],
        ...     'load': [100, 120],
        ...     'horizon': [timedelta(hours=1), timedelta(hours=2)]
        ... }, backend='polars')
        >>> dataset = TimeSeriesDataset(data_with_horizon, sample_interval=timedelta(hours=1))
        >>> dataset.is_versioned
        True
        >>> dataset.horizons is not None
        True
    """

    index_name: ClassVar[str] = "timestamp"

    data: nw.DataFrame | nw.LazyFrame
    horizon_column: str
    available_at_column: str

    _sample_interval: timedelta
    _version_column: str | None
    _feature_names: list[str]
    _horizons: list[LeadTime] | None
    _internal_columns: set[str]

    def __init__(
        self,
        data: FrameInputType,
        sample_interval: timedelta = timedelta(minutes=15),
        *,
        horizon_column: str = "horizon",
        available_at_column: str = "available_at",
        is_sorted: bool = False,
        check_frequency: bool = False,
    ) -> None:
        """Initialize a time series dataset.

        The dataset automatically detects whether it's versioned based on column presence:

        - If horizon_column exists: versioned by forecast horizon
        - If available_at_column exists: versioned by availability time
        - Otherwise: regular time series

        Args:
            data: Narwhals-supported native frame, or an existing canonical Narwhals frame.
            sample_interval: Fixed interval between consecutive data points.
            horizon_column: Name of the column storing forecast horizons.
            available_at_column: Name of the column storing availability times.
            is_sorted: Whether the data is sorted by timestamp.
            check_frequency: Whether to check that the data frequency matches sample_interval.

        Raises:
            TypeError: If a timestamp column is missing or versioning columns have incorrect types.
            ValueError: If data frequency does not match sample_interval.
        """
        self.horizon_column = horizon_column
        self.available_at_column = available_at_column
        self._sample_interval = sample_interval
        frame = self._canonicalize(data)
        self.data = frame
        columns = frame_columns(frame)
        self._internal_columns = {column for column in columns if column.startswith("__")}
        self._internal_columns.add(self.index_name)
        self._set_version_metadata(frame, columns)
        self._feature_names = [column for column in columns if column not in self._internal_columns]

        if check_frequency:
            index = self.index
            if len(index) >= MINIMUM_FREQUENCY_SAMPLES and not self.frequency_matches(index):
                msg = f"Data frequency does not match the sample_interval ({sample_interval})."
                raise ValueError(msg)

        if not is_sorted:
            sort_columns = [self.index_name]
            descending = [False]
            if self._version_column is not None:
                sort_columns.append(self._version_column)
                descending.append(self._version_column == self.available_at_column)
            self.data = frame.sort(by=sort_columns, descending=descending)

    @property
    @override
    def index(self) -> nw.Series[IntoSeries]:
        timestamps = collect_if_lazy(self.data.select(nw.col(self.index_name)))
        return timestamps.get_column(self.index_name)

    @property
    @override
    def sample_interval(self) -> timedelta:
        return self._sample_interval

    @property
    @override
    def feature_names(self) -> list[str]:
        return self._feature_names

    @property
    @override
    def is_versioned(self) -> bool:
        return self._version_column is not None

    @property
    def horizons(self) -> list[LeadTime] | None:
        """Get the list of forecast horizons present in the dataset.

        Returns:
            List of unique forecast horizons if the dataset is versioned by horizons,
            None otherwise.
        """
        return self._horizons

    @classmethod
    def _canonicalize(cls, data: FrameInputType) -> nw.DataFrame | nw.LazyFrame:
        """Normalize timestamp storage to a regular Narwhals column."""
        frame, index_column = into_narwhals_timeseries(data)
        if index_column != cls.index_name:
            frame = frame.rename({index_column: cls.index_name})
        return frame

    def _set_version_metadata(
        self,
        frame: nw.DataFrame | nw.LazyFrame,
        columns: list[str],
    ) -> None:
        """Populate version columns, horizons, and validation metadata."""
        if self.horizon_column in columns:
            horizon_dtype = (
                frame.collect_schema()[self.horizon_column]
                if isinstance(frame, nw.LazyFrame)
                else frame.get_column(self.horizon_column).dtype
            )
            validate_timedelta_column(horizon_dtype, self.horizon_column)
            self._version_column = self.horizon_column
            self._internal_columns.add(self.horizon_column)
            unique_horizons = collect_if_lazy(frame.select(nw.col(self.horizon_column).unique()))
            horizon_values = unique_horizons.get_column(self.horizon_column).to_list()
            self._horizons = list({LeadTime(value=value) for value in horizon_values})
        elif self.available_at_column in columns:
            available_at_dtype = (
                frame.collect_schema()[self.available_at_column]
                if isinstance(frame, nw.LazyFrame)
                else frame.get_column(self.available_at_column).dtype
            )
            validate_datetime_column(available_at_dtype, self.available_at_column)
            self._version_column = self.available_at_column
            self._internal_columns.add(self.available_at_column)
            self._horizons = None
        else:
            self._version_column = None
            self._horizons = None

    @property
    def available_at_series(self) -> nw.Series[IntoSeries] | None:
        """Get the availability times as a Narwhals Series.

        Returns:
            Series containing availability times in timestamp row order if versioned,
            None for non-versioned datasets.
        """
        if self._version_column is None:
            return None
        timestamp = nw.col(self.index_name)
        if self._version_column == self.available_at_column:
            available_at = nw.col(self.available_at_column)
        else:
            available_at = timestamp - nw.col(self.horizon_column)
        values = collect_if_lazy(self.data.select(available_at.alias(self.available_at_column)))
        return values.get_column(self.available_at_column)

    @property
    def lead_time_series(self) -> nw.Series[IntoSeries] | None:
        """Get the lead times as a Narwhals Series.

        Lead time is the gap between when data became available and the timestamp.

        Returns:
            Series containing lead times in timestamp row order if versioned,
            None for non-versioned datasets.
        """
        if self._version_column is None:
            return None
        if self._version_column == self.horizon_column:
            lead_time = nw.col(self.horizon_column)
        else:
            lead_time = nw.col(self.index_name) - nw.col(self.available_at_column)
        values = collect_if_lazy(self.data.select(lead_time.alias(self.horizon_column)))
        return values.get_column(self.horizon_column)

    def _copy_with_data(self, data: FrameInputType) -> Self:
        # Fast way to copy self with new data and skipping validation since invariants are preserved.
        new_instance = object.__new__(self.__class__)
        new_instance.__dict__.update(self.__dict__)
        if isinstance(data, (nw.DataFrame, nw.LazyFrame)):
            frame = data
        else:
            frame, index_column = into_narwhals_timeseries(data)
            if index_column != self.index_name:
                frame = frame.rename({index_column: self.index_name})
        new_instance.data = frame
        columns = frame_columns(frame)
        new_instance._internal_columns = self._internal_columns | {  # noqa: SLF001
            column for column in columns if column.startswith("__")
        }
        new_instance._feature_names = [col for col in columns if col not in new_instance._internal_columns]  # noqa: SLF001
        return new_instance

    @override
    def filter_by_range(self, start: datetime | None = None, end: datetime | None = None) -> Self:
        if start is None and end is None:
            return self

        if isinstance(self.data, nw.DataFrame):
            data_filtered = _eager_range_slice(self.data, self.index_name, start, end)
            if data_filtered is not None:
                return self._copy_with_data(data=data_filtered)

        condition = nw.lit(value=True)
        if start is not None:
            condition = condition & (nw.col(self.index_name) >= start)
        if end is not None:
            condition = condition & (nw.col(self.index_name) < end)
        data_filtered = self.data.filter(condition)
        return self._copy_with_data(data=data_filtered)

    def filter_by_range_and_available_before(
        self,
        start: datetime | None,
        end: datetime | None,
        available_before: datetime,
    ) -> Self:
        """Filter by time window and availability while copying the dataset once."""
        if start is None and end is None:
            return self.filter_by_available_before(available_before)
        if self._version_column is None:
            return self.filter_by_range(start, end)

        if isinstance(self.data, nw.DataFrame):
            data_window = _eager_range_slice(self.data, self.index_name, start, end)
            if data_window is not None:
                available_at = (
                    nw.col(self.available_at_column)
                    if self._version_column == self.available_at_column
                    else nw.col(self.index_name) - nw.col(self.horizon_column)
                )
                return self._copy_with_data(data=data_window.filter(available_at <= available_before))

        condition = nw.lit(value=True)
        if start is not None:
            condition = condition & (nw.col(self.index_name) >= start)
        if end is not None:
            condition = condition & (nw.col(self.index_name) < end)
        available_at = (
            nw.col(self.available_at_column)
            if self._version_column == self.available_at_column
            else nw.col(self.index_name) - nw.col(self.horizon_column)
        )
        condition = condition & (available_at <= available_before)
        return self._copy_with_data(data=self.data.filter(condition))

    @override
    def filter_by_available_before(self, available_before: datetime) -> Self:
        if self._version_column is None:
            return self
        available_at = (
            nw.col(self.available_at_column)
            if self._version_column == self.available_at_column
            else nw.col(self.index_name) - nw.col(self.horizon_column)
        )
        data_filtered = self.data.filter(available_at <= available_before)
        return self._copy_with_data(data=data_filtered)

    @override
    def filter_by_available_at(self, available_at: AvailableAt) -> Self:
        if self._version_column is None:
            return self
        timestamp = nw.col(self.index_name)
        reference = timestamp
        if available_at.tzinfo is not None:
            reference = timestamp.dt.convert_time_zone(str(available_at.tzinfo))
        cutoff = reference.dt.truncate("1d") + timedelta(
            days=available_at.day_offset,
            hours=available_at.time_of_day.hour,
            minutes=available_at.time_of_day.minute,
        )
        available_at_expression = (
            nw.col(self.available_at_column)
            if self._version_column == self.available_at_column
            else timestamp - nw.col(self.horizon_column)
        )
        if available_at.tzinfo is not None:
            available_at_expression = available_at_expression.dt.convert_time_zone(str(available_at.tzinfo))
        data_filtered = self.data.filter(available_at_expression <= cutoff)
        return self._copy_with_data(data=data_filtered)

    @override
    def filter_by_lead_time(self, lead_time: LeadTime) -> Self:
        if self._version_column is None:
            return self
        lead_time_expression = (
            nw.col(self.horizon_column)
            if self._version_column == self.horizon_column
            else nw.col(self.index_name) - nw.col(self.available_at_column)
        )
        data_filtered = self.data.filter(lead_time_expression >= lead_time.value)
        return self._copy_with_data(data=data_filtered)

    @override
    def select_version(self) -> Self:
        if self._version_column is None:
            return self

        if isinstance(self.data, nw.LazyFrame):
            selected_version_column = "__selected_version__"
            while selected_version_column in frame_columns(self.data):
                selected_version_column = f"_{selected_version_column}"
            selected_version = (
                nw.col(self._version_column).min()
                if self._version_column == self.horizon_column
                else nw.col(self._version_column).max()
            )
            selected_versions = self.data.group_by(self.index_name).agg(selected_version.alias(selected_version_column))
            data_selected = self.data.join(selected_versions, on=self.index_name, how="left").filter(
                nw.col(self._version_column) == nw.col(selected_version_column)
            )
            data_selected = data_selected.drop([self._version_column, selected_version_column]).unique(
                subset=[self.index_name], keep="any"
            )
        else:
            data_selected = self.data.unique(subset=[self.index_name], keep="first").drop(self._version_column)
        data_selected = data_selected.sort(self.index_name)
        result = self._copy_with_data(data=data_selected)
        result._horizons = None  # noqa: SLF001 - Clear out all versioning metadata
        result._version_column = None  # noqa: SLF001 - Clear out all versioning metadata
        return result

    def filter_index(self, mask: nw.Series[IntoSeries] | Iterable[datetime]) -> Self:
        """Filter dataset to include only timestamps present in the mask.

        Returns:
            New dataset containing only rows with timestamps in the mask.
        """
        timestamps = mask.to_list() if isinstance(mask, nw.Series) else list(mask)
        data_filtered = self.data.filter(nw.col(self.index_name).is_in(timestamps))

        return self._copy_with_data(data=data_filtered)

    def select_horizon(self, horizon: LeadTime) -> Self:
        """Select data for a specific forecast horizon.

        Args:
            horizon: The forecast horizon to filter the dataset by.

        Returns:
            A new TimeSeriesDataset instance containing only data for the specified horizon.
        """
        if self.horizons is None:
            return self

        lead_time_expression = (
            nw.col(self.horizon_column)
            if self._version_column == self.horizon_column
            else nw.col(self.index_name) - nw.col(self.available_at_column)
        )
        data_selected = self.data.filter(lead_time_expression == horizon.value)
        return self._copy_with_data(data=data_selected)

    def to_native(self, *, collect: bool = False) -> DataFrameType:
        """Convert the canonical frame to the native backend used at construction.

        Set ``collect`` to materialize a lazy Polars frame before conversion.
        """
        frame = collect_if_lazy(self.data) if collect else self.data
        return to_native_frame(frame)

    def to_pandas(self, *, attrs: Mapping[str, object] | None = None) -> DataFrameType:
        """Convert the dataset to a pandas DataFrame with metadata stored in attrs.

        Stores sample_interval, available_at_column, and horizon_column in the
        DataFrame's attrs dictionary for later reconstruction.

        Returns:
            DataFrame with dataset data and metadata in attrs.
        """
        from openstef_core.datasets.pandas_adapter import frame_to_pandas

        metadata = {
            "sample_interval": timedelta_to_isoformat(self.sample_interval),
            "available_at_column": self.available_at_column,
            "horizon_column": self.horizon_column,
        }
        if attrs is not None:
            metadata.update(attrs)
        return frame_to_pandas(self.data, self.index_name, metadata)

    @override
    def to_parquet(self, path: FilePath) -> None:
        frame = collect_if_lazy(self.data)
        table = frame.to_arrow()
        metadata = dict(table.schema.metadata or {})
        metadata[b"openstef.dataset"] = json.dumps(
            {
                "sample_interval": timedelta_to_isoformat(self.sample_interval),
                "available_at_column": self.available_at_column,
                "horizon_column": self.horizon_column,
            }
        ).encode("utf-8")
        pq.write_table(table.replace_schema_metadata(metadata), path)

    @override
    @classmethod
    def read_parquet(
        cls,
        path: FilePath,
        *,
        sample_interval: timedelta | None = None,
        timestamp_column: str = "timestamp",
        available_at_column: str = "available_at",
        horizon_column: str = "horizon",
        backend: Literal["pandas", "polars"] = "polars",
        lazy: bool = False,
    ) -> Self:
        if lazy and backend != "polars":
            raise ValueError("Lazy Parquet reading requires the Polars backend.")
        metadata = pq.read_schema(path).metadata or {}
        dataset_metadata = json.loads(metadata.get(b"openstef.dataset", b"{}"))
        frame = nw.scan_parquet(path, backend="polars") if lazy else nw.read_parquet(path, backend=backend)
        if timestamp_column not in frame_columns(frame):
            raise TimeSeriesValidationError(f"Parquet file must contain a '{timestamp_column}' column.")
        if timestamp_column != cls.index_name:
            frame = frame.rename({timestamp_column: cls.index_name})

        if sample_interval is None:
            stored_sample_interval = dataset_metadata.get("sample_interval")
            if stored_sample_interval is None:
                _logger.warning("Parquet file does not contain 'sample_interval' metadata. Using 15 minutes.")
                sample_interval = timedelta(minutes=15)
            else:
                sample_interval = timedelta_from_isoformat(stored_sample_interval)

        return cls(
            data=frame,
            sample_interval=sample_interval,
            available_at_column=dataset_metadata.get("available_at_column", available_at_column),
            horizon_column=dataset_metadata.get("horizon_column", horizon_column),
        )

    def select_features(self, feature_names: list[str]) -> "TimeSeriesDataset":
        """Select a subset of features from the dataset.

        Args:
            feature_names: List of feature column names to retain in the dataset.

        Returns:
            A new TimeSeriesDataset instance containing only the specified features.
        """
        frame, index_column = self.data, self.index_name
        columns_to_select = [index_column, *feature_names]
        if self._version_column is not None:
            columns_to_select.append(self._version_column)
        data_selected = frame.select(columns_to_select)
        return self._copy_with_data(data=data_selected)

    def copy_with(self, data: FrameInputType, *, is_sorted: bool = False) -> Self:
        """Create a copy of the dataset with new data.

        Args:
            data: New DataFrame to use for the dataset.
            is_sorted: Whether the new data is already sorted by timestamp.

        Returns:
            New TimeSeriesDataset instance with the provided data and same metadata.
        """
        dataset = self._copy_with_data(data=data)
        if is_sorted:
            return dataset
        sort_columns = [self.index_name]
        descending = [False]
        if self._version_column is not None:
            sort_columns.append(self._version_column)
            descending.append(self._version_column == self.available_at_column)
        dataset.data = dataset.data.sort(by=sort_columns, descending=descending)
        return dataset

    @staticmethod
    def _infer_frequency(index: nw.Series[IntoSeries]) -> timedelta:
        """Infer the most common interval between distinct timestamps.

        This is permissive of missing chunks of data, unlike fixed-frequency inference.

        Args:
            index: The timestamp series to inspect.

        Returns:
            The most common interval between timestamps.

        Raises:
            ValueError: If the index has fewer than 2 timestamps.
        """
        minimum_required_length = 2
        timestamps = sorted(set(index.to_list()))
        if len(timestamps) < minimum_required_length:
            raise ValueError("Cannot infer frequency from an index with fewer than 2 timestamps.")

        deltas = [right - left for left, right in pairwise(timestamps)]
        counts = Counter(deltas)
        return min(counts, key=lambda delta: (-counts[delta], delta))

    def frequency_matches(self, index: nw.Series[IntoSeries]) -> bool:
        """Check if the frequency of the data matches the model frequency.

        Args:
            index: Timestamp values to check.

        Returns:
            bool: True if the frequencies match, False otherwise.
        """
        return self._infer_frequency(index) == self.sample_interval


def validate_horizons_present(dataset: TimeSeriesDataset, horizons: list[LeadTime]) -> None:
    """Validate that the specified forecast horizons are present in the dataset.

    Args:
        dataset: The time series dataset to validate.
        horizons: List of forecast horizons to check for presence in the dataset.

    Raises:
        TimeSeriesValidationError: If any of the specified horizons are not present.
    """
    if dataset.horizons is None and len(horizons) == 1:
        return  # Non-versioned dataset can satisfy single-horizon requests

    available_horizons = set(dataset.horizons or [])
    missing_horizons = [h for h in horizons if h not in available_horizons]
    if missing_horizons:
        raise TimeSeriesValidationError("Missing forecast horizons: " + ", ".join(map(str, missing_horizons)))


__all__ = ["TimeSeriesDataset", "validate_horizons_present"]
