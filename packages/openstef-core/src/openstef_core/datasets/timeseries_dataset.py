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

import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import ClassVar, Concatenate, Self, cast, override

import narwhals as nw
import pandas as pd
from pydantic import FilePath

from openstef_core.datasets.dataframe import (
    DataFrameType,
    FrameInputType,
    collect_if_lazy,
    frame_columns,
    into_narwhals,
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
        - DateTime index for temporal operations

    Attributes:
        data: DataFrame containing the time series data indexed by timestamp.
        horizon_column: Name of the column storing forecast horizons (if versioned by horizon).
        available_at_column: Name of the column storing availability times (if versioned).

    Example:
        Create a simple time series dataset

        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> data = pd.DataFrame({
        ...     'temperature': [20.1, 22.3, 21.5],
        ...     'load': [100, 120, 110]
        ... }, index=pd.date_range('2025-01-01', periods=3, freq='15min'))
        >>> dataset = TimeSeriesDataset(data, sample_interval=timedelta(minutes=15))
        >>> dataset.feature_names
        ['temperature', 'load']
        >>> dataset.is_versioned
        False

        Create a versioned dataset with horizons

        >>> data_with_horizon = pd.DataFrame({
        ...     'load': [100, 120],
        ...     'horizon': pd.to_timedelta(['1h', '2h'])
        ... }, index=pd.date_range('2025-01-01', periods=2, freq='1h'))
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
    _timestamp_in_index: bool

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
            data: Native pandas or Polars frame, or an existing canonical Narwhals frame.
            sample_interval: Fixed interval between consecutive data points.
            horizon_column: Name of the column storing forecast horizons.
            available_at_column: Name of the column storing availability times.
            is_sorted: Whether the data is sorted by timestamp.
            check_frequency: Whether to check that the data frequency matches sample_interval.

        Raises:
            TypeError: If a pandas input lacks a DatetimeIndex, a timestamp column is missing, or versioning
                columns have incorrect types.
            ValueError: If data frequency does not match sample_interval.
        """
        self.horizon_column = horizon_column
        self.available_at_column = available_at_column
        self._sample_interval = sample_interval
        frame, self._timestamp_in_index = self._canonicalize(data)
        self.data = frame
        columns = frame_columns(frame)
        self._internal_columns = {column for column in columns if column.startswith("__")}
        self._internal_columns.add(self.index_name)
        self._set_version_metadata(data, frame, columns)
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
    def index(self) -> pd.DatetimeIndex:
        if isinstance(self.data, pd.DataFrame):
            return cast(pd.DatetimeIndex, self.data.index)

        timestamps = collect_if_lazy(self.data.select(nw.col(self.index_name)))
        return pd.DatetimeIndex(timestamps.get_column(self.index_name).to_list(), name=self.index_name)

    @property
    def timestamp_in_index(self) -> bool:
        """Whether native pandas output restores timestamps as the index."""
        return self._timestamp_in_index

    @timestamp_in_index.setter
    def timestamp_in_index(self, value: bool) -> None:
        self._timestamp_in_index = value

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
    def _canonicalize(cls, data: FrameInputType) -> tuple[nw.DataFrame | nw.LazyFrame, bool]:
        """Normalize timestamp storage while recording the pandas output convention."""
        if isinstance(data, pd.DataFrame):
            if not isinstance(data.index, pd.DatetimeIndex):
                raise TypeError("Data index must be a pandas DatetimeIndex.")
            if cls.index_name in data.columns:
                msg = "Pandas input cannot contain a 'timestamp' feature column when its index is the timestamp."
                raise TypeError(msg)
            data.index.name = cls.index_name
            frame, index_column = into_narwhals_timeseries(data)
            return frame.rename({index_column: cls.index_name}), True

        frame = into_narwhals(data)
        if cls.index_name not in frame_columns(frame):
            msg = f"Input frame must contain a '{cls.index_name}' column."
            raise TypeError(msg)
        return frame, False

    def _set_version_metadata(
        self,
        data: FrameInputType,
        frame: nw.DataFrame | nw.LazyFrame,
        columns: list[str],
    ) -> None:
        """Populate version columns, horizons, and validation metadata."""
        if self.horizon_column in columns:
            if isinstance(data, pd.DataFrame):
                validate_timedelta_column(data[self.horizon_column])
            self._version_column = self.horizon_column
            self._internal_columns.add(self.horizon_column)
            unique_horizons = collect_if_lazy(frame.select(nw.col(self.horizon_column).unique()))
            horizon_values = unique_horizons.get_column(self.horizon_column).to_list()
            self._horizons = list({LeadTime(value=value) for value in horizon_values})
        elif self.available_at_column in columns:
            if isinstance(data, pd.DataFrame):
                validate_datetime_column(data[self.available_at_column])
            self._version_column = self.available_at_column
            self._internal_columns.add(self.available_at_column)
            self._horizons = None
        else:
            self._version_column = None
            self._horizons = None

    @property
    def available_at_series(self) -> pd.Series | None:
        """Get the availability times as a pandas Series.

        Returns:
            Series containing availability times indexed by timestamp if versioned,
            None for non-versioned datasets.
        """
        if self._version_column is None:
            return None
        timestamp = nw.col(self.index_name)
        if self._version_column == self.available_at_column:
            available_at = nw.col(self.available_at_column)
        else:
            available_at = timestamp - nw.col(self.horizon_column)
        values = collect_if_lazy(self.data.select(timestamp, available_at.alias("__available_at__")))
        index = pd.DatetimeIndex(values.get_column(self.index_name).to_list(), name=self.index_name)
        return pd.Series(values.get_column("__available_at__").to_list(), index=index, name=self.available_at_column)

    @property
    def lead_time_series(self) -> pd.Series | None:
        """Get the lead times as a pandas Series.

        Lead time is the gap between when data became available and the timestamp.

        Returns:
            Series containing lead times indexed by timestamp if versioned,
            None for non-versioned datasets.
        """
        if self._version_column is None:
            return None
        if self._version_column == self.horizon_column:
            lead_time = nw.col(self.horizon_column)
        else:
            lead_time = nw.col(self.index_name) - nw.col(self.available_at_column)
        values = collect_if_lazy(self.data.select(nw.col(self.index_name), lead_time.alias("__lead_time__")))
        index = pd.DatetimeIndex(values.get_column(self.index_name).to_list(), name=self.index_name)
        return pd.Series(values.get_column("__lead_time__").to_list(), index=index, name=self.horizon_column)

    def _copy_with_data(self, data: FrameInputType) -> Self:
        # Fast way to copy self with new data and skipping validation since invariants are preserved.
        new_instance = object.__new__(self.__class__)
        new_instance.__dict__.update(self.__dict__)
        if isinstance(data, (nw.DataFrame, nw.LazyFrame)):
            frame = data
        elif isinstance(data, pd.DataFrame) and self.index_name in data.columns:
            frame = into_narwhals(data.reset_index(drop=True))
        else:
            frame, index_column = into_narwhals_timeseries(data)
            if index_column != self.index_name:
                frame = frame.rename({index_column: self.index_name})
        new_instance.timestamp_in_index = self.timestamp_in_index
        new_instance.data = frame
        columns = frame_columns(frame)
        new_instance._feature_names = [col for col in columns if col not in self._internal_columns]  # noqa: SLF001
        return new_instance

    @override
    def filter_by_range(self, start: datetime | None = None, end: datetime | None = None) -> Self:
        if start is None and end is None:
            return self

        condition = nw.lit(value=True)
        if start is not None:
            condition = condition & (nw.col(self.index_name) >= start)
        if end is not None:
            condition = condition & (nw.col(self.index_name) < end)
        data_filtered = self.data.filter(condition)
        return self._copy_with_data(data=data_filtered)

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

    def filter_index(self, mask: pd.Index) -> Self:
        """Filter dataset to include only timestamps present in the mask.

        Returns:
            New dataset containing only rows with timestamps in the mask.
        """
        data_filtered = self.data.filter(nw.col(self.index_name).is_in(mask.to_list()))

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
        native_data = to_native_frame(frame)
        if self._timestamp_in_index and isinstance(native_data, pd.DataFrame):
            return native_data.set_index(self.index_name)
        return native_data

    def to_pandas(self) -> pd.DataFrame:
        """Convert the dataset to a pandas DataFrame with metadata stored in attrs.

        Stores sample_interval, available_at_column, and horizon_column in the
        DataFrame's attrs dictionary for later reconstruction.

        Returns:
            DataFrame with dataset data and metadata in attrs.
        """
        native_data = self.to_native(collect=True)
        if isinstance(native_data, pd.DataFrame):
            df = native_data.copy()
            if not isinstance(df.index, pd.DatetimeIndex):
                df = df.set_index(self.index_name)
        else:
            frame = collect_if_lazy(self.data)
            df = pd.DataFrame({column: frame.get_column(column).to_list() for column in frame.columns})
            df = df.set_index(self.index_name)
        df.attrs["sample_interval"] = timedelta_to_isoformat(self.sample_interval)
        df.attrs["available_at_column"] = self.available_at_column
        df.attrs["horizon_column"] = self.horizon_column
        return df

    @classmethod
    def from_pandas(
        cls,
        df: pd.DataFrame,
        *,
        sample_interval: timedelta | None = None,
        available_at_column: str = "available_at",
        horizon_column: str = "horizon",
    ) -> Self:
        """Create a dataset instance from a pandas DataFrame with metadata in attrs.

        Reads sample_interval, available_at_column, and horizon_column from the
        DataFrame's attrs dictionary.

        Args:
            df: DataFrame containing dataset data with metadata in attrs.
            sample_interval: Fixed interval between consecutive data points. If None, reads from attrs.
            available_at_column: Name of the column storing availability times.
            horizon_column: Name of the column storing forecast horizons.

        Returns:
            New TimeSeriesDataset instance reconstructed from the DataFrame.
        """
        if sample_interval is None:
            if "sample_interval" not in df.attrs:
                _logger.warning(
                    "Parquet file does not contain 'sample_interval' attribute. Using default value of 15 minutes."
                )
                sample_interval = timedelta(minutes=15)
            else:
                sample_interval = timedelta_from_isoformat(df.attrs.get("sample_interval", "PT15M"))

        available_at_column = cast(str, df.attrs.get("available_at_column", available_at_column))
        horizon_column = cast(str, df.attrs.get("horizon_column", horizon_column))

        return cls(
            data=df,
            sample_interval=sample_interval,
            available_at_column=available_at_column,
            horizon_column=horizon_column,
        )

    @override
    def to_parquet(self, path: FilePath) -> None:
        self.to_pandas().to_parquet(path=path)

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
    ) -> Self:
        df = pd.read_parquet(path=path)
        if not isinstance(df.index, pd.DatetimeIndex):
            if timestamp_column not in df.columns:
                raise TimeSeriesValidationError(
                    "Parquet file does not have a DatetimeIndex. Please provide 'timestamp_column' to read the dataset."
                )
            df = df.set_index(timestamp_column)

        return cls.from_pandas(
            df=df,
            sample_interval=sample_interval or None,
            available_at_column=available_at_column,
            horizon_column=horizon_column,
        )

    def pipe_pandas[**P](
        self, func: Callable[Concatenate[pd.DataFrame, P], pd.DataFrame], *args: P.args, **kwargs: P.kwargs
    ) -> Self:
        """Apply a pandas DataFrame transformation function to the dataset.

        Executes a function on the underlying DataFrame and wraps the result
        back into a TimeSeriesDataset, preserving all metadata.

        Returns:
            New dataset with the transformation applied.
        """
        data_new = func(self.to_native(collect=True), *args, **kwargs)
        return self._copy_with_data(data=data_new)

    def select_features(self, feature_names: list[str]) -> "TimeSeriesDataset":
        """Select a subset of features from the dataset.

        Args:
            feature_names: List of feature column names to retain in the dataset.

        Returns:
            A new TimeSeriesDataset instance containing only the specified features.
        """
        frame, index_column = into_narwhals_timeseries(self.data)
        columns_to_select = [index_column, *feature_names]
        if self._version_column is not None:
            columns_to_select.append(self._version_column)
        data_selected = frame.select(columns_to_select)
        return self._copy_with_data(data=data_selected)

    def copy_with(self, data: FrameInputType, *, is_sorted: bool = False) -> "TimeSeriesDataset":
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
    def _infer_frequency(index: pd.DatetimeIndex) -> pd.Timedelta:
        """Infer the frequency of a pandas DatetimeIndex if the freq attribute is not set.

        This method calculates the most common time difference between consecutive timestamps,
        which is more permissive of missing chunks of data than the pandas infer_freq method.

        Args:
            index (pd.DatetimeIndex): The datetime index to infer the frequency from.

        Returns:
            pd.Timedelta: The inferred frequency as a pandas Timedelta.

        Raises:
            ValueError: If the index has fewer than 2 timestamps.
        """
        minimum_required_length = 2
        if len(index) < minimum_required_length:
            raise ValueError("Cannot infer frequency from an index with fewer than 2 timestamps.")

        # Calculate the differences between consecutive timestamps
        deltas = index.to_series().drop_duplicates().sort_values().diff().dropna()

        # Find the most common difference
        return deltas.mode().iloc[0]

    def frequency_matches(self, index: pd.DatetimeIndex) -> bool:
        """Check if the frequency of the data matches the model frequency.

        Args:
            index (pd.DatetimeIndex): The data to check.

        Returns:
            bool: True if the frequencies match, False otherwise.
        """
        input_sample_interval = self._infer_frequency(index) if index.freq is None else index.freq
        return input_sample_interval == self.sample_interval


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
