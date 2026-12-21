# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Versioned time series dataset for efficient multi-part composition."""

import json
from bisect import bisect_left
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Literal, Self, assert_never, override

import narwhals as nw
import pyarrow.parquet as pq
from narwhals.typing import IntoSeries
from pydantic import FilePath

from openstef_core.datasets.dataframe import FrameInputType, collect_if_lazy, frame_columns, into_narwhals
from openstef_core.datasets.mixins import DatasetMixin, TimeSeriesMixin
from openstef_core.datasets.timeseries_dataset import TimeSeriesDataset
from openstef_core.datasets.validation import validate_disjoint_columns, validate_same_sample_intervals
from openstef_core.exceptions import TimeSeriesValidationError
from openstef_core.types import AvailableAt, LeadTime
from openstef_core.utils import timedelta_from_isoformat, timedelta_to_isoformat

type ConcatMode = Literal["left", "outer", "inner"]


def _frame_like(frame: nw.DataFrame | nw.LazyFrame, like: nw.DataFrame | nw.LazyFrame) -> nw.DataFrame | nw.LazyFrame:
    if frame.implementation != like.implementation:
        materialized = collect_if_lazy(frame)
        frame = nw.from_dict(
            {column: materialized.get_column(column).to_list() for column in materialized.columns},
            backend=like.implementation,
        )
    if isinstance(like, nw.LazyFrame) and isinstance(frame, nw.DataFrame):
        return frame.lazy()
    if isinstance(like, nw.DataFrame) and isinstance(frame, nw.LazyFrame):
        return frame.collect()
    return frame


def _filter_part_to_index(part: TimeSeriesDataset, index: Sequence[datetime]) -> TimeSeriesDataset:
    frame = part.data
    timestamp_dtype = (
        frame.collect_schema()[part.index_name] if isinstance(frame, nw.LazyFrame) else frame.get_column(part.index_name).dtype
    )
    index_values = nw.new_series(part.index_name, index, backend=frame.implementation).cast(timestamp_dtype)
    return part._copy_with_data(  # noqa: SLF001 - preserve dataset metadata while filtering its canonical frame.
        frame.filter(nw.col(part.index_name).is_in(index_values))
    )


def _filter_part_to_lazy_index(part: TimeSeriesDataset, index_frame: nw.LazyFrame) -> TimeSeriesDataset:
    frame = part.data
    if not isinstance(frame, nw.LazyFrame):
        raise TypeError("Lazy index filtering requires a LazyFrame.")
    timestamp_dtype = frame.collect_schema()[part.index_name]
    index_frame = index_frame.with_columns(nw.col(part.index_name).cast(timestamp_dtype))
    return part._copy_with_data(  # noqa: SLF001 - preserve dataset metadata while filtering its canonical frame.
        frame.join(index_frame, on=part.index_name, how="semi")
    )


class VersionedTimeSeriesDataset(TimeSeriesMixin, DatasetMixin):
    """A versioned time series dataset composed of multiple data parts.

    This class combines multiple TimeSeriesDataset instances into a unified
    dataset that tracks data availability over time. It provides methods to filter
    datasets by time ranges, availability constraints, and lead times, as well as
    select specific versions of the data for point-in-time reconstruction.

    The dataset is particularly useful for realistic backtesting scenarios where
    data arrives with delays or gets revised over time.

    Key motivation: This architecture solves the O(n²) space complexity problem
    that occurs when concatenating DataFrames with misaligned (timestamp, available_at)
    pairs. Instead of immediately combining data, it uses lazy composition that
    delays actual DataFrame concatenation until select_version() is called.

    Attributes:
        data_parts: List of TimeSeriesDataset instances that compose this dataset.

    Example:
        Create a versioned dataset by combining multiple data parts

        >>> import narwhals as nw
        >>> from datetime import datetime, timedelta
        >>>
        >>> weather_data = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1, 10, 0)],
        ...     'temperature': [20.5],
        ...     'available_at': [datetime(2025, 1, 1, 16, 0)],
        ... }, backend='polars')
        >>> weather_part = TimeSeriesDataset(weather_data, timedelta(hours=1))
        >>>
        >>> # Combine into versioned dataset
        >>> dataset = VersionedTimeSeriesDataset([weather_part])
        >>> dataset.is_versioned
        True

    Note:
        All data parts must have identical sample intervals and disjoint feature sets.
        The final dataset timestamp column is the union of all part timestamps, enabling flexible
        composition of data sources with different coverage periods.
    """

    data_parts: list[TimeSeriesDataset]

    _index: list[datetime] | None
    _sample_interval: timedelta
    _feature_names: list[str]

    def __init__(
        self,
        data_parts: list[TimeSeriesDataset],
        *,
        index: Sequence[datetime] | nw.Series[IntoSeries] | None = None,
    ) -> None:
        """Initialize a versioned time series dataset from multiple parts.

        Args:
            data_parts: List of TimeSeriesDataset instances to combine. Must have
                identical sample intervals and disjoint feature sets.
            index: Optional explicit index for the combined dataset. If not provided,
                the union of all part indices will be used.

        Raises:
            TimeSeriesValidationError: If no data parts provided or validation fails.
        """
        if not data_parts:
            raise TimeSeriesValidationError("At least one data part must be provided.")

        if not all(part.is_versioned for part in data_parts):
            raise TimeSeriesValidationError("All data parts must be versioned datasets.")

        self._sample_interval = validate_same_sample_intervals(datasets=data_parts)
        self._feature_names = validate_disjoint_columns(datasets=data_parts)
        if isinstance(index, nw.Series):
            self._index = index.to_list()
        elif index is not None:
            self._index = list(index)
        elif all(isinstance(part.data, nw.LazyFrame) for part in data_parts):
            self._index = None
        else:
            self._index = sorted({timestamp for part in data_parts for timestamp in part.index.to_list()})
        self.data_parts = data_parts

    @property
    @override
    def index(self) -> nw.Series[IntoSeries]:
        backend = self.data_parts[0].data.implementation
        if self._index is None:
            self._index = sorted({timestamp for part in self.data_parts for timestamp in part.index.to_list()})
        return nw.new_series("timestamp", self._index, backend=backend)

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
        return True

    def _copy_with_data(
        self,
        data_parts: list[TimeSeriesDataset],
        index: Sequence[datetime] | nw.Series[IntoSeries] | None = None,
    ) -> Self:
        # Fast way to copy self with new data and skipping validation since invariants are preserved.
        new_instance = object.__new__(self.__class__)
        new_instance.__dict__.update(self.__dict__)
        new_instance.data_parts = data_parts
        if index is not None:
            new_instance._index = index.to_list() if isinstance(index, nw.Series) else list(index)  # noqa: SLF001
        else:
            new_instance._index = self._index  # noqa: SLF001
        return new_instance

    @override
    def filter_by_range(self, start: datetime | None = None, end: datetime | None = None) -> Self:
        if start is None and end is None:
            return self

        full_index = self._index
        if full_index is None:
            full_index = self.index.to_list()
        start_idx = bisect_left(full_index, start) if start is not None else 0
        end_idx = bisect_left(full_index, end) if end is not None else len(full_index)
        index = full_index[start_idx:end_idx]

        data_parts = [part.filter_by_range(start, end) for part in self.data_parts]
        return self._copy_with_data(data_parts=data_parts, index=index)

    def filter_by_range_and_available_before(
        self,
        start: datetime | None,
        end: datetime | None,
        available_before: datetime,
    ) -> Self:
        """Filter each versioned part by time window and availability."""
        if start is None and end is None:
            data_parts = [
                part.filter_by_range_and_available_before(start, end, available_before) for part in self.data_parts
            ]
            return self._copy_with_data(data_parts=data_parts)

        full_index = self._index
        if full_index is None:
            full_index = self.index.to_list()
        start_idx = bisect_left(full_index, start) if start is not None else 0
        end_idx = bisect_left(full_index, end) if end is not None else len(full_index)
        index = full_index[start_idx:end_idx]

        data_parts = [
            part.filter_by_range_and_available_before(start, end, available_before) for part in self.data_parts
        ]
        return self._copy_with_data(data_parts=data_parts, index=index)

    @override
    def filter_by_available_before(self, available_before: datetime) -> Self:
        data_parts = [part.filter_by_available_before(available_before) for part in self.data_parts]
        return self._copy_with_data(data_parts=data_parts)

    @override
    def filter_by_available_at(self, available_at: AvailableAt) -> Self:
        data_parts = [part.filter_by_available_at(available_at) for part in self.data_parts]
        return self._copy_with_data(data_parts=data_parts)

    @override
    def filter_by_lead_time(self, lead_time: LeadTime) -> Self:
        data_parts = [part.filter_by_lead_time(lead_time) for part in self.data_parts]
        return self._copy_with_data(data_parts=data_parts)

    @override
    def select_version(self) -> TimeSeriesDataset:
        selected_parts = [part.select_version().data for part in self.data_parts]
        like = next((frame for frame in selected_parts if isinstance(frame, nw.LazyFrame)), selected_parts[0])
        index_data = nw.from_dict({"timestamp": self.index.to_list()}, backend=like.implementation)
        if isinstance(like, nw.LazyFrame):
            index_data = index_data.lazy()

        first_part_frame = _frame_like(selected_parts[0], like)
        timestamp_dtype = (
            first_part_frame.collect_schema()["timestamp"]
            if isinstance(first_part_frame, nw.LazyFrame)
            else first_part_frame.get_column("timestamp").dtype
        )
        index_dtype = (
            index_data.collect_schema()["timestamp"]
            if isinstance(index_data, nw.LazyFrame)
            else index_data.get_column("timestamp").dtype
        )
        if index_dtype != timestamp_dtype:
            index_data = index_data.with_columns(nw.col("timestamp").cast(timestamp_dtype))

        part_frames = [first_part_frame, *[_frame_like(part, like) for part in selected_parts[1:]]]
        combined_data = index_data
        for part_frame in part_frames:
            part_timestamp_dtype = (
                part_frame.collect_schema()["timestamp"]
                if isinstance(part_frame, nw.LazyFrame)
                else part_frame.get_column("timestamp").dtype
            )
            if part_timestamp_dtype != timestamp_dtype:
                part_frame = part_frame.with_columns(nw.col("timestamp").cast(timestamp_dtype))
            combined_data = combined_data.join(part_frame, on="timestamp", how="left")
        selected = TimeSeriesDataset(data=combined_data, sample_interval=self.sample_interval, is_sorted=True)
        return selected

    @override
    def to_parquet(self, path: FilePath) -> None:
        like = self.data_parts[0].data
        part_frames: list[nw.DataFrame | nw.LazyFrame] = []
        parts_metadata: list[dict[str, object]] = []
        part_id_column = "__openstef_part_id"
        for part_id, part in enumerate(self.data_parts):
            part_frame = collect_if_lazy(_frame_like(part.data, like))
            parts_metadata.append(
                {
                    "columns": part_frame.columns,
                    "sample_interval": timedelta_to_isoformat(part.sample_interval),
                    "available_at_column": part.available_at_column,
                    "horizon_column": part.horizon_column,
                }
            )
            part_frames.append(part_frame.with_columns(nw.lit(part_id).alias(part_id_column)))

        table = nw.concat(part_frames, how="diagonal").to_arrow()
        metadata = dict(table.schema.metadata or {})
        metadata[b"openstef.versioned_dataset"] = json.dumps(
            {"parts": parts_metadata, "part_id_column": part_id_column}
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
        schema_metadata = pq.read_schema(path).metadata or {}
        dataset_metadata = json.loads(
            schema_metadata.get(b"openstef.versioned_dataset", schema_metadata.get(b"PANDAS_ATTRS", b"{}"))
        )
        if "parts" in dataset_metadata:
            parts_value = dataset_metadata["parts"]
            parts_metadata = json.loads(parts_value).get("parts", []) if isinstance(parts_value, str) else parts_value
            if len(parts_metadata) == 0:
                raise TimeSeriesValidationError("No data parts found in the parquet file.")

            frame = nw.scan_parquet(path, backend="polars") if lazy else nw.read_parquet(path, backend=backend)
            available_columns = frame_columns(frame)
            part_id_column = dataset_metadata.get("part_id_column", "part_id")
            parts = []
            for part_id, part_info in enumerate(parts_metadata):
                columns = list(part_info["columns"])
                if timestamp_column not in columns and timestamp_column in available_columns:
                    columns.insert(0, timestamp_column)
                part_data = frame.filter(nw.col(part_id_column) == part_id).select(columns)
                if timestamp_column != TimeSeriesDataset.index_name and timestamp_column in frame_columns(part_data):
                    part_data = part_data.rename({timestamp_column: TimeSeriesDataset.index_name})
                parts.append(
                    TimeSeriesDataset(
                        data=part_data,
                        sample_interval=timedelta_from_isoformat(part_info.get("sample_interval", "PT1H")),
                        available_at_column=part_info.get("available_at_column", available_at_column),
                        horizon_column=part_info.get("horizon_column", horizon_column),
                    )
                )
        else:
            part = TimeSeriesDataset.read_parquet(
                path=path,
                sample_interval=sample_interval,
                timestamp_column=timestamp_column,
                available_at_column=available_at_column,
                horizon_column=horizon_column,
                backend=backend,
                lazy=lazy,
            )
            if not part.is_versioned and not part._version_column != part.available_at_column:  # noqa: SLF001
                raise TimeSeriesValidationError(
                    "Parquet file does not contain versioned data. Use TimeSeriesDataset.read_parquet() instead."
                )
            parts = [part]

        return cls(data_parts=parts)

    @classmethod
    def concat(cls, datasets: Sequence[Self], mode: ConcatMode) -> Self:
        """Concatenate multiple versioned datasets into a single dataset.

        Combines multiple VersionedTimeSeriesDataset instances using the specified
        concatenation mode. Supports different strategies for handling overlapping
        time indices across datasets.

        This method is useful when you have data from different sources or time
        periods that need to be combined while preserving their versioning
        information. For example, combining weather data from different providers
        or merging historical data with recent updates.

        Args:
            datasets: Sequence of VersionedTimeSeriesDataset instances to concatenate.
                Must contain at least one dataset.
            mode: Concatenation mode determining how to handle overlapping indices:
                - "left": Use indices from the first dataset only
                - "outer": Union of all indices across datasets
                - "inner": Intersection of all indices across datasets

        Returns:
            New VersionedTimeSeriesDataset containing all data parts from input datasets.

        Raises:
            TimeSeriesValidationError: If no datasets are provided for concatenation.
        """
        if not datasets:
            raise TimeSeriesValidationError("At least one dataset must be provided for concatenation.")

        data_parts = [part for dataset in datasets for part in dataset.data_parts]
        if mode == "outer" or len(datasets) == 1:
            return cls(data_parts=data_parts)

        if mode == "left":
            lazy_frames = [part.data for part in data_parts]
            if all(isinstance(frame, nw.LazyFrame) for frame in lazy_frames) and len(
                {frame.implementation for frame in lazy_frames}
            ) == 1:
                first_dataset = datasets[0]
                first_frame = first_dataset.data_parts[0].data
                if not isinstance(first_frame, nw.LazyFrame):
                    raise TypeError("Lazy index filtering requires a LazyFrame.")
                timestamp_dtype = first_frame.collect_schema()[TimeSeriesDataset.index_name]
                index_frames = [
                    part.data.select(nw.col(part.index_name).cast(timestamp_dtype)).unique()
                    for part in first_dataset.data_parts
                ]
                index_frame = nw.concat(index_frames, how="vertical").unique()
                return cls(data_parts=[_filter_part_to_lazy_index(part, index_frame) for part in data_parts])
            index = datasets[0].index.to_list()
        elif mode == "inner":
            common_timestamps = set(data_parts[0].index.to_list())
            for part in data_parts[1:]:
                common_timestamps.intersection_update(part.index.to_list())
            index = sorted(common_timestamps)
        else:
            assert_never(mode)

        return cls(
            data_parts=[_filter_part_to_index(part, index) for part in data_parts],
            index=index,
        )

    @classmethod
    def from_dataframe(
        cls,
        data: FrameInputType,
        sample_interval: timedelta,
        *,
        timestamp_column: str = "timestamp",
        available_at_column: str = "available_at",
    ) -> Self:
        """Create a VersionedTimeSeriesDataset from a single dataframe.

        Convenience constructor for creating a versioned dataset from a single
        dataframe containing an explicit timestamp column and all features.

        Args:
            data: Dataframe containing versioned time series data with timestamp
                and available_at columns.
            sample_interval: The regular interval between consecutive data points.
            available_at_column: Name of the column indicating when data became available.
                Default is 'available_at'.
            timestamp_column: Name of the column indicating the timestamps of the data.
                Default is 'timestamp'.

        Returns:
            New VersionedTimeSeriesDataset instance containing the data.

        Example:
            Create dataset from a single dataframe

            >>> import narwhals as nw
            >>> from datetime import datetime, timedelta
            >>> data = nw.from_dict({
            ...     'timestamp': [datetime.fromisoformat('2025-01-01T10:00:00'),
            ...                   datetime.fromisoformat('2025-01-01T10:15:00')],
            ...     'available_at': [datetime.fromisoformat('2025-01-01T10:05:00'),
            ...                      datetime.fromisoformat('2025-01-01T10:20:00')],
            ...     'load': [100.0, 120.0],
            ...     'temperature': [20.0, 22.0]
            ... }, backend='polars')
            >>> dataset = VersionedTimeSeriesDataset.from_dataframe(data, timedelta(minutes=15))
            >>> sorted(dataset.feature_names)
            ['load', 'temperature']

        Note:
            This is equivalent to creating a TimeSeriesDataset and then
            wrapping it in a VersionedTimeSeriesDataset, but more convenient
            for simple cases.
        """
        frame = into_narwhals(data)
        if timestamp_column not in frame_columns(frame):
            raise TimeSeriesValidationError(f"Dataframe must contain a '{timestamp_column}' column.")
        if timestamp_column != TimeSeriesDataset.index_name:
            frame = frame.rename({timestamp_column: TimeSeriesDataset.index_name})

        return cls(
            data_parts=[
                TimeSeriesDataset(
                    data=frame,
                    sample_interval=sample_interval,
                    available_at_column=available_at_column,
                )
            ]
        )

    def to_horizons(self, horizons: list[LeadTime]) -> TimeSeriesDataset:
        """Convert versioned dataset to horizon-based format for multiple lead times.

        Selects data for each specified horizon, adds a horizon column, and combines
        into a single TimeSeriesDataset. Useful for creating multi-horizon training data.

        Returns:
            TimeSeriesDataset with horizon column indicating forecast lead time.
        """
        horizon_frames = [
            self.filter_by_lead_time(lead_time=horizon)
            .select_version()
            .data.with_columns(nw.lit(horizon.value).alias("horizon"))
            for horizon in horizons
        ]
        like = next((frame for frame in horizon_frames if isinstance(frame, nw.LazyFrame)), horizon_frames[0])
        horizon_frames = [_frame_like(frame, like) for frame in horizon_frames]
        combined_data = nw.concat(horizon_frames, how="vertical")
        result = TimeSeriesDataset(data=combined_data, sample_interval=self.sample_interval)
        return result
