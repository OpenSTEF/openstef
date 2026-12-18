# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for adding rolling aggregate features to time series data."""

import logging
import math
from collections import deque
from datetime import UTC, datetime, timedelta
from statistics import median
from typing import Literal, cast, override

import narwhals as nw
import polars as pl
from narwhals.typing import Frame
from pydantic import Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import FrameInputType, collect_if_lazy, hstack_columns, into_narwhals
from openstef_core.datasets.validation import validate_required_columns
from openstef_core.exceptions import NotFittedError
from openstef_core.transforms import TimeSeriesTransform
from openstef_core.types import LeadTime
from openstef_core.utils import timedelta_to_isoformat

type AggregationFunction = Literal["mean", "median", "max", "min"]


class RollingAggregatesAdder(BaseConfig, TimeSeriesTransform):
    """Transform that adds rolling aggregate features to time series data.

    Computes rolling aggregate statistics (e.g., mean, median, min, max)
    over a specified rolling window and adds these as new features to the dataset.
    It is useful for capturing recent trends and patterns in the data. Handles
    missing target data during inference via a fallback strategy:

    1. Forward-fill from last computed aggregate
    2. Use last valid aggregate from training

    Example:
        >>> import polars as pl
        >>> from datetime import datetime, timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.time_domain import RollingAggregatesAdder
        >>>
        >>> # Create sample dataset
        >>> data = pl.DataFrame({
        ...     'timestamp': [datetime(2025, 1, 1) + timedelta(hours=hour) for hour in range(5)],
        ...     'load': [100, 120, 110, 130, 125],
        ...     'temperature': [20, 22, 21, 23, 24]
        ... })
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>>
        >>> # Initialize and apply transform
        >>> transform = RollingAggregatesAdder(
        ...     feature='load',
        ...     rolling_window_size=timedelta(hours=2),
        ...     aggregation_functions=["mean", "max"],
        ...     horizons=[LeadTime.from_string("PT36H")],
        ... )
        >>> transform.fit(dataset)
        >>> transformed_dataset = transform.transform(dataset)
        >>> result = transformed_dataset.data.select('rolling_mean_load_PT2H', 'rolling_max_load_PT2H')
        >>> print(result.head(3).to_native())
    """

    feature: str = Field(description="Feature to compute rolling aggregates for.")
    horizons: list[LeadTime] = Field(description="List of forecast horizons.", min_length=1)
    rolling_window_size: timedelta = Field(
        default=timedelta(hours=24),
        description="Rolling window size for the aggregation.",
    )
    aggregation_functions: list[AggregationFunction] = Field(  # ty: ignore[invalid-assignment]
        default_factory=lambda: ["median", "min", "max"],
        description="Aggregation functions to compute over the rolling window.",
    )

    _logger: logging.Logger = PrivateAttr(default_factory=lambda: logging.getLogger(__name__))
    _last_valid_aggregates: dict[str, float] = PrivateAttr(default_factory=dict[str, float])
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _make_column_name(self, func: AggregationFunction) -> str:
        suffix = timedelta_to_isoformat(td=self.rolling_window_size)
        return f"rolling_{func}_{self.feature}_{suffix}"

    def _compute_rolling_aggregates(
        self, feature_values: list[tuple[datetime, float | None]]
    ) -> dict[AggregationFunction, list[float | None]]:
        if self.rolling_window_size <= timedelta(0):
            msg = "rolling_window_size must be positive."
            raise ValueError(msg)

        results: dict[AggregationFunction, list[float | None]] = {
            function: [] for function in self.aggregation_functions
        }
        last_aggregates: dict[AggregationFunction, float] = {}
        rolling_window: deque[tuple[datetime, float]] = deque()
        previous_timestamp: datetime | None = None

        for timestamp, value in feature_values:
            if previous_timestamp is not None and timestamp < previous_timestamp:
                msg = "Rolling aggregate timestamps must be monotonically increasing."
                raise ValueError(msg)
            previous_timestamp = timestamp

            if value is not None:
                window_values = self._append_to_rolling_window(
                    rolling_window, timestamp, value, self.rolling_window_size
                )
                for function in self.aggregation_functions:
                    last_aggregates[function] = self._aggregate_window(function, window_values)

            for function in self.aggregation_functions:
                results[function].append(last_aggregates.get(function))

        return results

    @staticmethod
    def _append_to_rolling_window(
        rolling_window: deque[tuple[datetime, float]],
        timestamp: datetime,
        value: float,
        window_size: timedelta,
    ) -> list[float]:
        window_start = timestamp - window_size
        while rolling_window and rolling_window[0][0] <= window_start:
            rolling_window.popleft()
        rolling_window.append((timestamp, value))
        return [window_value for _, window_value in rolling_window]

    @staticmethod
    def _aggregate_window(function: AggregationFunction, values: list[float]) -> float:
        if function == "mean":
            return sum(values) / len(values)
        if function == "median":
            return float(median(values))
        if function == "max":
            return max(values)
        return min(values)

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        """Compute and store last valid aggregates from training data for fallback."""
        if not self.aggregation_functions:
            self._logger.warning("No aggregation functions specified. Skipping fit.")
            self._is_fitted = True
            return

        validate_required_columns(df=data.data, required_columns=[self.feature])

        rolling = self._compute_rolling_aggregates(self._feature_values(data))

        for func in self.aggregation_functions:
            valid_rows = [value for value in rolling[func] if value is not None]
            if valid_rows:
                self._last_valid_aggregates[self._make_column_name(func)] = valid_rows[-1]

        self._is_fitted = True

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        """Add rolling aggregate features, using fallbacks for missing values.

        Returns:
            Dataset with rolling aggregate feature columns added.

        Raises:
            NotFittedError: If fit() has not been called.
        """
        if not self.aggregation_functions:
            self._logger.warning("No aggregation functions specified. Returning original data.")
            return data

        if len(self.horizons) > 1:
            self._logger.warning("Multiple horizons not yet supported. Returning original data.")
            return data

        validate_required_columns(df=data.data, required_columns=[self.feature])

        if not self._is_fitted:
            raise NotFittedError(self.__class__.__name__)

        # Compute rolling aggregates and apply fallback for missing values
        result_df = self._compute_and_apply_fallback(data)
        return data.copy_with(data=result_df, is_sorted=True)

    def _feature_values(self, data: TimeSeriesDataset) -> list[tuple[datetime, float | None]]:
        projection = collect_if_lazy(
            data.data.select(nw.col(data.index_name), nw.col(self.feature))
        )
        timestamps = cast(list[datetime], projection.get_column(data.index_name).to_list())
        values = cast(list[float | None], projection.get_column(self.feature).cast(nw.Float64).to_list())
        return [
            (
                timestamp.astimezone(UTC) if timestamp.tzinfo is not None else timestamp,
                None if value is None or math.isnan(value) else value,
            )
            for timestamp, value in zip(timestamps, values, strict=True)
        ]

    def _compute_and_apply_fallback(self, data: TimeSeriesDataset) -> FrameInputType:
        frame = into_narwhals(data.data)
        if isinstance(frame, nw.DataFrame) and frame.implementation is nw.Implementation.POLARS:
            return self._compute_polars_and_apply_fallback(data, frame)

        rolling = self._compute_rolling_aggregates(self._feature_values(data))

        column_mapping = {func: self._make_column_name(func) for func in self.aggregation_functions}
        features: dict[str, list[float]] = {}
        for function, column in column_mapping.items():
            values = rolling[function]
            fallback = self._last_valid_aggregates.get(column)
            if fallback is not None:
                values = [fallback if value is None else value for value in values]
            if any(value is None for value in values):
                self._logger.warning("Column '%s' has NaN values after fallback.", column)
            features[column] = [float("nan") if value is None else value for value in values]
        return hstack_columns(data.data, features)

    @staticmethod
    def _polars_rolling_expression(
        values: pl.Expr,
        function: AggregationFunction,
        timestamp_column: str,
        window_size: timedelta,
    ) -> pl.Expr:
        if function == "mean":
            return values.rolling_mean_by(timestamp_column, window_size, closed="right")
        if function == "median":
            return values.rolling_median_by(timestamp_column, window_size, closed="right")
        if function == "max":
            return values.rolling_max_by(timestamp_column, window_size, closed="right")
        return values.rolling_min_by(timestamp_column, window_size, closed="right")

    def _compute_polars_and_apply_fallback(self, data: TimeSeriesDataset, frame: Frame) -> Frame:
        if self.rolling_window_size <= timedelta(0):
            msg = "rolling_window_size must be positive."
            raise ValueError(msg)

        native_frame = cast(pl.DataFrame, frame.to_native())
        if not native_frame.get_column(data.index_name).is_sorted():
            msg = "Rolling aggregate timestamps must be monotonically increasing."
            raise ValueError(msg)

        values = pl.col(self.feature).cast(pl.Float64).fill_nan(None)
        valid = values.is_not_null()
        first_value = native_frame.get_column(self.feature).cast(pl.Float64).first()
        expressions = []
        for function in self.aggregation_functions:
            rolling = self._polars_rolling_expression(
                values,
                function,
                data.index_name,
                self.rolling_window_size,
            )
            column = self._make_column_name(function)
            result = pl.when(valid).then(rolling).otherwise(None).forward_fill()
            fallback = self._last_valid_aggregates.get(column)
            if fallback is None:
                result = result.fill_null(float("nan"))
                first_value_is_missing = first_value is None or (
                    isinstance(first_value, float) and math.isnan(first_value)
                )
                if native_frame.height > 0 and first_value_is_missing:
                    self._logger.warning("Column '%s' has NaN values after fallback.", column)
            else:
                result = result.fill_null(fallback)
            expressions.append(result.alias(column))

        transformed = native_frame.with_columns(expressions)
        return cast(Frame, nw.from_native(transformed, eager_only=False))

    @override
    def features_added(self) -> list[str]:
        if len(self.horizons) > 1:
            # Multiple horizons are not yet supported: transform() returns the data
            # unchanged in that case, so no columns are added.
            return []
        return [self._make_column_name(func) for func in self.aggregation_functions]


__all__ = ["RollingAggregatesAdder"]
