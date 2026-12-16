# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for extracting datetime-based features from time series data.

This module provides functionality to compute datetime features that indicate
temporal patterns like weekdays, weekends, and other time-based characteristics
from the datetime index of time series datasets.
"""

from typing import override

import narwhals as nw
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import into_narwhals_timeseries, to_native_timeseries
from openstef_core.transforms import TimeSeriesTransform

MIN_WEEKEND_IDX: int = 5  # Saturday
SUNDAY_IDX: int = 6
MONTHS_PER_YEAR: int = 12
QUARTERS_PER_YEAR: int = 4


class DatetimeFeaturesAdder(BaseConfig, TimeSeriesTransform):
    """Transform that adds datetime features to time series data.

    Computes features that are derived from the datetime index of the dataset.

    The features added are:

        - is_week_day: 1 if the day is a weekday (Monday to Friday),
            0 otherwise (Saturday or Sunday).
        - is_weekend_day: 1 if the day is a weekend day (Saturday or Sunday),
            0 otherwise (Monday to Friday).
        - is_sunday: 1 if the day is a Sunday, 0 otherwise.
        - month_of_year: Month of the year (1 to 12).
        - quarter_of_year: Quarter of the year (1 to 4).

    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.time_domain import (
        ...     DatetimeFeaturesAdder,
        ... )
        >>>
        >>> # Create sample dataset
        >>> data = pd.DataFrame({
        ...     'load': [100, 120, 110]
        ... }, index=pd.date_range('2025-01-01', periods=3, freq='D'))
        >>> dataset = TimeSeriesDataset(data, timedelta(days=1))
        >>> transform = DatetimeFeaturesAdder()
        >>> transformed_dataset = transform.transform(dataset)
        >>> sorted(transformed_dataset.data.columns.tolist())
        ['is_sunday', 'is_week_day', 'is_weekend_day', 'load', 'month_of_year', 'quarter_of_year']
        >>> transformed_dataset.data["is_week_day"].tolist()
        [1, 1, 1]
        >>> transformed_dataset.data["month_of_year"].tolist()
        [1, 1, 1]
    """

    onehot_encode: bool = Field(default=False, description="Whether to one-hot encode the features.")

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        frame, index_column = into_narwhals_timeseries(data.data)
        timestamp = nw.col(index_column)
        weekday = timestamp.dt.weekday() - 1
        quarter = (timestamp.dt.month() - 1) // 3 + 1
        features = [
            (weekday < MIN_WEEKEND_IDX).cast(nw.Int64).alias("is_week_day"),
            (weekday >= MIN_WEEKEND_IDX).cast(nw.Int64).alias("is_weekend_day"),
            (weekday == SUNDAY_IDX).cast(nw.Int64).alias("is_sunday"),
        ]
        if not self.onehot_encode:
            features.extend(
                [
                    timestamp.dt.month().alias("month_of_year"),
                    quarter.alias("quarter_of_year"),
                ]
            )
        else:
            features.extend(
                (timestamp.dt.month() == month).cast(nw.Int64).alias(f"month_{month}")
                for month in range(1, MONTHS_PER_YEAR + 1)
            )
            features.extend(
                (quarter == quarter_number).cast(nw.Int64).alias(f"quarter_{quarter_number}")
                for quarter_number in range(1, QUARTERS_PER_YEAR + 1)
            )

        transformed = frame.with_columns(features)
        native_data = to_native_timeseries(data.data, transformed, index_column)
        return data.copy_with(data=native_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        base = ["is_week_day", "is_weekend_day", "is_sunday"]
        if self.onehot_encode:
            return [
                *base,
                *[f"month_{month}" for month in range(1, MONTHS_PER_YEAR + 1)],
                *[f"quarter_{quarter}" for quarter in range(1, QUARTERS_PER_YEAR + 1)],
            ]
        return [*base, "month_of_year", "quarter_of_year"]


__all__ = ["DatetimeFeaturesAdder"]
