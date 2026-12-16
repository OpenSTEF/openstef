# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0


"""Transform for extracting cyclic features from time series data.

This module provides the CyclicFeatures transform, which generates cyclic
features from datetime indices in time series datasets based on sine and cosine
components.
"""

from math import pi
from typing import Literal, override

import narwhals as nw
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import into_narwhals_timeseries, to_native_timeseries
from openstef_core.transforms import TimeSeriesTransform

NUM_DAYS_IN_YEAR = 365.25
NUM_MONTHS_IN_YEAR = 12
NUM_DAYS_IN_WEEK = 7
NUM_SECONDS_IN_A_DAY = 24 * 60 * 60

type CyclicFeatureName = Literal["time_of_day", "season", "day_of_week", "month"]


class CyclicFeaturesAdder(BaseConfig, TimeSeriesTransform):
    """Transform that generates cyclic temporal features from datetime indices.

    Converts temporal information into sine and cosine components that preserve
    the periodic nature of time. This encoding ensures temporal boundaries
    (e.g., end of day/week/year) are properly connected.

    The features generated depend on the included_features configuration:

        - season: season_sine, season_cosine (based on day of year, 365.25 day cycle)
        - day_of_week: day_of_week_sine, day_of_week_cosine (based on day of week, 7 day cycle)
        - month: month_sine, month_cosine (based on month of year, 12 month cycle)
        - time_of_day: time_of_day_sine, time_of_day_cosine (based on seconds in day, 24 hour cycle)

    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.time_domain import (
        ...     CyclicFeaturesAdder,
        ... )
        >>>
        >>> # Create sample dataset
        >>> data = pd.DataFrame({
        ...     'load': [100, 120, 110]
        ... }, index=pd.date_range('2025-01-01 12:00:00', periods=3, freq='1h'))
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>>
        >>> # Apply cyclic features with custom configuration
        >>> transform = CyclicFeaturesAdder(included_features=["season", "time_of_day"])
        >>> transformed = transform.transform(dataset)
        >>> result = transformed.data[['season_sine', 'time_of_day_sine']].round(3)
        >>> print(result.head(2))
                             season_sine  time_of_day_sine
        timestamp
        2025-01-01 12:00:00        0.017            -0.000
        2025-01-01 13:00:00        0.017            -0.259
    """

    included_features: list[CyclicFeatureName] = Field(  # ty: ignore[invalid-assignment]
        default_factory=lambda: ["time_of_day", "season", "day_of_week", "month"],
        description="List of cyclic features to include in the transformation. "
        "Options are 'time_of_day', 'season', 'day_of_week', and 'month'.",
    )

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        """Transform dataset by adding cyclic features as new columns.

        Args:
            data: Time series dataset to transform.

        Returns:
            New TimeSeriesDataset with original data plus cyclic features
            (number depends on included_features configuration).
        """
        if not self.included_features:
            return data

        frame, index_column = into_narwhals_timeseries(data.data)
        timestamp = nw.col(index_column)
        local_timestamp = timestamp.dt.replace_time_zone(None)
        phases = {
            "season": (local_timestamp.dt.ordinal_day(), NUM_DAYS_IN_YEAR),
            "day_of_week": (timestamp.dt.weekday() - 1, NUM_DAYS_IN_WEEK),
            "month": (timestamp.dt.month(), NUM_MONTHS_IN_YEAR),
            "time_of_day": (
                timestamp.dt.hour().cast(nw.Int64) * 3600
                + timestamp.dt.minute().cast(nw.Int64) * 60
                + timestamp.dt.second().cast(nw.Int64),
                NUM_SECONDS_IN_A_DAY,
            ),
        }
        features = []
        for name in ("season", "day_of_week", "month", "time_of_day"):
            if name in self.included_features:
                phase, period = phases[name]
                angle = 2 * pi * phase / period
                features.extend([angle.sin().alias(f"{name}_sine"), angle.cos().alias(f"{name}_cosine")])

        native_data = to_native_timeseries(data.data, frame.with_columns(features), index_column)
        return data.copy_with(data=native_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return [f"{feature}_sine" for feature in self.included_features] + [
            f"{feature}_cosine" for feature in self.included_features
        ]


__all__ = ["CyclicFeaturesAdder"]
