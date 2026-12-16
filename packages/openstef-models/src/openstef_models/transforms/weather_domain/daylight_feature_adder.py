# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for extracting daylight-based features from time series data.

This module provides functionality to compute the daylight feature (terrestrial radiation)
based on geographical location and datetime indices
of time series datasets.
"""

import warnings
from typing import cast, override

import narwhals as nw
import pandas as pd
from pydantic import Field
from pydantic_extra_types.coordinate import Coordinate

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals_timeseries, to_native_timeseries
from openstef_core.exceptions import MissingExtraError
from openstef_core.transforms import TimeSeriesTransform


class DaylightFeatureAdder(BaseConfig, TimeSeriesTransform):
    """Transform that adds daylight features to time series data.

    Computes features that indicate the amount of daylight based on
    geographical coordinates (latitude and longitude).

    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.weather_domain import (
        ...     DaylightFeatureAdder,
        ... )
        >>>
        >>> # Create sample dataset with timezone
        >>> data = pd.DataFrame({
        ...     'load': [100, 120, 110]
        ... }, index=pd.date_range('2025-06-01 12:00:00', periods=3, freq='h', tz='Europe/Amsterdam'))
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>> transform = DaylightFeatureAdder(coordinate=(52.0, 5.0))
        >>> transformed_dataset = transform.transform(dataset)
        >>> "daylight_continuous" in transformed_dataset.data.columns
        True
    """

    coordinate: Coordinate = Field(
        description="Geographical coordinates (latitude and longitude) for daylight calculation."
    )

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        try:
            import pvlib  # noqa: PLC0415
        except ImportError as e:
            raise MissingExtraError("pvlib", package="openstef-models") from e

        frame, index_column = into_narwhals_timeseries(data.data)
        timestamps = collect_if_lazy(frame.select(nw.col(index_column))).get_column(index_column).to_list()
        index = pd.DatetimeIndex(timestamps, name=TimeSeriesDataset.index_name)
        day_of_year = index.day_of_year.to_numpy()
        location = pvlib.location.Location(self.coordinate.latitude, self.coordinate.longitude, tz=str(index.tz))
        dni_extra = pvlib.irradiance.get_extra_radiation(day_of_year)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"DatetimeIndex\.dayofyear is deprecated",
                category=Warning,
            )
            clearsky_radiation: pd.DataFrame = cast("pd.DataFrame", location.get_clearsky(index, dni_extra=dni_extra))
        daylight = nw.new_series(
            "daylight_continuous", clearsky_radiation["ghi"].to_numpy(), backend=frame.implementation
        )
        transformed = frame.with_columns(daylight)
        native_data = to_native_timeseries(data.data, transformed, index_column)
        return data.copy_with(data=native_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return ["daylight_continuous"]
