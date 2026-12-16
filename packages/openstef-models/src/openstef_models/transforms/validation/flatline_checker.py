# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Flatliner check transform for time series datasets.

This module provides functionality for detecting flatliner patterns in time series load data.
A flatliner is defined as a period where the load remains constant for a specified duration, which can indicate sensor
malfunction, data transmission errors, or other anomalies in energy forecasting datasets.
"""

import logging
from datetime import timedelta
from typing import override

import narwhals as nw
import pandas as pd
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, frame_columns, into_narwhals, into_narwhals_timeseries
from openstef_core.exceptions import FlatlinerDetectedError, MissingColumnsError
from openstef_core.transforms import TimeSeriesTransform

_logger = logging.getLogger(__name__)


class FlatlineChecker(BaseConfig, TimeSeriesTransform):
    """Transformer to detect flatliner patterns in time series load data.

    A flatliner is a period where the load remains constant for a specified duration.
    This class can detect both zero and non-zero flatliners, depending on configuration.

    Example:
        >>> from datetime import timedelta
        >>> import numpy as np
        >>> import pandas as pd
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.validation import (
        ...     FlatlineChecker,
        ... )
        >>> data = pd.DataFrame(
        ...     {
        ...         "load": [100, 110, 110, 110],
        ...     },
        ...     index=pd.date_range("2025-01-01", periods=4, freq="1h"),
        ... )
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>> transform = FlatlineChecker(
        ...     flatliner_threshold=timedelta(hours=2),
        ...     detect_non_zero_flatliner=True,
        ...     relative_tolerance=1e-5
        ... )
        >>> try:
        ...     transformed_data = transform.fit_transform(dataset)
        ... except FlatlinerDetectedError as e:
        ...     pass
    """

    load_column: str = Field(
        default="load",
        description="Name of the column to check for flatliners.",
    )
    flatliner_threshold: timedelta = Field(
        default=timedelta(hours=24),
        description="Duration that the load has to be constant to detect a flatliner.",
    )
    detect_non_zero_flatliner: bool = Field(
        default=False,
        description="If True, flatliners are also detected on non-zero values (median of the load).",
    )
    absolute_tolerance: float = Field(
        default=0.0,
        description="The absolute tolerance for considering values as equal when detecting flatliners.",
    )
    relative_tolerance: float = Field(
        default=1e-5,
        description="The relative tolerance for considering values as equal when detecting flatliners.",
    )
    error_on_flatliner: bool = Field(
        default=True,
        description="If True, an error is raised when a flatliner is detected.",
    )

    def detect_ongoing_flatliner(
        self,
        data: TimeSeriesDataset,
    ) -> bool:
        """Detects if the latest measurements follow a flatliner pattern.

        The following equation is used to test whether two floats are equivalent:
        absolute(measurement - flatliner_value) <= (atol + rtol * absolute(flatliner_value))

        Args:
            data: A time series containing the configured load column.

        Returns:
            Boolean indicating whether or not there is a flatliner ongoing for the given data.
        """
        if (
            isinstance(data.data, pd.DataFrame)
            and self.load_column in data.data
            and data.data[self.load_column].isna().all()
        ):
            return False
        frame, timestamp_column = into_narwhals_timeseries(data.data)
        load = nw.col(self.load_column)
        valid_load = ~(load.is_null() | load.is_nan().fill_null(value=False))
        timestamp = nw.col(timestamp_column)
        latest_timestamp = nw.when(valid_load).then(timestamp).otherwise(None).max()
        in_window = valid_load & (timestamp >= latest_timestamp - self.flatliner_threshold)
        latest_load = nw.when(in_window).then(load).otherwise(None)
        flatliner_value = latest_load.median() if self.detect_non_zero_flatliner else nw.lit(0)
        tolerance = self.absolute_tolerance + self.relative_tolerance * flatliner_value.abs()
        summary = collect_if_lazy(
            frame.select(
                nw.when(in_window).then(1).otherwise(0).sum().alias("measurement_count"),
                nw.when(in_window)
                .then((load - flatliner_value).abs() <= tolerance)
                .otherwise(nw.lit(value=True))
                .all()
                .alias("is_flatliner"),
            )
        )
        measurement_count, is_flatliner = (
            summary.get_column(column).to_list()[0] for column in ("measurement_count", "is_flatliner")
        )
        return bool(measurement_count > 0) and bool(is_flatliner)

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        """Returns the input data unchanged, optionally checking for flatliners.

        This method can optionally run flatliner detection on new incoming data
        when `check_on_transform=True`, which is useful for real-time validation
        during forecasting.

        Args:
            data: The input time series dataset to be transformed.

        Returns:
            The unmodified input TimeSeriesDataset.

        Raises:
            MissingColumnsError: If the input DataFrame does not contain a load column and check_on_transform is True.
            FlatlinerDetectedError: If a flatliner is detected and `error_on_flatliner` is set to True.
        """
        if self.load_column not in frame_columns(into_narwhals(data.data)):
            raise MissingColumnsError([self.load_column])
        is_flatliner_detected = self.detect_ongoing_flatliner(data=data)

        if is_flatliner_detected:
            if self.error_on_flatliner:
                raise FlatlinerDetectedError("Flatliner detected in the provided load data.")
            _logger.warning("Flatliner detected in the provided load data.")

        return data

    @override
    def features_added(self) -> list[str]:
        return []
