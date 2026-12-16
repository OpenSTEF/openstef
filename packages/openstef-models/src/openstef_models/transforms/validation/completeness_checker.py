# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Completeness check transform for time series datasets.

This module provides functionality for checking the completeness of time series load data.
Completeness is defined as the ratio of non-missing values to the total number of values in a given time series.
"""

from typing import override

import narwhals as nw
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals
from openstef_core.exceptions import InsufficientlyCompleteError
from openstef_core.transforms import TimeSeriesTransform


class CompletenessChecker(BaseConfig, TimeSeriesTransform):
    """Transformer to check the completeness of time series load data.

    Completeness is defined as the ratio of non-missing values to the total number of values in a given time series.
    This class can be configured to check specific columns and apply weights to their importance in the
    completeness calculation.

    Example:
        >>> from datetime import datetime, timedelta
        >>> import numpy as np
        >>> import pandas as pd
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.validation import (
        ...     CompletenessChecker,
        ... )
        >>> data = pd.DataFrame({
        ...     'radiation': [100, np.nan, np.nan, np.nan],
        ...     'temperature': [20, np.nan, 24, np.nan],
        ...     'wind_speed': [np.nan, np.nan, np.nan, np.nan],
        ... },
        ... index=pd.date_range("2025-01-01", periods=4, freq="15min"))
        >>> dataset = TimeSeriesDataset(data, timedelta(minutes=15))
        >>> transform = CompletenessChecker()
        >>> transform.transform(dataset)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        openstef_core.exceptions.InsufficientlyCompleteError: ...not sufficiently complete...
    """

    columns: list[str] | None = Field(
        default=None,
        description="List of columns to check for completeness. If None, all columns are checked.",
    )
    weights: dict[str, float] | None = Field(
        default=None,
        description="Weights for each column to adjust their importance in the completeness calculation.",
    )
    completeness_threshold: float = Field(
        default=0.5,
        description="Threshold for completeness below which the data is considered insufficiently complete.",
    )

    def _calculate_sufficiently_complete(self, data: TimeSeriesDataset) -> bool:
        """Check if the DataFrame is sufficiently complete.

        Args:
            data: The input DataFrame to check.

        Returns:
            True if the DataFrame is sufficiently complete, False otherwise.
        """
        completeness = self._calculate_completeness(data)
        return completeness >= self.completeness_threshold

    def _calculate_completeness(self, data: TimeSeriesDataset) -> float:
        """Calculate how complete the input DataFrame is.

        Args:
            data: The input DataFrame to check.

        Returns:
            A float indicating the completeness of the DataFrame.
        """
        columns = self.columns or data.feature_names

        if not self.weights:
            self.weights = dict.fromkeys(columns, 1.0)

        if not columns:
            return 0.0

        frame = into_narwhals(data.data)
        summary = collect_if_lazy(
            frame.select(
                nw.len().alias("row_count"),
                *(nw.col(column).count().alias(column) for column in columns),
            )
        )
        row_count = summary.get_column("row_count").to_list()[0]

        weighted_completeness = 0.0
        total_weight = 0.0

        for column in columns:
            weight = self.weights.get(column, 1.0)
            non_null_count = summary.get_column(column).to_list()[0]
            col_completeness = non_null_count / row_count if row_count > 0 else 0.0
            weighted_completeness += weight * col_completeness
            total_weight += weight

        return float(weighted_completeness / total_weight if total_weight > 0 else 0.0)

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        """Returns the input data unchanged or raises an error if the data is incomplete.

        Args:
            data: The input time series dataset to be transformed.

        Returns:
            The unmodified input TimeSeriesDataset.

        Raises:
            InsufficientlyCompleteError: If the dataset is not sufficiently complete.
        """
        if not self._calculate_sufficiently_complete(data=data):
            completeness = self._calculate_completeness(data=data)
            msg = f"The dataset is not sufficiently complete. Completeness: {completeness:.2f}"
            raise InsufficientlyCompleteError(msg)

        return data

    @override
    def features_added(self) -> list[str]:
        return []
