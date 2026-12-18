# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for dropping rows containing NaN values.

This module provides functionality to drop rows containing NaN values in selected
columns, useful for data cleaning and ensuring complete cases for model training.
"""

import logging
from typing import cast, override

import narwhals as nw
import polars as pl
from pydantic import Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals, to_native
from openstef_core.transforms import TimeSeriesTransform
from openstef_models.utils.feature_selection import FeatureSelection


class NaNDropper(BaseConfig, TimeSeriesTransform):
    """Transform that drops rows containing NaN values in selected columns.

    This transform removes any row that has at least one NaN value in the
    specified columns. It operates statelessly - no fitting is required.

    Example:
        >>> import pandas as pd
        >>> import numpy as np
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.general import NaNDropper
        >>>
        >>> # Create sample dataset with NaN values
        >>> data = pd.DataFrame({
        ...     'load': [100.0, np.nan, 110.0, 130.0],
        ...     'temperature': [20.0, 22.0, np.nan, 23.0],
        ...     'humidity': [60.0, 65.0, 70.0, 75.0]
        ... }, index=pd.date_range('2025-01-01', periods=4, freq='1h'))
        >>> dataset = TimeSeriesDataset(data)
        >>>
        >>> # Drop rows with NaN in load or temperature
        >>> dropper = NaNDropper(selection=FeatureSelection(include=['load', 'temperature']))
        >>> transformed = dropper.transform(dataset)
        >>> len(transformed.data)
        2
        >>> transformed.data['load'].tolist()
        [100.0, 130.0]

    """

    selection: FeatureSelection = Field(
        default=FeatureSelection.ALL,
        description="Features to check for NaN values. Rows with NaN in any selected column are dropped.",
    )
    warn_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Log a warning if the fraction of dropped rows exceeds this threshold (0.0 to 1.0).",
    )

    _logger: logging.Logger = PrivateAttr(default_factory=lambda: logging.getLogger(__name__))

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        features = self.selection.resolve(data.feature_names)
        frame = into_narwhals(data.data)
        if isinstance(frame, nw.DataFrame) and frame.implementation is nw.Implementation.POLARS:
            native_frame = cast(pl.DataFrame, frame.to_native())
            original_row_count = native_frame.height
            if features:
                valid_row = pl.all_horizontal(
                    [
                        pl.col(feature).is_not_null() & ~pl.col(feature).is_nan().fill_null(False)
                        for feature in features
                    ]
                )
                filtered_frame = native_frame.filter(valid_row)
            else:
                filtered_frame = native_frame
            kept_row_count = filtered_frame.height
            transformed_data = filtered_frame
        else:
            valid_row = nw.lit(True)
            for feature in features:
                column = nw.col(feature)
                valid_row = valid_row & ~column.is_null() & ~column.is_nan().fill_null(False)

            if isinstance(frame, nw.LazyFrame):
                counts = collect_if_lazy(
                    frame.select(
                        nw.len().alias("original_row_count"),
                        nw.when(valid_row).then(1).otherwise(0).sum().alias("kept_row_count"),
                    )
                )
                original_row_count = counts.get_column("original_row_count").to_list()[0]
                kept_row_count = counts.get_column("kept_row_count").to_list()[0]
                filtered_frame = frame.filter(valid_row)
            else:
                original_row_count = frame.shape[0]
                filtered_frame = frame.filter(valid_row)
                kept_row_count = filtered_frame.shape[0]
            transformed_data = to_native(filtered_frame)

        dropped_count = original_row_count - kept_row_count

        # Log warning if substantial percentage of rows was dropped
        if original_row_count > 0 and dropped_count / original_row_count > self.warn_threshold:
            self._logger.warning(
                "NaNDropper dropped %d of %d rows (%.1f%%) due to NaN values in columns %s",
                dropped_count,
                original_row_count,
                dropped_count / original_row_count * 100,
                features,
            )

        return data.copy_with(data=transformed_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return []
