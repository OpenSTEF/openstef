# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0
"""Dataset utility functions for ensemble forecasting."""

from typing import Literal

import narwhals as nw

from openstef_core.datasets import ForecastInputDataset
from openstef_core.datasets.dataframe import frame_columns


def combine_forecast_input_datasets(
    input_data: ForecastInputDataset,
    additional_features: ForecastInputDataset | None,
    join: Literal["inner", "left"] = "inner",
) -> ForecastInputDataset:
    """Combine base forecaster predictions with optional additional features.

    Args:
        input_data: ForecastInputDataset containing base forecaster predictions.
        additional_features: Optional ForecastInputDataset containing additional features to combine.
        join: How to combine the datasets. "inner" (default) keeps only shared timestamps. "left"
            keeps the full ``input_data`` index authoritative, aligning additional features onto it
            and leaving uncovered rows as NaN.

    Returns:
        Combined ForecastInputDataset containing both input data and additional features.
    """
    if not isinstance(additional_features, ForecastInputDataset):
        return input_data
    if join not in ("inner", "left"):
        raise NotImplementedError("Only 'inner' and 'left' joins are currently supported.")
    input_columns = frame_columns(input_data.data)
    additional_columns = [
        column
        for column in frame_columns(additional_features.data)
        if column not in input_columns and column != additional_features.target_column
    ]
    additional_frame = additional_features.data.select(
        [nw.col(additional_features.index_name), *(nw.col(column) for column in additional_columns)]
    )
    input_frame = input_data.data
    if isinstance(input_frame, nw.LazyFrame):
        if isinstance(additional_frame, nw.DataFrame):
            additional_frame = additional_frame.lazy()
        combined_frame = input_frame.join(additional_frame, on=input_data.index_name, how=join)
    elif isinstance(additional_frame, nw.LazyFrame):
        combined_frame = input_frame.lazy().join(additional_frame, on=input_data.index_name, how=join)
    else:
        combined_frame = input_frame.join(additional_frame, on=input_data.index_name, how=join)
    combined = ForecastInputDataset(
        data=combined_frame,
        sample_interval=input_data.sample_interval,
        target_column=input_data.target_column,
        sample_weight_column=input_data.sample_weight_column,
        forecast_start=input_data.forecast_start,
    )
    combined.timestamp_in_index = input_data.timestamp_in_index
    return combined


__all__ = ["combine_forecast_input_datasets"]
