# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Quantile forecast ordering correction.

Ensures quantile forecasts maintain monotonic ordering (e.g., q10 ≤ q50 ≤ q90)
by sorting predictions across quantile columns. This fixes violations that can
occur when quantiles are predicted independently.
"""

from typing import override

import narwhals as nw
import numpy as np

from openstef_core.datasets import ForecastDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals, to_native
from openstef_core.mixins import Transform


class QuantileSorter(Transform[ForecastDataset, ForecastDataset]):
    """Sort quantile forecasts to enforce monotonic ordering.

    Probabilistic forecasts should have higher quantiles predict higher values
    (e.g., the 90th percentile should be greater than the 10th percentile). When
    quantiles are predicted independently, this property can be violated. This
    transform corrects violations by sorting quantile predictions for each time step.

    The transform is stateless and requires no fitting.

    Example:
        Basic usage with a forecast dataset

        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import ForecastDataset
        >>> # Create sample data with unsorted quantiles
        >>> data = pd.DataFrame({
        ...     'quantile_P10': [1.0, 2.0, 3.0],
        ...     'quantile_P50': [0.5, 1.5, 2.5],  # Violates ordering
        ...     'quantile_P90': [2.0, 3.0, 4.0]
        ... }, index=pd.date_range('2025-01-01', periods=3, freq='h'))
        >>> dataset = ForecastDataset(
        ...     data=data,
        ...     sample_interval=timedelta(hours=1)
        ... )
        >>> sorter = QuantileSorter()
        >>> sorted_dataset = sorter.transform(data=dataset)
        >>> # Now quantile_P10 <= quantile_P50 <= quantile_P90 for each time step
        >>> sorted_dataset.to_native().iloc[0].values.tolist()
        [0.5, 1.0, 2.0]
    """

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: ForecastDataset) -> None:
        pass  # noop - stateless transform

    @override
    def transform(self, data: ForecastDataset) -> ForecastDataset:
        quantile_columns = [quantile.format() for quantile in sorted(data.quantiles)]

        # Sort the finite values without moving missing quantiles to other probability levels.
        frame = into_narwhals(data.data)
        quantile_data = collect_if_lazy(frame.select(quantile_columns))
        values = np.asarray(
            [
                [float(value) if value is not None else np.nan for value in quantile_data.get_column(column).to_list()]
                for column in quantile_columns
            ],
            dtype=np.float64,
        ).T
        valid = np.isfinite(values)
        if valid.all():
            sorted_values = np.sort(values, axis=1)
        else:
            # Sort finite values first within each row, keeping their original dtype.
            sort_order = np.lexsort((np.where(valid, values, 0), ~valid), axis=1)
            packed_values = np.take_along_axis(values, sort_order, axis=1)
            packed_valid = np.take_along_axis(valid, sort_order, axis=1)
            sorted_values = values.copy()
            sorted_values[valid] = packed_values[packed_valid]

        sorted_columns = [
            nw.new_series(column, sorted_values[:, index].tolist(), backend=frame.implementation)
            for index, column in enumerate(quantile_columns)
        ]
        predictions = to_native(frame.with_columns(sorted_columns))
        return data._copy_with_data(data=predictions)  # noqa: SLF001 - safe - invariant is preserved


__all__ = ["QuantileSorter"]
