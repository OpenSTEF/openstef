# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Forecast mean and standard deviation calculated from available quantiles."""

from typing import ClassVar, override

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from openstef_core.datasets import ForecastDataset
from openstef_core.datasets.dataframe import collect_if_lazy, hstack_columns, into_narwhals
from openstef_core.mixins import Transform


class QuantileMomentsAdder(BaseModel, Transform[ForecastDataset, ForecastDataset]):
    """Add forecast mean and standard deviation over the available probability range.

    Apply after quantile crossing correction. For one forecast row, let
    p_1 < ... < p_n be the probability levels of its n finite quantile values.
    Let Q(p) be the forecast quantile function and q_i = Q(p_i) the forecast
    value at level p_i. For each adjacent pair i = 1, ..., n - 1, let
    dp_i = p_(i+1) - p_i be its probability width. The total covered span is
    M = p_n - p_1.

    The trapezoidal estimates over this span are::

        mean = sum_i dp_i * (q_i + q_(i+1)) / (2 * M)
        variance = sum_i dp_i * ((q_i - mean)**2 + (q_(i+1) - mean)**2) / (2 * M)
        stdev = sqrt(variance)

    Both sums run over the n - 1 adjacent pairs. Each row uses its own
    endpoints. Missing interior quantiles are skipped, so the surrounding
    valid levels become adjacent. The tails outside the span are not
    extrapolated. Both outputs are NaN if too few quantiles are finite, the
    span is zero, or a quantile crossing remains. An input dataset with
    fewer than two quantile columns raises ValueError. For P50-only forecasts,
    use ``ResidualsStandardDeviationAdder``.

    Example:
        >>> import pandas as pd
        >>> from openstef_core.datasets import ForecastDataset
        >>> forecasts = ForecastDataset(pd.DataFrame(
        ...     {"quantile_P10": [2.0], "quantile_P90": [6.0]},
        ...     index=pd.date_range("2026-01-01", periods=1, tz="UTC", freq="15min"),
        ... ))
        >>> result = QuantileMomentsAdder().transform(forecasts)
        >>> result.forecast_mean_series.tolist()
        [4.0]
        >>> result.standard_deviation_series.tolist()
        [2.0]
    """

    _MIN_QUANTILES_FOR_INTEGRATION: ClassVar[int] = 2

    min_valid_quantiles: int = Field(
        default=_MIN_QUANTILES_FOR_INTEGRATION,
        ge=_MIN_QUANTILES_FOR_INTEGRATION,
        description="Minimum number of finite quantiles per row. Two points form one integration interval.",
    )

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: ForecastDataset) -> None:
        pass  # No historical data is needed.

    def _select_usable_quantiles(
        self,
        quantile_values: npt.NDArray[np.float64],
        probabilities: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.intp]]:
        """Select usable rows and the quantile columns to integrate over.

        A row needs at least ``min_valid_quantiles`` finite values, a positive
        probability span, and no decrease in values along probability order.
        The caller supplies at least two columns in ascending probability order.

        Args:
            quantile_values: Forecast values, shape (n_rows, n_quantiles).
                Non-finite entries are treated as missing.
            probabilities: Ascending probability levels, shape (n_quantiles,).

        Returns:
            A tuple ``(usable_rows, source_index)``. ``usable_rows`` is a boolean
            mask of shape (n_rows,). ``source_index`` has shape
            (n_rows, n_quantiles): finite columns come first in probability
            order, then the last finite column is repeated. These repeated
            points add zero probability width. Indices for rows without any
            finite values are placeholders; those rows are never usable.
        """
        is_finite = np.isfinite(quantile_values)
        n_valid = is_finite.sum(axis=1)
        source_order = np.argsort(~is_finite, axis=1, kind="stable")
        pad_positions = np.minimum(np.arange(probabilities.size), np.maximum(n_valid - 1, 0)[:, None])
        source_index = np.take_along_axis(source_order, pad_positions, axis=1)

        valid_probabilities = probabilities[source_index]
        valid_values = np.take_along_axis(np.where(is_finite, quantile_values, 0.0), source_index, axis=1)
        probability_span = valid_probabilities[:, -1] - valid_probabilities[:, 0]
        has_crossing = (valid_values[:, 1:] < valid_values[:, :-1]).any(axis=1)
        usable_rows = (n_valid >= self.min_valid_quantiles) & (probability_span > 0) & ~has_crossing
        return usable_rows, source_index

    @override
    def transform(self, data: ForecastDataset) -> ForecastDataset:
        """Add moments to rows with sufficient usable quantiles.

        Raises:
            ValueError: If the dataset contains fewer than two quantile columns.
        """
        quantiles = sorted(data.quantiles)
        if len(quantiles) < self._MIN_QUANTILES_FOR_INTEGRATION:
            raise ValueError(
                "QuantileMomentsAdder requires at least two quantile columns. "
                "For P50-only forecasts, use ResidualsStandardDeviationAdder."
            )
        probabilities = np.asarray(quantiles, dtype=float)
        columns = [quantile.format() for quantile in quantiles]
        frame = into_narwhals(data.data)
        quantile_data = collect_if_lazy(frame.select(columns))
        quantile_values = np.asarray(
            [
                [float(value) if value is not None else np.nan for value in quantile_data.get_column(column).to_list()]
                for column in columns
            ],
            dtype=np.float64,
        ).T
        forecast_mean = np.full(len(quantile_values), np.nan)
        forecast_std = np.full(len(quantile_values), np.nan)
        if quantile_values.shape[1] >= self.min_valid_quantiles:
            usable_rows, source_index = self._select_usable_quantiles(quantile_values, probabilities)
            selected = source_index[usable_rows]
            levels = probabilities[selected]
            values = np.take_along_axis(quantile_values[usable_rows], selected, axis=1)
            probability_span = levels[:, -1] - levels[:, 0]

            # Center at the first value to preserve zero variance for constant rows.
            first_value = values[:, 0]
            centered_values = values - first_value[:, None]
            centered_mean = np.trapezoid(centered_values, x=levels, axis=1) / probability_span
            variance = (
                np.trapezoid((centered_values - centered_mean[:, None]) ** 2, x=levels, axis=1) / probability_span
            )
            forecast_mean[usable_rows] = first_value + centered_mean
            forecast_std[usable_rows] = np.sqrt(variance)

        transformed_data = hstack_columns(
            data.data,
            {
                data.forecast_mean_column: forecast_mean.tolist(),
                data.standard_deviation_column: forecast_std.tolist(),
            },
        )
        return data._copy_with_data(transformed_data)  # noqa: SLF001 - safe - invariant is preserved


__all__ = ["QuantileMomentsAdder"]
