# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Forecast mean and standard deviation calculated from available quantiles."""

from typing import ClassVar, override

import numpy as np
from pydantic import BaseModel, Field

from openstef_core.datasets import ForecastDataset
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
    span is zero, or a quantile crossing remains.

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

    @override
    def transform(self, data: ForecastDataset) -> ForecastDataset:
        quantiles = sorted(data.quantiles)
        probabilities = np.asarray(quantiles, dtype=float)
        columns = [quantile.format() for quantile in quantiles]
        predictions = data.data[columns].to_numpy(dtype=float, na_value=np.nan)
        means = np.full(len(predictions), np.nan)
        stdevs = np.full(len(predictions), np.nan)
        if predictions.shape[1] >= self.min_valid_quantiles:
            valid = np.isfinite(predictions)
            counts = valid.sum(axis=1)

            # Pack finite values in probability order, then repeat the last valid
            # point so padding contributes zero probability width to the integral.
            order = np.argsort(~valid, axis=1, kind="stable")
            last_valid = np.maximum(counts - 1, 0)
            positions = np.minimum(np.arange(len(quantiles)), last_valid[:, None])
            columns_by_row = np.take_along_axis(order, positions, axis=1)
            levels = probabilities[columns_by_row]
            values = np.take_along_axis(np.where(valid, predictions, 0.0), columns_by_row, axis=1)

            mass = levels[:, -1] - levels[:, 0]
            crossings = (values[:, 1:] < values[:, :-1]).any(axis=1)
            rows = (counts >= self.min_valid_quantiles) & (mass > 0) & ~crossings
            levels = levels[rows]
            values = values[rows]
            mass = mass[rows]

            # Center at the first value to preserve zero variance for constant rows.
            anchor = values[:, 0]
            shifted = values - anchor[:, None]
            mean_shifted = np.trapezoid(shifted, x=levels, axis=1) / mass
            variance = np.trapezoid((shifted - mean_shifted[:, None]) ** 2, x=levels, axis=1) / mass
            means[rows] = anchor + mean_shifted
            stdevs[rows] = np.sqrt(variance)

        return data.pipe_pandas(
            lambda df: df.assign(**{data.forecast_mean_column: means, data.standard_deviation_column: stdevs})
        )


__all__ = ["QuantileMomentsAdder"]
