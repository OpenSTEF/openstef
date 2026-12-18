# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Helper functions shared between evaluation metric providers."""

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import narwhals as nw
import numpy as np
import numpy.typing as npt
from narwhals.typing import IntoSeries

from openstef_beam.evaluation.models.subset import QuantileMetricsDict
from openstef_beam.evaluation.models.window import Filtering
from openstef_core.datasets import ForecastDataset
from openstef_core.datasets.dataframe import collect_if_lazy
from openstef_core.types import AvailableAt, Quantile

type SymmetricQuantileMetric = Callable[..., float]
type ReferenceForecastBuilder = Callable[..., ForecastDataset]


def rolling_quantile_reference_forecast(
    measurements: nw.DataFrame | nw.LazyFrame,
    index: nw.Series[IntoSeries],
    sample_interval: timedelta,
    quantiles: list[Quantile],
    *,
    reference_filtering: Filtering,
    context_length: timedelta,
    minimum_coverage: float,
) -> ForecastDataset:
    """Build time-based rolling quantiles from timestamped Narwhals Series.

    Windows use the open-left, closed-right interval ``(cutoff - context_length, cutoff]``,
    matching pandas' time-based rolling-window semantics.
    """
    target_timestamps = index.to_list()
    if isinstance(reference_filtering, AvailableAt):
        cutoff_timestamps = reference_filtering.apply_index(index).to_list()
    else:
        cutoff_timestamps = [timestamp - reference_filtering.value for timestamp in target_timestamps]

    measurement_frame = collect_if_lazy(measurements)
    measurement_columns = [column for column in measurement_frame.columns if column != "timestamp"]
    if len(measurement_columns) != 1:
        raise ValueError("Reference measurements must contain one value column besides 'timestamp'.")
    measurement_index = measurement_frame.get_column("timestamp").to_list()
    measurement_values = measurement_frame.get_column(measurement_columns[0]).to_list()
    measurement_pairs = sorted(
        (timestamp, float(value))
        for timestamp, value in zip(measurement_index, measurement_values, strict=True)
        if value is not None and not math.isnan(float(value))
    )
    measurement_timestamps = [timestamp for timestamp, _ in measurement_pairs]
    measurement_values = [value for _, value in measurement_pairs]
    minimum_periods = math.ceil(minimum_coverage * context_length / sample_interval)
    quantile_values: dict[str, list[float]] = {quantile.format(): [] for quantile in quantiles}

    for cutoff in cutoff_timestamps:
        window_start = bisect_right(measurement_timestamps, cutoff - context_length)
        window_end = bisect_right(measurement_timestamps, cutoff)
        values_in_window = measurement_values[window_start:window_end]
        if not values_in_window or len(values_in_window) < minimum_periods:
            for values in quantile_values.values():
                values.append(float("nan"))
            continue

        values_by_quantile = np.quantile(values_in_window, [float(quantile) for quantile in quantiles])
        for quantile, value in zip(quantiles, values_by_quantile, strict=True):
            quantile_values[quantile.format()].append(float(value))

    reference_data = nw.from_dict(
        {"timestamp": target_timestamps, **quantile_values},
        backend=index.implementation,
    )
    return ForecastDataset(data=reference_data, sample_interval=sample_interval)


def compute_symmetric_quantile_metrics(
    y_true: npt.NDArray[np.floating],
    y_pred: npt.NDArray[np.floating],
    quantiles: Sequence[Quantile],
    metric_name: str,
    metric: SymmetricQuantileMetric,
    *,
    selected_quantiles: Sequence[Quantile] | None = None,
    **metric_kwargs: Any,
) -> QuantileMetricsDict:
    """Compute metrics for quantiles that have a complementary quantile.

    For each selected quantile, the helper finds its complementary quantile
    (``1 - q``), orders the corresponding predictions as lower and upper bounds,
    and computes the supplied interval metric. Median quantiles and quantiles
    without a complementary counterpart are skipped.

    Args:
        y_true: True values with shape (num_samples,).
        y_pred: Predicted values with shape (num_samples, num_quantiles).
        quantiles: Quantiles used for prediction, in the same order as y_pred columns.
        metric_name: Name under which to store the computed metric.
        metric: Callable that computes a metric from true values and interval bounds.
        selected_quantiles: Optional subset of quantiles to compute metrics for.
        metric_kwargs: Additional keyword arguments passed to the metric callable.

    Returns:
        QuantileMetricsDict containing metric values for matching quantile pairs.
    """
    quantile_indices = {quantile: index for index, quantile in enumerate(quantiles)}
    metrics: QuantileMetricsDict = {}

    for quantile, quantile_index in quantile_indices.items():
        if selected_quantiles is not None and quantile not in selected_quantiles:
            continue

        complementary_quantile = quantile.complementary()
        if quantile == complementary_quantile:
            continue

        complementary_index = quantile_indices.get(complementary_quantile)
        if complementary_index is None:
            continue

        if quantile < complementary_quantile:
            lower_pred = y_pred[:, quantile_index]
            upper_pred = y_pred[:, complementary_index]
        else:
            lower_pred = y_pred[:, complementary_index]
            upper_pred = y_pred[:, quantile_index]

        metrics[quantile] = {
            metric_name: metric(
                y_true=y_true,
                y_pred_lower_q=lower_pred,
                y_pred_upper_q=upper_pred,
                **metric_kwargs,
            )
        }

    return metrics


__all__ = [
    "ReferenceForecastBuilder",
    "compute_symmetric_quantile_metrics",
    "rolling_quantile_reference_forecast",
]
