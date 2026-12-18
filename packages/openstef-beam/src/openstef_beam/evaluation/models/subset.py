# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Data models for evaluation subsets and metrics.

Provides structures for organizing forecast evaluation data into meaningful subsets
with their corresponding ground truth and predictions. Includes metric containers
that support both quantile-specific and global performance measurements.
"""

from collections import defaultdict
from datetime import datetime
from typing import Any, Literal

import narwhals as nw

from openstef_beam.evaluation.models.window import Window
from openstef_core.base_model import BaseModel, FloatOrNan
from openstef_core.types import Quantile, QuantileOrGlobal

MetricsDict = dict[str, FloatOrNan]
QuantileMetricsDict = dict[QuantileOrGlobal, MetricsDict]


class SubsetMetric(BaseModel):
    """Container for evaluation metrics computed on a data subset.

    Stores performance metrics organized by quantile and window, enabling
    detailed analysis of forecast quality across different probability levels
    and temporal periods.
    """

    window: Window | Literal["global"]
    timestamp: datetime
    metrics: QuantileMetricsDict

    def get_quantiles(self) -> list[Quantile]:
        """Return a list of quantiles present in the metrics.

        Returns:
            Sorted list of quantile values (excluding 'global').
        """
        return sorted([q for q in self.metrics if q != "global"])

    def to_dataframe(self, *, backend: Literal["pandas", "polars"] = "pandas") -> nw.DataFrame[Any]:
        """Convert the metrics to an eager Narwhals DataFrame.

        Returns:
            DataFrame with quantiles as a column and metric names as columns.
        """
        rows = [{"quantile": quantile, **metric_dict} for quantile, metric_dict in self.metrics.items()]
        columns = dict.fromkeys(column for row in rows for column in row)
        data = {column: [row.get(column) for row in rows] for column in columns}
        return nw.from_dict(data, backend=backend)

    def get_metric(self, quantile: QuantileOrGlobal, metric_name: str) -> FloatOrNan | None:
        """Retrieve a specific metric value for a given quantile.

        Args:
            quantile: The quantile level or 'global'.
            metric_name: The name of the metric to retrieve.

        Returns:
            The metric value if it exists, otherwise None.
        """
        return self.metrics.get(quantile, {}).get(metric_name)

    def to_flat_dict(self, prefix: str = "") -> dict[str, float]:
        """Flatten metrics into a single dict suitable for logging (e.g. MLflow).

        Each key is ``{prefix}{quantile}_{metric_name}``.

        Args:
            prefix: String prepended to every key.

        Returns:
            Flat mapping of metric names to values.
        """
        return {
            f"{prefix}{quantile}_{metric_name}": value
            for quantile, metrics_dict in self.metrics.items()
            for metric_name, value in metrics_dict.items()
        }


def merge_quantile_metrics(metrics_list: list[QuantileMetricsDict]) -> QuantileMetricsDict:
    """Merge multiple quantile metrics dictionaries into a single one.

    Args:
        metrics_list: List of quantile metrics dictionaries to merge.

    Returns:
        Combined dictionary with all metrics from input dictionaries.
    """
    merged_metrics: QuantileMetricsDict = defaultdict(dict)
    for metrics in metrics_list:
        for quantile, metric_dict in metrics.items():
            merged_metrics[quantile].update(metric_dict)

    return merged_metrics
