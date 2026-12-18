# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import datetime
from typing import Any, override

import pandas as pd
from pydantic import ConfigDict

from openstef_beam.backtesting.backtest_forecaster import BacktestForecasterConfig, BacktestForecasterMixin
from openstef_beam.backtesting.restricted_horizon_timeseries import RestrictedHorizonVersionedTimeSeries
from openstef_beam.benchmarking import BenchmarkTarget, TargetProvider
from openstef_beam.evaluation.metric_providers import MetricProvider, QuantileMetricsDict
from openstef_core.datasets import ForecastDataset, ForecastInputDataset, TimeSeriesDataset, VersionedTimeSeriesDataset
from openstef_core.types import Q, Quantile


class DummyMetricProvider(MetricProvider):
    """Returns a constant metric for every call."""

    value: float = 1.0

    @override
    def __call__(
        self, subset: ForecastDataset, full_ground_truth: ForecastInputDataset | None = None
    ) -> QuantileMetricsDict:
        # Return metrics for global since test is not using actual quantile data
        result: QuantileMetricsDict = {"global": {"dummy_metric": self.value}}
        return result


class MockMetricsProvider(MetricProvider):
    """Mock implementation of a MetricProvider for testing purposes."""

    mocked_result: QuantileMetricsDict

    @override
    def __call__(
        self, subset: ForecastDataset, full_ground_truth: ForecastInputDataset | None = None
    ) -> QuantileMetricsDict:
        return self.mocked_result


class MockFigure:
    def __init__(self):
        self.data = []
        self.layout = type("Layout", (), {"title": type("Title", (), {"text": "Test Plot"})})()


class MockTargetProvider(TargetProvider[BenchmarkTarget, None]):
    """Test implementation of TargetProvider for testing."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        strict=False,
    )

    targets: list[BenchmarkTarget]
    measurements: VersionedTimeSeriesDataset
    predictors: VersionedTimeSeriesDataset
    metrics: list[MetricProvider]

    @override
    def get_targets(self, filter_args: Any = None) -> list[BenchmarkTarget]:
        targets = self.targets
        if filter_args is not None:
            targets = [t for t in targets if t.name == filter_args.name]
        return targets

    @override
    def get_measurements_for_target(self, target: BenchmarkTarget) -> VersionedTimeSeriesDataset:
        return self.measurements

    @override
    def get_predictors_for_target(self, target: BenchmarkTarget) -> VersionedTimeSeriesDataset:
        return self.predictors

    @override
    def get_metrics_for_target(self, target: BenchmarkTarget) -> list[MetricProvider]:
        return self.metrics

    @override
    def get_evaluation_mask_for_target(self, target: BenchmarkTarget) -> list[datetime] | None:
        return None


class MockForecaster(BacktestForecasterMixin):
    """Simplified mock implementation of ModelInterface."""

    def __init__(
        self,
        config: BacktestForecasterConfig,
        quantiles: list[Quantile] | None = None,
    ):
        self.config = config
        self._quantiles = quantiles or [Q(0.5)]

    @property
    @override
    def quantiles(self) -> list[Quantile]:
        return self._quantiles

    @override
    def fit(self, data: RestrictedHorizonVersionedTimeSeries) -> None:
        """Mock implementation to satisfy the abstract interface."""

    @override
    def predict(self, data: RestrictedHorizonVersionedTimeSeries) -> TimeSeriesDataset:
        """Mock implementation that returns a simple dataframe with the required quantile columns."""
        # Create a simple prediction dataframe with required quantile columns
        return TimeSeriesDataset(
            data=pd.DataFrame(
                {f"quantile_P{int(q * 100)}": [50.0] for q in self.quantiles},
                index=pd.DatetimeIndex([data.horizon]),
            ),
            sample_interval=data.dataset.sample_interval,
        )
