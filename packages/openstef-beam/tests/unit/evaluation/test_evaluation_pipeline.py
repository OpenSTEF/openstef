# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import UTC, datetime, timedelta
from typing import Literal

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

from openstef_beam.evaluation.evaluation_pipeline import EvaluationConfig, EvaluationPipeline
from openstef_beam.evaluation.models import EvaluationReport, EvaluationSubsetReport, SubsetMetric, Window
from openstef_core.datasets import ForecastInputDataset, TimeSeriesDataset, VersionedTimeSeriesDataset
from openstef_core.exceptions import MissingColumnsError
from openstef_core.testing import create_timeseries_dataset
from openstef_core.types import AvailableAt, LeadTime, Quantile
from tests.utils.mocks import DummyMetricProvider


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_subset_metric_to_dataframe_returns_narwhals_frame(backend: Literal["pandas", "polars"]) -> None:
    # Arrange
    if backend == "polars":
        pytest.importorskip("polars")
    metric = SubsetMetric(
        window="global",
        timestamp=datetime.fromisoformat("2020-01-01T00:00:00"),
        metrics={"global": {"mae": 1.0, "rmse": 2.0}},
    )

    # Act
    frame = metric.to_dataframe(backend=backend)

    # Assert
    assert isinstance(frame, nw.DataFrame)
    assert frame.columns == ["quantile", "mae", "rmse"]
    assert frame.get_column("quantile").to_list() == ["global"]
    assert frame.get_column("mae").to_list() == [1.0]
    assert frame.get_column("rmse").to_list() == [2.0]


@pytest.fixture
def predictions_dataset() -> TimeSeriesDataset:
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [1, 2, 3, 4],
                "quantile_P90": [1, 2, 3, 4],
                "available_at": pd.date_range("2020-01-01T00:00", periods=4, freq="h") - timedelta(hours=48),
            },
            index=pd.date_range("2020-01-01T00:00", periods=4, freq="h"),
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def minimal_ground_truth_dataset() -> VersionedTimeSeriesDataset:
    return VersionedTimeSeriesDataset.from_dataframe(
        data=pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01T00:00", periods=4, freq="h"),
                "target": [1, 2, 3, 4],
                "available_at": pd.date_range("2020-01-01T00:00", periods=4, freq="h"),
            }
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def minimal_config() -> EvaluationConfig:
    return EvaluationConfig(
        available_ats=[AvailableAt.from_string("D-1T00:00")],
        lead_times=[LeadTime.from_string("PT1H")],
        windows=[Window(lag=timedelta(hours=0), size=timedelta(hours=2), stride=timedelta(hours=1))],
    )


def test_run_raises_on_missing_quantile_column(
    predictions_dataset: VersionedTimeSeriesDataset, minimal_ground_truth_dataset: VersionedTimeSeriesDataset
):
    # Arrange
    config = EvaluationConfig(
        available_ats=[AvailableAt.from_string("D-1T00:00")],
        lead_times=[LeadTime.from_string("PT1H")],
        windows=[Window(lag=timedelta(hours=0), size=timedelta(hours=2), stride=timedelta(hours=1))],
    )
    pipeline = EvaluationPipeline(
        config=config,
        window_metric_providers=[DummyMetricProvider()],
        global_metric_providers=[DummyMetricProvider()],
        quantiles=[Quantile(0.5), Quantile(0.9), Quantile(0.1)],  # 0.1 is missing in predictions
    )

    # Act / Assert
    with pytest.raises(MissingColumnsError, match="quantile_P10"):
        pipeline.run(
            predictions=predictions_dataset,
            ground_truth=minimal_ground_truth_dataset,
            target_column="target",
        )


def test_run_returns_evaluation_report(
    minimal_config: EvaluationConfig,
    predictions_dataset: VersionedTimeSeriesDataset,
    minimal_ground_truth_dataset: VersionedTimeSeriesDataset,
):
    # Arrange
    pipeline = EvaluationPipeline(
        config=minimal_config,
        window_metric_providers=[DummyMetricProvider(value=2.0)],
        global_metric_providers=[DummyMetricProvider(value=3.0)],
        quantiles=[Quantile(0.5), Quantile(0.9)],
    )

    # Act
    report = pipeline.run(
        predictions=predictions_dataset, ground_truth=minimal_ground_truth_dataset, target_column="target"
    )

    # Assert
    assert isinstance(report, EvaluationReport)
    assert len(report.subset_reports) == 2

    for subset_report in report.subset_reports:
        assert isinstance(subset_report, EvaluationSubsetReport)
        assert all(isinstance(m, SubsetMetric) for m in subset_report.metrics)
        # 4 hourly datapoints mean 2 computed windows and 1 global window
        assert sum(1 for m in subset_report.metrics if m.window == "global") == 1
        assert sum(1 for m in subset_report.metrics if m.window != "global") == 2
        # Check that dummy metrics are present
        assert any(m.metrics.get("global", {}).get("dummy_metric") == 2.0 for m in subset_report.metrics)
        assert all(
            m.metrics.get("global", {}).get("dummy_metric") == 3.0
            for m in subset_report.metrics
            if m.window == "global"
        )


def test_iterate_subsets_casts_prediction_index_to_ground_truth_precision(minimal_config: EvaluationConfig) -> None:
    # Arrange
    pl = pytest.importorskip("polars")
    timestamps = [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(hours=hour) for hour in range(4)]
    ground_truth = VersionedTimeSeriesDataset.from_dataframe(
        data=pl.DataFrame(
            {
                "timestamp": pl.Series("timestamp", timestamps, dtype=pl.Datetime("ns", "UTC")),
                "target": [1, 2, 3, 4],
                "available_at": pl.Series("available_at", timestamps, dtype=pl.Datetime("ns", "UTC")),
            }
        ),
        sample_interval=timedelta(hours=1),
    )
    predictions = VersionedTimeSeriesDataset.from_dataframe(
        data=pl.DataFrame(
            {
                "timestamp": pl.Series("timestamp", timestamps, dtype=pl.Datetime("us", "UTC")),
                "quantile_P50": [1, 2, 3, 4],
                "quantile_P90": [1, 2, 3, 4],
                "available_at": pl.Series(
                    "available_at",
                    [timestamp - timedelta(hours=48) for timestamp in timestamps],
                    dtype=pl.Datetime("us", "UTC"),
                ),
            }
        ),
        sample_interval=timedelta(hours=1),
    )
    ground_truth_data = ForecastInputDataset.from_timeseries(
        dataset=ground_truth.select_version(),
        target_column="target",
    )
    pipeline = EvaluationPipeline(
        config=minimal_config,
        window_metric_providers=[DummyMetricProvider()],
        global_metric_providers=[DummyMetricProvider()],
        quantiles=[Quantile(0.5), Quantile(0.9)],
    )

    # Act
    subsets = list(
        pipeline._iterate_subsets(
            predictions=predictions,
            ground_truth_data=ground_truth_data,
            target_column="target",
        )
    )

    # Assert
    assert len(subsets) == 2
    assert all(
        subset.data.schema["timestamp"] == ground_truth_data.data.schema["timestamp"] for _, subset in subsets
    )


def test_ground_truth_with_nans_are_dropped(minimal_config: EvaluationConfig):
    """Test that ground truth with NaNs doesn't cause issues in evaluation."""
    # Arrange
    index = pd.date_range("2020-01-01T00:00", periods=4, freq="h")

    ground_truth = create_timeseries_dataset(
        index=index,
        target=[1.0, 2.0, np.nan, 4.0],
        available_at=index,
    )

    predictions = create_timeseries_dataset(
        index=index,
        quantile_P50=[1.0, 2.0, 3.0, 4.0],
        quantile_P90=[1.5, 2.5, 3.5, 4.5],
        available_at=index - timedelta(hours=48),
    )

    pipeline = EvaluationPipeline(
        config=minimal_config,
        window_metric_providers=[DummyMetricProvider()],
        global_metric_providers=[DummyMetricProvider()],
        quantiles=[Quantile(0.5), Quantile(0.9)],
    )

    # Act
    report = pipeline.run(predictions=predictions, ground_truth=ground_truth, target_column="target")

    # Assert - NaNs should be dropped, evaluation should succeed
    assert isinstance(report, EvaluationReport)
    for subset_report in report.subset_reports:
        target = subset_report.subset.target_series
        assert target is not None
        assert not target.is_nan().any()
