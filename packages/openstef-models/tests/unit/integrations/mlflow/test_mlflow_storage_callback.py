# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, override

import pandas as pd
import pytest
from packaging.version import Version
from pydantic import PrivateAttr

from openstef_beam.evaluation import SubsetMetric
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.exceptions import ModelNotFoundError, OpenSTEFVersionCompatibilityError, SkipFitting
from openstef_core.mixins.predictor import HyperParams
from openstef_core.types import LeadTime, Q
from openstef_core.versioning import OPENSTEF_VERSION_TAG, get_runtime_openstef_version
from openstef_models.integrations.mlflow import MLFlowStorage, MLFlowStorageCallback
from openstef_models.mixins.callbacks import WorkflowContext
from openstef_models.models.forecasting.forecaster import Forecaster
from openstef_models.models.forecasting_model import ForecastingModel, ModelFitResult
from openstef_models.utils.data_split import DataSplitter
from openstef_models.workflows.custom_forecasting_workflow import CustomForecastingWorkflow

if TYPE_CHECKING:
    from pathlib import Path

    from mlflow.entities import Run

    from openstef_beam.evaluation.metric_providers import MetricDirection


class SimpleTestForecaster(Forecaster):
    """Simple forecaster for testing that stores and restores median value."""

    _median_value: float = PrivateAttr(default=0.0)
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def hparams(self) -> HyperParams:
        return HyperParams()

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @override
    def fit(self, data: ForecastInputDataset, data_val: ForecastInputDataset | None = None) -> None:
        if self._is_fitted:
            return

        self._median_value = float(data.target_series.median())
        self._is_fitted = True

    @override
    def predict(self, data: ForecastInputDataset) -> ForecastDataset:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted")

        forecast_data = pd.DataFrame(
            {quantile.format(): [self._median_value] * len(data.index) for quantile in self.quantiles},
            index=data.index,
        )
        return ForecastDataset(forecast_data, data.sample_interval, data.forecast_start)


@pytest.fixture
def storage(tmp_path: Path) -> MLFlowStorage:
    """Create MLflow storage with temporary paths."""
    return MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        local_artifacts_path=tmp_path / "artifacts",
        artifact_location=(tmp_path / "mlruns").as_uri(),
    )


@pytest.fixture
def callback(storage: MLFlowStorage) -> MLFlowStorageCallback:
    """Create callback with test storage."""
    return MLFlowStorageCallback(storage=storage)


@pytest.fixture
def sample_dataset() -> TimeSeriesDataset:
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {"load": [100.0, 110.0, 120.0, 105.0, 95.0, 115.0, 125.0, 130.0], "value": 100.0},
            index=pd.date_range("2025-01-01", periods=8, freq="h"),
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def workflow(sample_dataset: TimeSeriesDataset) -> CustomForecastingWorkflow:
    """Create a forecasting workflow for testing."""
    horizons = [LeadTime(timedelta(hours=1))]
    quantiles = [Q(0.5)]

    # Disable train/val/test splitting to avoid R^2 warnings with small dataset
    # (R^2 is undefined with less than 2 samples, and splitting 8 samples creates tiny sets)
    model = ForecastingModel(
        forecaster=SimpleTestForecaster(horizons=horizons, quantiles=quantiles),
        data_splitter=DataSplitter(test_fraction=0.0, val_fraction=0.0),
    )

    return CustomForecastingWorkflow(model_id="test_model", model=model)


@pytest.fixture
def fit_result(sample_dataset: TimeSeriesDataset, workflow: CustomForecastingWorkflow) -> ModelFitResult:
    """Create a fit result with metrics for testing."""
    # Fit the model and get the result which includes metrics
    return workflow.model.fit(sample_dataset)


def test_mlflow_storage_callback__on_fit_end__stores_model_and_metrics(
    callback: MLFlowStorageCallback, workflow: CustomForecastingWorkflow, fit_result: ModelFitResult
):
    """Test that on_fit_end stores model, data, and metrics to MLflow."""
    # Arrange
    context = WorkflowContext(workflow=workflow)

    # Act
    callback.on_fit_end(context=context, result=fit_result)

    # Assert - Run was created
    runs = callback.storage.search_latest_runs(model_id=workflow.model_id, limit=1)
    assert len(runs) == 1

    # Assert - Model can be loaded from the run
    run_id = runs[0].info.run_id
    loaded_model = callback.storage.load_run_model(model_id=workflow.model_id, run_id=run_id)
    assert isinstance(loaded_model, ForecastingModel)
    assert loaded_model.is_fitted


def test_mlflow_storage_callback__on_predict_start__loads_model_when_not_fitted(
    callback: MLFlowStorageCallback,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that on_predict_start loads model from MLflow when not fitted."""
    # Arrange - Store a fitted model first
    context = WorkflowContext(workflow=workflow)
    callback.on_fit_end(context=context, result=fit_result)

    # Create a new unfitted workflow
    horizons = [LeadTime(timedelta(hours=1))]
    unfitted_workflow = CustomForecastingWorkflow(
        model_id="test_model",
        model=ForecastingModel(
            forecaster=SimpleTestForecaster(horizons=horizons, quantiles=[Q(0.5)]),
        ),
    )
    unfitted_context = WorkflowContext(workflow=unfitted_workflow)

    def unexpected_get_run(run_id: str) -> Run:
        message = f"Unexpected metadata lookup for run {run_id}."
        raise AssertionError(message)

    monkeypatch.setattr(callback.storage._client, "get_run", unexpected_get_run)

    # Act
    callback.on_predict_start(context=unfitted_context, data=sample_dataset)

    # Assert - Model was loaded and is now fitted
    assert unfitted_context.workflow.model.is_fitted


def test_mlflow_storage_callback__on_predict_start__raises_error_when_no_model_exists(
    callback: MLFlowStorageCallback, sample_dataset: TimeSeriesDataset
):
    """Test that on_predict_start raises ModelNotFoundError when no stored model exists."""
    # Arrange - Create unfitted workflow without any stored runs
    horizons = [LeadTime(timedelta(hours=1))]
    unfitted_workflow = CustomForecastingWorkflow(
        model_id="nonexistent_model",
        model=ForecastingModel(
            forecaster=SimpleTestForecaster(horizons=horizons, quantiles=[Q(0.5)]),
        ),
    )
    context = WorkflowContext(workflow=unfitted_workflow)

    # Act & Assert
    with pytest.raises(ModelNotFoundError, match="nonexistent_model"):
        callback.on_predict_start(context=context, data=sample_dataset)


def test_mlflow_storage_callback__on_predict_start__rejects_incompatible_version(
    callback: MLFlowStorageCallback,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    # Arrange
    callback.storage.enforce_version_compatibility = True
    callback.on_fit_end(context=WorkflowContext(workflow=workflow), result=fit_result)
    run = callback.storage.search_latest_runs(model_id=workflow.model_id)[0]
    runtime_version = Version(get_runtime_openstef_version())
    incompatible_version = f"{runtime_version.major + 1}.{runtime_version.minor}.0"
    callback.storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)
    unfitted_workflow = CustomForecastingWorkflow(
        model_id=workflow.model_id,
        model=ForecastingModel(
            forecaster=SimpleTestForecaster(horizons=[LeadTime(timedelta(hours=1))], quantiles=[Q(0.5)]),
        ),
    )
    context = WorkflowContext(workflow=unfitted_workflow)

    # Act / Assert
    with pytest.raises(OpenSTEFVersionCompatibilityError, match="incompatible or missing OpenSTEF version tag"):
        callback.on_predict_start(context=context, data=sample_dataset)


def test_mlflow_storage_callback__on_predict_start__rejects_missing_version(
    callback: MLFlowStorageCallback,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    # Arrange
    callback.storage.enforce_version_compatibility = True
    callback.on_fit_end(context=WorkflowContext(workflow=workflow), result=fit_result)
    run = callback.storage.search_latest_runs(model_id=workflow.model_id)[0]
    callback.storage._client.delete_tag(run.info.run_id, OPENSTEF_VERSION_TAG)
    unfitted_workflow = CustomForecastingWorkflow(
        model_id=workflow.model_id,
        model=ForecastingModel(
            forecaster=SimpleTestForecaster(horizons=[LeadTime(timedelta(hours=1))], quantiles=[Q(0.5)]),
        ),
    )
    context = WorkflowContext(workflow=unfitted_workflow)

    # Act / Assert
    with pytest.raises(OpenSTEFVersionCompatibilityError, match="incompatible or missing OpenSTEF version tag"):
        callback.on_predict_start(context=context, data=sample_dataset)


def test_mlflow_storage_callback__on_fit_start__retries_incompatible_recent_model(
    callback: MLFlowStorageCallback,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
):
    # Arrange
    callback.storage.enforce_version_compatibility = True
    callback.on_fit_end(context=WorkflowContext(workflow=workflow), result=fit_result)
    run = callback.storage.search_latest_runs(model_id=workflow.model_id)[0]
    runtime_version = Version(get_runtime_openstef_version())
    incompatible_version = f"{runtime_version.major + 1}.{runtime_version.minor}.0"
    callback.storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)

    # Act
    callback.on_fit_start(context=WorkflowContext(workflow=workflow), data=fit_result.input_dataset)


def test_mlflow_storage_callback__on_fit_start__allows_incompatible_recent_model_when_enforcement_is_disabled(
    callback: MLFlowStorageCallback,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
):
    # Arrange
    callback.storage.enforce_version_compatibility = False
    callback.on_fit_end(context=WorkflowContext(workflow=workflow), result=fit_result)
    run = callback.storage.search_latest_runs(model_id=workflow.model_id)[0]
    current_version = Version(get_runtime_openstef_version())
    incompatible_version = f"{current_version.major + 1}.{current_version.minor}.0"
    callback.storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)

    # Act / Assert
    with pytest.raises(SkipFitting, match="recent enough"):
        callback.on_fit_start(context=WorkflowContext(workflow=workflow), data=fit_result.input_dataset)


@pytest.mark.parametrize(
    ("max_age", "wait_seconds", "should_skip"),
    [
        pytest.param(timedelta(days=7), 0, True, id="recent_model_skip"),
        pytest.param(timedelta(seconds=1), 2, False, id="old_model_refit"),
    ],
)
def test_mlflow_storage_callback__on_fit_start__model_reuse_logic(
    storage: MLFlowStorage,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    max_age: timedelta,
    wait_seconds: int,
    should_skip: bool,
):
    """Test that on_fit_start skips fitting when model is recent enough."""
    # Arrange - Create callback with specific max age
    callback = MLFlowStorageCallback(storage=storage, model_reuse_max_age=max_age)

    # Store an initial model
    context = WorkflowContext(workflow=workflow)
    callback.on_fit_end(context=context, result=fit_result)

    # Wait if needed for the old model test case
    if wait_seconds > 0:
        time.sleep(wait_seconds)

    # Act & Assert
    if should_skip:
        with pytest.raises(SkipFitting, match="Model is recent enough"):
            callback.on_fit_start(context=context, data=fit_result.input_dataset)
    else:
        # Should not raise - model is too old
        callback.on_fit_start(context=context, data=fit_result.input_dataset)


def test_mlflow_storage_callback__model_selection__keeps_better_model(
    storage: MLFlowStorage,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that model selection keeps the better performing model."""
    # Arrange - Create callback with R2 metric (capital letters)
    callback = MLFlowStorageCallback(
        storage=storage,
        model_selection_metric=(Q(0.5), "R2", "higher_is_better"),
    )

    # Store an initial model with good performance
    context = WorkflowContext(workflow=workflow)
    callback.on_fit_end(context=context, result=fit_result)

    # Create a new "worse" model by manually setting a bad median value
    worse_horizons = [LeadTime(timedelta(hours=1))]
    worse_forecaster = SimpleTestForecaster(horizons=worse_horizons, quantiles=[Q(0.5)])
    worse_forecaster._median_value = 50.0  # Much lower than actual values (~110)
    worse_forecaster._is_fitted = True

    # Disable splits for worse model too to avoid R^2 warnings
    worse_model = ForecastingModel(
        forecaster=worse_forecaster,
        data_splitter=DataSplitter(test_fraction=0.0, val_fraction=0.0),
    )

    # Create a worse result by fitting with the worse model
    worse_result = worse_model.fit(sample_dataset)

    worse_workflow = CustomForecastingWorkflow(model_id="test_model", model=worse_model)
    worse_context = WorkflowContext(workflow=worse_workflow)

    def unexpected_get_run(run_id: str) -> Run:
        message = f"Unexpected metadata lookup for run {run_id}."
        raise AssertionError(message)

    monkeypatch.setattr(storage._client, "get_run", unexpected_get_run)

    # Act & Assert - Should raise SkipFitting because new model is worse
    with pytest.raises(SkipFitting, match="New model did not improve"):
        callback.on_fit_end(context=worse_context, result=worse_result)


@pytest.mark.parametrize(
    ("metric_name", "direction", "old_metric", "new_metric", "expected"),
    [
        pytest.param("R2", "higher_is_better", 0.8, 0.7, True, id="positive_slightly_worse"),
        pytest.param("R2", "higher_is_better", 0.8, 0.6, False, id="positive_much_worse"),
        pytest.param("R2", "higher_is_better", -0.5, -0.45, True, id="negative_better"),
        pytest.param("R2", "higher_is_better", -0.5, -0.5, True, id="negative_equal"),
        pytest.param("R2", "higher_is_better", -0.5, -0.55, True, id="negative_slightly_worse"),
        pytest.param("R2", "higher_is_better", -0.5, -0.7, False, id="negative_much_worse"),
        pytest.param("rMAE", "lower_is_better", 0.5, 0.55, True, id="error_slightly_worse"),
        pytest.param("rMAE", "lower_is_better", 0.5, 0.65, False, id="error_much_worse"),
    ],
)
def test_mlflow_storage_callback__model_selection__penalty_favors_new_model(
    storage: MLFlowStorage,
    metric_name: str,
    direction: MetricDirection,
    old_metric: float,
    new_metric: float,
    expected: bool,
):
    """Test that a new model may score slightly worse than the old one, also when scores are negative."""
    # Arrange
    callback = MLFlowStorageCallback(
        storage=storage,
        model_selection_metric=(Q(0.5), metric_name, direction),
        model_selection_old_model_penalty=1.2,
    )
    old_metrics, new_metrics = (
        SubsetMetric(window="global", timestamp=datetime.now(UTC), metrics={Q(0.5): {metric_name: value}})
        for value in (old_metric, new_metric)
    )

    # Act
    result = callback._check_is_new_model_better(old_metrics=old_metrics, new_metrics=new_metrics)

    # Assert
    assert result == expected


def test_mlflow_storage_callback__model_selection__skips_on_tag_change(
    storage: MLFlowStorage,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    """Test that model selection keeps the better performing model."""
    # Arrange - Create callback with R2 metric (capital letters)
    callback = MLFlowStorageCallback(
        storage=storage,
        model_selection_metric=(Q(0.5), "R2", "higher_is_better"),
    )

    # Store an initial model
    context = WorkflowContext(workflow=workflow)
    callback.on_fit_end(context=context, result=fit_result)

    # Create a new result by fitting with a model with a different tag
    new_model = ForecastingModel(
        forecaster=SimpleTestForecaster(horizons=[LeadTime(timedelta(hours=6))], quantiles=[Q(0.5)]),
        tags={"version": "2.0"},
        data_splitter=DataSplitter(test_fraction=0.0, val_fraction=0.0),
    )
    new_workflow = CustomForecastingWorkflow(model_id="test_model", model=new_model)
    new_result = new_model.fit(sample_dataset)

    # Act
    result = callback._run_model_selection(workflow=new_workflow, result=new_result)

    # Assert - Should not raise SkipFitting because model changed
    assert result is None
    assert new_workflow.model == new_model


def test_mlflow_storage_callback__model_selection__ignores_incompatible_openstef_version(
    storage: MLFlowStorage,
    workflow: CustomForecastingWorkflow,
    fit_result: ModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    # Arrange
    callback = MLFlowStorageCallback(storage=storage, model_selection_metric=(Q(0.5), "R2", "higher_is_better"))
    storage.enforce_version_compatibility = True
    callback.on_fit_end(context=WorkflowContext(workflow=workflow), result=fit_result)
    run = storage.search_latest_runs(model_id=workflow.model_id)[0]
    runtime_version = Version(get_runtime_openstef_version())
    incompatible_version = f"{runtime_version.major + 1}.{runtime_version.minor}.0"
    storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)

    worse_forecaster = SimpleTestForecaster(horizons=[LeadTime(timedelta(hours=1))], quantiles=[Q(0.5)])
    worse_forecaster._median_value = 50.0
    worse_forecaster._is_fitted = True
    worse_model = ForecastingModel(
        forecaster=worse_forecaster,
        data_splitter=DataSplitter(test_fraction=0.0, val_fraction=0.0),
    )
    worse_result = worse_model.fit(sample_dataset)
    worse_workflow = CustomForecastingWorkflow(model_id=workflow.model_id, model=worse_model)

    # Act
    callback._run_model_selection(workflow=worse_workflow, result=worse_result)

    # Assert
    assert worse_workflow.model is worse_model
