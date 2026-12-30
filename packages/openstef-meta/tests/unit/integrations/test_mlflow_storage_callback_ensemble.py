# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for MLFlowStorageCallback with ensemble models."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, cast, override

import pandas as pd
import pytest
from pydantic import Field, PrivateAttr

from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.validated_datasets import EnsembleForecastDataset, ForecastDataset, ForecastInputDataset
from openstef_core.exceptions import MissingColumnsError, SkipFitting
from openstef_core.mixins.predictor import HyperParams
from openstef_core.types import LeadTime, Q
from openstef_meta.models.ensemble_forecasting_model import EnsembleForecastingModel, EnsembleModelFitResult
from openstef_meta.models.forecast_combiners.forecast_combiner import ForecastCombiner
from openstef_models.integrations.mlflow import MLFlowStorage, MLFlowStorageCallback
from openstef_models.mixins.callbacks import WorkflowContext
from openstef_models.models.forecasting.forecaster import Forecaster
from openstef_models.workflows.custom_forecasting_workflow import CustomForecastingWorkflow

if TYPE_CHECKING:
    from pathlib import Path


class SimpleForecasterHyperParams(HyperParams):
    """Test hyperparameters for the simple forecaster."""

    alpha: float = 0.5
    n_rounds: int = 100


class SimpleTestForecaster(Forecaster):
    """Simple forecaster for testing that stores and restores median value."""

    hyperparams: SimpleForecasterHyperParams = Field(default_factory=SimpleForecasterHyperParams)

    _median_value: float = PrivateAttr(default=0.0)
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def hparams(self) -> SimpleForecasterHyperParams:
        return self.hyperparams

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


class FeatureTestForecaster(SimpleTestForecaster):
    """Forecaster for testing that needs the ``value`` feature, like a real model needs its weather features."""

    bias: float = 0.0

    @override
    def predict(self, data: ForecastInputDataset) -> ForecastDataset:
        if "value" not in data.feature_names:
            raise MissingColumnsError(["value"])
        forecast_data = pd.DataFrame(
            {quantile.format(): data.data["value"] + self.bias for quantile in self.quantiles},
            index=data.index,
        )
        return ForecastDataset(forecast_data, data.sample_interval, data.forecast_start)


class SimpleCombinerHyperParams(HyperParams):
    """Test hyperparameters for the simple combiner."""

    learning_rate: float = 0.01


class SimpleTestCombiner(ForecastCombiner):
    """Simple combiner for testing that averages base forecaster predictions."""

    hyperparams: SimpleCombinerHyperParams = Field(default_factory=SimpleCombinerHyperParams)

    @property
    @override
    def hparams(self) -> SimpleCombinerHyperParams:
        return self.hyperparams

    _is_fitted: bool = False

    @override
    def fit(
        self,
        data: EnsembleForecastDataset,
        data_val: EnsembleForecastDataset | None = None,
        additional_features: ForecastInputDataset | None = None,
    ) -> None:
        self._is_fitted = True

    @override
    def predict(
        self,
        data: EnsembleForecastDataset,
        additional_features: ForecastInputDataset | None = None,
    ) -> ForecastDataset:
        combined_data = pd.DataFrame(index=data.data.index)
        for quantile in self.quantiles:
            quantile_cols = [col for col in data.data.columns if col.endswith(quantile.format())]
            combined_data[quantile.format()] = data.data[quantile_cols].mean(axis=1)
        return ForecastDataset(
            data=combined_data, sample_interval=data.sample_interval, forecast_start=data.forecast_start
        )

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    @override
    def feature_importances(self) -> pd.DataFrame:
        return pd.DataFrame()

    @override
    def predict_contributions(
        self,
        data: EnsembleForecastDataset,
        additional_features: ForecastInputDataset | None = None,
    ) -> TimeSeriesDataset:
        return TimeSeriesDataset(pd.DataFrame(index=data.data.index), data.sample_interval)


# --- Fixtures ---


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
    """Create ensemble callback with test storage."""
    return MLFlowStorageCallback(storage=storage)


@pytest.fixture
def sample_dataset() -> TimeSeriesDataset:
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {"load": [100.0, 110.0, 120.0, 105.0, 95.0, 115.0, 125.0, 130.0] * 6, "value": 100.0},
            index=pd.date_range("2025-01-01", periods=48, freq="h"),
        ),
        sample_interval=timedelta(hours=1),
    )


def _create_ensemble_workflow() -> CustomForecastingWorkflow:
    """Create an ensemble forecasting workflow for testing."""
    horizons = [LeadTime(timedelta(hours=1))]
    quantiles = [Q(0.5)]
    forecasters: dict[str, Forecaster] = {
        "model_a": SimpleTestForecaster(horizons=horizons, quantiles=quantiles),
        "model_b": SimpleTestForecaster(horizons=horizons, quantiles=quantiles),
    }
    combiner = SimpleTestCombiner(
        quantiles=quantiles,
        horizons=horizons,
    )

    ensemble_model = EnsembleForecastingModel(
        forecasters=forecasters,
        combiner=combiner,
    )

    return CustomForecastingWorkflow(model_id="test_ensemble", model=ensemble_model)


@pytest.fixture
def ensemble_workflow() -> CustomForecastingWorkflow:
    return _create_ensemble_workflow()


@pytest.fixture
def ensemble_fit_result(
    sample_dataset: TimeSeriesDataset, ensemble_workflow: CustomForecastingWorkflow
) -> EnsembleModelFitResult:
    """Create a fit result from the ensemble model."""
    return cast(EnsembleModelFitResult, ensemble_workflow.model.fit(sample_dataset))


# --- Tests ---


def test_on_fit_end__stores_ensemble_model(
    callback: MLFlowStorageCallback,
    ensemble_workflow: CustomForecastingWorkflow,
    ensemble_fit_result: EnsembleModelFitResult,
):
    """Test that on_fit_end stores an EnsembleForecastingModel to MLflow."""
    context = WorkflowContext(workflow=ensemble_workflow)

    callback.on_fit_end(context=context, result=ensemble_fit_result)

    runs = callback.storage.search_latest_runs(model_id=ensemble_workflow.model_id, limit=1)
    assert len(runs) == 1

    run_id = runs[0].info.run_id
    loaded_model = callback.storage.load_run_model(model_id=ensemble_workflow.model_id, run_id=run_id)
    assert isinstance(loaded_model, EnsembleForecastingModel)
    assert loaded_model.is_fitted
    assert set(loaded_model.forecasters.keys()) == {"model_a", "model_b"}


def test_on_fit_end__logs_combiner_hyperparams_as_primary(
    callback: MLFlowStorageCallback,
    ensemble_workflow: CustomForecastingWorkflow,
    ensemble_fit_result: EnsembleModelFitResult,
):
    """Test that combiner hyperparams are logged as the run's primary params."""
    context = WorkflowContext(workflow=ensemble_workflow)

    callback.on_fit_end(context=context, result=ensemble_fit_result)

    runs = callback.storage.search_latest_runs(model_id=ensemble_workflow.model_id, limit=1)
    run = runs[0]
    params = run.data.params

    # Combiner hyperparams should be logged as primary params
    assert "learning_rate" in params
    assert params["learning_rate"] == "0.01"


def test_on_fit_end__logs_per_forecaster_hyperparams(
    callback: MLFlowStorageCallback,
    ensemble_workflow: CustomForecastingWorkflow,
    ensemble_fit_result: EnsembleModelFitResult,
):
    """Test that per-forecaster hyperparams are logged with name prefixes."""
    context = WorkflowContext(workflow=ensemble_workflow)

    callback.on_fit_end(context=context, result=ensemble_fit_result)

    runs = callback.storage.search_latest_runs(model_id=ensemble_workflow.model_id, limit=1)
    run = runs[0]
    params = run.data.params

    # Per-forecaster hyperparams should be prefixed
    assert "model_a.alpha" in params
    assert params["model_a.alpha"] == "0.5"
    assert "model_a.n_rounds" in params
    assert params["model_a.n_rounds"] == "100"
    assert "model_b.alpha" in params
    assert "model_b.n_rounds" in params


def test_on_predict_start__loads_ensemble_model(
    callback: MLFlowStorageCallback,
    ensemble_workflow: CustomForecastingWorkflow,
    ensemble_fit_result: EnsembleModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    """Test that on_predict_start loads an ensemble model from MLflow."""
    # Store a fitted model first
    context = WorkflowContext(workflow=ensemble_workflow)
    callback.on_fit_end(context=context, result=ensemble_fit_result)

    # Create a new unfitted ensemble workflow
    unfitted_workflow = _create_ensemble_workflow()
    unfitted_context = WorkflowContext(workflow=unfitted_workflow)

    callback.on_predict_start(context=unfitted_context, data=sample_dataset)

    assert unfitted_context.workflow.model.is_fitted


def test_model_selection__keeps_better_ensemble_model(
    storage: MLFlowStorage,
    ensemble_workflow: CustomForecastingWorkflow,
    ensemble_fit_result: EnsembleModelFitResult,
    sample_dataset: TimeSeriesDataset,
):
    """Test that model selection keeps the better performing ensemble model."""
    callback = MLFlowStorageCallback(
        storage=storage,
        model_selection_metric=(Q(0.5), "R2", "higher_is_better"),
    )

    # Store an initial ensemble model
    context = WorkflowContext(workflow=ensemble_workflow)
    callback.on_fit_end(context=context, result=ensemble_fit_result)

    # Create a worse ensemble
    horizons = [LeadTime(timedelta(hours=1))]
    quantiles = [Q(0.5)]
    worse_a = SimpleTestForecaster(horizons=horizons, quantiles=quantiles)
    worse_a._median_value = 50.0
    worse_a._is_fitted = True
    worse_b = SimpleTestForecaster(horizons=horizons, quantiles=quantiles)
    worse_b._median_value = 50.0
    worse_b._is_fitted = True

    worse_ensemble = EnsembleForecastingModel(
        forecasters={"model_a": worse_a, "model_b": worse_b},
        combiner=SimpleTestCombiner(
            quantiles=quantiles,
            horizons=horizons,
        ),
    )
    worse_result = worse_ensemble.fit(sample_dataset)
    worse_workflow = CustomForecastingWorkflow(model_id="test_ensemble", model=worse_ensemble)
    worse_context = WorkflowContext(workflow=worse_workflow)

    with pytest.raises(SkipFitting, match="New model did not improve"):
        callback.on_fit_end(context=worse_context, result=worse_result)


@pytest.mark.parametrize(
    ("old_bias", "new_bias", "keeps_old_model"),
    [
        pytest.param(0.0, 20.0, True, id="new_model_is_worse"),
        pytest.param(20.0, 0.0, False, id="new_model_is_better"),
    ],
)
def test_model_selection__compares_ensembles_that_need_input_features(
    storage: MLFlowStorage, old_bias: float, new_bias: float, keeps_old_model: bool
):
    """Test that the old ensemble is scored on the original input data, including its features."""

    # Arrange
    def create_workflow(bias: float) -> CustomForecastingWorkflow:
        horizons = [LeadTime(timedelta(hours=1))]
        quantiles = [Q(0.5)]
        model = EnsembleForecastingModel(
            forecasters={
                name: FeatureTestForecaster(horizons=horizons, quantiles=quantiles, bias=bias)
                for name in ("model_a", "model_b")
            },
            combiner=SimpleTestCombiner(horizons=horizons, quantiles=quantiles),
        )
        callback = MLFlowStorageCallback(storage=storage, model_reuse_enable=False)
        return CustomForecastingWorkflow(model_id="test_ensemble", model=model, callbacks=[callback])

    load = [100.0, 110.0, 120.0, 105.0, 95.0, 115.0, 125.0, 130.0] * 6
    dataset = TimeSeriesDataset(
        data=pd.DataFrame({"load": load, "value": load}, index=pd.date_range("2025-01-01", periods=48, freq="h")),
        sample_interval=timedelta(hours=1),
    )
    create_workflow(old_bias).fit(dataset)

    # Act
    result = create_workflow(new_bias).fit(dataset)

    # Assert - fit returns None when the old model is kept
    assert (result is None) == keeps_old_model
    expected_runs = 1 if keeps_old_model else 2
    assert len(storage.search_latest_runs(model_id="test_ensemble", limit=10)) == expected_runs
