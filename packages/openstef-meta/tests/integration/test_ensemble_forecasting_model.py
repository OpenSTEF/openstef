# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <short.term.energy.forecasts@alliander.com>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta
from typing import cast

import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets.validated_datasets import TimeSeriesDataset
from openstef_core.types import LeadTime, Q
from openstef_meta.models.ensemble_forecasting_model import EnsembleForecastingModel
from openstef_meta.presets import EnsembleForecastingWorkflowConfig, create_ensemble_forecasting_workflow
from openstef_models.models.forecasting_model import BaseForecastingModel
from openstef_models.presets import ForecastingWorkflowConfig, create_forecasting_workflow
from openstef_models.transforms.general import SampleWeightConfig


@pytest.fixture
def sample_timeseries_dataset() -> TimeSeriesDataset:
    """Create sample time series data with typical energy forecasting features."""
    n_samples = 400
    rng = np.random.default_rng(seed=42)

    data = pd.DataFrame(
        {
            "load": 100.0 + rng.normal(10.0, 5.0, n_samples),
            "temperature": 20.0 + rng.normal(1.0, 0.5, n_samples),
            "radiation": rng.uniform(0.0, 500.0, n_samples),
        },
        index=pd.date_range("2025-01-01 10:00", periods=n_samples, freq="h", tz="UTC"),
    )

    return TimeSeriesDataset(data, timedelta(hours=1))


@pytest.fixture
def config() -> EnsembleForecastingWorkflowConfig:
    return EnsembleForecastingWorkflowConfig(
        model_id="ensemble_model_",
        ensemble_type="learned_weights",
        base_models=["gblinear", "lgbm"],
        combiner_model="lgbm",
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
        horizons=[LeadTime.from_string("PT36H")],
        forecaster_sample_weights={
            "gblinear": SampleWeightConfig(method="exponential", weight_exponent=1.0),
            "lgbm": SampleWeightConfig(method="exponential", weight_exponent=0.0),
        },
        mlflow_storage=None,
    )


@pytest.fixture
def create_models(
    config: EnsembleForecastingWorkflowConfig,
) -> tuple[EnsembleForecastingModel, dict[str, BaseForecastingModel]]:

    ensemble_model = cast(EnsembleForecastingModel, create_ensemble_forecasting_workflow(config=config).model)

    base_models: dict[str, BaseForecastingModel] = {}
    for forecaster_name in config.base_models:
        sample_weight_config = config.forecaster_sample_weights.get(forecaster_name, SampleWeightConfig())
        model_config = ForecastingWorkflowConfig(
            model_id=f"{forecaster_name}_model_",
            model=forecaster_name,  # type: ignore
            quantiles=config.quantiles,
            horizons=config.horizons,
            sample_weight_config=sample_weight_config,
            mlflow_storage=None,
        )
        base_model = create_forecasting_workflow(config=model_config).model
        base_models[forecaster_name] = base_model

    return ensemble_model, base_models


def test_preprocessing(
    sample_timeseries_dataset: TimeSeriesDataset,
    create_models: tuple[EnsembleForecastingModel, dict[str, BaseForecastingModel]],
) -> None:
    # Arrange
    ensemble_model, base_models = create_models
    ensemble_model.preprocessing.fit(data=sample_timeseries_dataset)

    for name, model in base_models.items():
        # Act - Transform through ensemble pipeline
        common_ensemble = ensemble_model.preprocessing.transform(
            data=sample_timeseries_dataset.copy_with(sample_timeseries_dataset.data)
        )
        ensemble_model.model_specific_preprocessing[name].fit(data=common_ensemble)
        transformed_ensemble = ensemble_model.model_specific_preprocessing[name].transform(data=common_ensemble)

        # Act - Transform through base model pipeline
        model.preprocessing.fit(data=sample_timeseries_dataset)
        transformed_base = model.preprocessing.transform(data=sample_timeseries_dataset)

        # Assert
        pd.testing.assert_frame_equal(
            transformed_ensemble.data,
            transformed_base.data,
            check_dtype=False,
            check_index_type=False,
            check_column_type=False,
        )


def test_prepare_forecaster_input__shared_preprocessing_gives_same_input(
    sample_timeseries_dataset: TimeSeriesDataset, config: EnsembleForecastingWorkflowConfig
) -> None:
    """Test that forecasters can share preprocessed data: same input as on their own, and no changes to the data."""
    # Arrange
    config = config.model_copy(update={"base_models": ["lgbm", "gblinear", "xgboost", "lgbm_linear"]})
    model = cast(EnsembleForecastingModel, create_ensemble_forecasting_workflow(config=config).model)
    model.fit(data=sample_timeseries_dataset)
    expected = {
        name: model.prepare_forecaster_input(sample_timeseries_dataset, forecaster_name=name)
        for name in model.forecasters
    }
    shared = model.preprocessing.transform(sample_timeseries_dataset)
    shared_before = shared.data.copy(deep=True)

    # Act
    actual = {
        name: model.prepare_forecaster_input(sample_timeseries_dataset, forecaster_name=name, preprocessed=shared)
        for name in model.forecasters
    }

    # Assert
    for name in model.forecasters:
        pd.testing.assert_frame_equal(actual[name].data, expected[name].data)
    pd.testing.assert_frame_equal(shared.data, shared_before)
