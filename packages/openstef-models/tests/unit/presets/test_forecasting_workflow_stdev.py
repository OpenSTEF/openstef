# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from typing import Literal

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from openstef_core.datasets import ForecastDataset
from openstef_core.types import Q
from openstef_models.presets.forecasting_workflow import (
    ForecastingWorkflowConfig,
    create_forecasting_workflow,
)
from openstef_models.transforms.postprocessing import (
    QuantileMomentsAdder,
    QuantileSorter,
    ResidualsStandardDeviationAdder,
)


def test_default_method_uses_quantile_moments() -> None:
    # Arrange
    config = ForecastingWorkflowConfig(model_id="test", model="constant_quantile", mlflow_storage=None)

    # Act
    model = create_forecasting_workflow(config).model
    sorter, moments = model.postprocessing.transforms

    # Assert
    assert config.stdev_method == "quantiles"
    assert isinstance(sorter, QuantileSorter)
    assert isinstance(moments, QuantileMomentsAdder)


def test_invalid_method_is_rejected() -> None:
    # Arrange
    config = ForecastingWorkflowConfig(model_id="test", model="constant_quantile", mlflow_storage=None)
    values = config.model_dump()
    values["stdev_method"] = "automatic"

    # Act / Assert
    with pytest.raises(ValidationError, match="stdev_method"):
        ForecastingWorkflowConfig.model_validate(values)


@pytest.mark.parametrize("method", ["quantiles", "residuals"])
def test_p50_only_postprocessing(method: Literal["quantiles", "residuals"]) -> None:
    # Arrange
    config = ForecastingWorkflowConfig(
        model_id="test",
        model="constant_quantile",
        mlflow_storage=None,
        stdev_method=method,
        quantiles=[Q(0.5)],
    )
    postprocessing = create_forecasting_workflow(config).model.postprocessing
    validation = ForecastDataset(
        pd.DataFrame(
            {"load": [2.0, 4.0, 6.0, 8.0], "quantile_P50": [0.0] * 4},
            index=pd.date_range("2026-01-01", periods=4, freq="h"),
        )
    )
    prediction = ForecastDataset(validation.data.drop(columns="load"))

    # Act / Assert
    if method == "quantiles":
        with pytest.raises(ValueError, match="at least two quantile columns"):
            postprocessing.fit_transform(validation)
        return

    postprocessing.fit(validation)
    result = postprocessing.transform(prediction)
    np.testing.assert_allclose(result.standard_deviation_series, np.std([2.0, 4.0, 6.0, 8.0], ddof=1))
    assert result.forecast_mean_column not in result.data.columns
    pd.testing.assert_frame_equal(result.quantiles_data, prediction.quantiles_data)


def test_quantile_method_sorts_before_computing_moments() -> None:
    # Arrange
    config = ForecastingWorkflowConfig(
        model_id="test",
        model="constant_quantile",
        mlflow_storage=None,
        stdev_method="quantiles",
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
    )
    postprocessing = create_forecasting_workflow(config).model.postprocessing
    forecasts = ForecastDataset(
        pd.DataFrame(
            {"quantile_P10": [6.0], "quantile_P50": [4.0], "quantile_P90": [2.0]},
            index=pd.date_range("2026-01-01", periods=1, freq="h"),
        )
    )

    # Act
    result = postprocessing.fit_transform(forecasts)

    # Assert
    np.testing.assert_allclose(result.quantiles_data, [[2.0, 4.0, 6.0]])
    np.testing.assert_allclose(result.forecast_mean_series, [4.0])
    np.testing.assert_allclose(result.standard_deviation_series, [np.sqrt(2.0)])


def test_residual_method_preserves_preset_quantile_generation_setting() -> None:
    # Arrange
    config = ForecastingWorkflowConfig(
        model_id="test",
        model="constant_quantile",
        mlflow_storage=None,
        stdev_method="residuals",
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
    )
    postprocessing = create_forecasting_workflow(config).model.postprocessing
    forecasts = ForecastDataset(
        pd.DataFrame(
            {
                "load": [1.0, 3.0, 2.0, 6.0],
                "quantile_P10": [-9.0] * 4,
                "quantile_P50": [0.0] * 4,
                "quantile_P90": [9.0] * 4,
            },
            index=pd.date_range("2026-01-01", periods=4, freq="h"),
        )
    )

    # Act
    result = postprocessing.fit_transform(forecasts)

    # Assert
    residuals = postprocessing.transforms[-1]
    assert isinstance(residuals, ResidualsStandardDeviationAdder)
    assert residuals.quantiles == config.quantiles
    assert residuals.add_quantiles_from_std is True
    assert result.standard_deviation_series.notna().all()
    assert result.forecast_mean_column not in result.data.columns
    assert not result.quantiles_data.equals(forecasts.quantiles_data)
    pd.testing.assert_series_equal(result.median_series, forecasts.median_series)
