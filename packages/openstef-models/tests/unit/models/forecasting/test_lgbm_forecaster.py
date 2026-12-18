# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <short.term.energy.forecasts@alliander.com>
#
# SPDX-License-Identifier: MPL-2.0
from datetime import timedelta

import pandas as pd
import pytest

from openstef_core.datasets import ForecastInputDataset
from openstef_core.exceptions import NotFittedError
from openstef_core.types import LeadTime, Q
from openstef_models.models.forecasting.lgbm_forecaster import (
    LGBMForecaster,
    LGBMHyperParams,
)


@pytest.fixture
def base_config() -> LGBMForecaster:
    """Base configuration for LightGBM forecaster tests."""

    return LGBMForecaster(
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
        horizons=[LeadTime(timedelta(days=1))],
        hyperparams=LGBMHyperParams(n_estimators=100, max_depth=3, min_data_in_leaf=1, min_data_in_bin=1),
        device="cpu",
        n_jobs=1,
        verbosity=0,
    )


def test_initialization(base_config: LGBMForecaster):
    # Act
    forecaster = base_config.model_copy(deep=True)

    # Assert
    assert isinstance(forecaster, LGBMForecaster)
    assert forecaster.hyperparams.n_estimators == 100


def test_quantile_lgbm_forecaster__fit_predict(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: LGBMForecaster,
):
    """Test basic fit and predict workflow with comprehensive output validation."""
    # Arrange
    expected_quantiles = base_config.quantiles
    forecaster = base_config.model_copy(deep=True)

    # Act
    forecaster.fit(sample_forecast_input_dataset)
    result = forecaster.predict(sample_forecast_input_dataset)

    # Assert
    # Basic functionality
    assert forecaster.is_fitted, "Model should be fitted after calling fit()"

    # Check that necessary quantiles are present
    expected_columns = [q.format() for q in expected_quantiles]
    assert list(result.feature_names) == expected_columns, (
        f"Expected columns {expected_columns}, got {list(result.feature_names)}"
    )

    # Forecast data quality
    native_result = result.to_pandas()
    assert not native_result.isna().any().any(), "Forecast should not contain NaN or None values"

    # Since forecast is deterministic with fixed random seed, check value spread (vectorized)
    # All quantiles should have some variation (not all identical values)
    stds = native_result.std()
    assert (stds > 0).all(), f"All columns should have variation, got stds: {dict(stds)}"


def test_lgbm_forecaster__not_fitted_error(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: LGBMForecaster,
):
    """Test that NotFittedError is raised when predicting before fitting."""
    # Arrange
    forecaster = base_config.model_copy(deep=True)

    # Act & Assert
    with pytest.raises(NotFittedError):
        forecaster.predict(sample_forecast_input_dataset)


def test_lgbm_forecaster__with_sample_weights(
    sample_dataset_with_weights: ForecastInputDataset,
    base_config: LGBMForecaster,
):
    """Test that forecaster works with sample weights and produces different results."""
    # Arrange
    forecaster_with_weights = base_config.model_copy(deep=True)

    # Create dataset without weights for comparison
    data_without_weights = ForecastInputDataset(
        data=sample_dataset_with_weights.to_native().drop(columns=["sample_weight"]),
        sample_interval=sample_dataset_with_weights.sample_interval,
        target_column=sample_dataset_with_weights.target_column,
        forecast_start=sample_dataset_with_weights.forecast_start,
    )
    forecaster_without_weights = base_config.model_copy(deep=True)

    # Act
    forecaster_with_weights.fit(sample_dataset_with_weights)
    forecaster_without_weights.fit(data_without_weights)

    # Predict using data without sample_weight column (since that's used for training, not prediction)
    result_with_weights = forecaster_with_weights.predict(data_without_weights)
    result_without_weights = forecaster_without_weights.predict(data_without_weights)

    # Assert
    # Both should produce valid forecasts
    native_with_weights = result_with_weights.to_pandas()
    native_without_weights = result_without_weights.to_pandas()
    assert not native_with_weights.isna().any().any(), "Weighted forecast should not contain NaN values"
    assert not native_without_weights.isna().any().any(), "Unweighted forecast should not contain NaN values"

    # Sample weights should affect the model, so results should be different
    # (This is a statistical test - with different weights, predictions should differ)
    differences = (native_with_weights - native_without_weights).abs()
    assert differences.sum().sum() > 0, "Sample weights should affect model predictions"


def test_lgbm_forecaster__feature_importances(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: LGBMForecaster,
):
    """Test that feature_importances returns correct normalized importance scores."""
    # Arrange
    forecaster = base_config.model_copy(deep=True)
    forecaster.fit(sample_forecast_input_dataset)

    # Act
    feature_importances = forecaster.feature_importances

    # Assert
    assert len(feature_importances.index) > 0

    # Columns should match expected quantile formats
    expected_columns = pd.Index([q.format() for q in base_config.quantiles], name="quantiles")
    pd.testing.assert_index_equal(feature_importances.columns, expected_columns)

    # Values should be normalized (sum to 1.0 per quantile column) and non-negative
    col_sums = feature_importances.sum(axis=0)
    pd.testing.assert_series_equal(col_sums, pd.Series(1.0, index=expected_columns), atol=1e-10)
    assert (feature_importances >= 0).all().all()


def test_lgbm_forecaster_predict_contributions(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: LGBMForecaster,
):
    """Test that predict_contributions returns per-feature SHAP values for the median quantile."""
    # Arrange
    forecaster = base_config.model_copy(deep=True)

    # Act
    forecaster.fit(sample_forecast_input_dataset)
    result = forecaster.predict_contributions(sample_forecast_input_dataset)

    # Assert
    assert forecaster.is_fitted, "Model should be fitted after calling fit()"

    # Columns should be [*input_features, "bias"]
    input_features = [
        column
        for column in sample_forecast_input_dataset.input_data().columns
        if column != sample_forecast_input_dataset.index_name
    ]
    expected_columns = [*input_features, "bias"]
    assert list(result.feature_names) == expected_columns, (
        f"Expected columns {expected_columns}, got {list(result.feature_names)}"
    )

    # Contributions (features + bias) should sum to approximately the prediction value
    assert not result.to_native().isna().any().any(), "Contributions should not contain NaN values"


# TODO(@MvLieshout): Add tests on different loss functions  # noqa: TD003
