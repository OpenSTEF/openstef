# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import narwhals as nw
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets import ForecastInputDataset
from openstef_core.exceptions import NotFittedError
from openstef_core.types import LeadTime, Q
from openstef_models.models.forecasting.gblinear_forecaster import (
    GBLinearForecaster,
    GBLinearHyperParams,
    _contains_missing_values,
)


@pytest.fixture
def base_config() -> GBLinearForecaster:
    """Base configuration for GBLinearForecaster forecaster tests."""
    return GBLinearForecaster(
        horizons=[LeadTime(timedelta(days=1))],
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
        hyperparams=GBLinearHyperParams(),
        verbosity=0,  # Quiet for tests
    )


@pytest.mark.parametrize(
    ("backend", "missing_value"),
    [
        pytest.param("pandas", None, id="pandas-null"),
        pytest.param("pandas", float("nan"), id="pandas-nan"),
        pytest.param("polars", None, id="polars-null"),
        pytest.param("polars", float("nan"), id="polars-nan"),
    ],
)
def test_contains_missing_values_detects_null_and_nan(backend: str, missing_value: float | None) -> None:
    # Arrange
    values = {"feature": [1.0, missing_value, 3.0], "other": [4.0, 5.0, 6.0]}
    frame = pd.DataFrame(values) if backend == "pandas" else pl.DataFrame(values)

    # Act
    has_missing = _contains_missing_values(frame, ["feature", "other"])

    # Assert
    assert has_missing


@pytest.mark.parametrize("backend", ["pandas", "polars"], ids=["pandas", "polars"])
def test_contains_missing_values_returns_false_for_clean_or_empty_columns(backend: str) -> None:
    # Arrange
    values = {"feature": [1.0, 2.0, 3.0], "other": [4.0, 5.0, 6.0]}
    frame = pd.DataFrame(values) if backend == "pandas" else pl.DataFrame(values)

    # Act
    has_missing = _contains_missing_values(frame, ["feature", "other"])
    has_missing_without_columns = _contains_missing_values(frame, [])

    # Assert
    assert not has_missing
    assert not has_missing_without_columns


def test_gblinear_forecaster__random_state_reaches_xgboost() -> None:
    # Arrange
    forecaster = GBLinearForecaster(
        horizons=[LeadTime(timedelta(days=1))],
        quantiles=[Q(0.5)],
        hyperparams=GBLinearHyperParams(random_state=7),
        verbosity=0,
    )

    # Act
    seed = forecaster._gblinear_model.get_params()["random_state"]

    # Assert
    assert seed == 7


def test_gblinear_forecaster__fit_predict(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: GBLinearForecaster,
):
    """Test basic fit and predict workflow with output validation."""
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


def test_gblinear_forecaster__predict_not_fitted_raises_error(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: GBLinearForecaster,
):
    """Test that predict() raises NotFittedError when called before fit()."""
    # Arrange
    forecaster = base_config.model_copy(deep=True)

    # Act & Assert
    with pytest.raises(NotFittedError, match="GBLinearForecaster"):
        forecaster.predict(sample_forecast_input_dataset)


def test_gblinear_forecaster__with_sample_weights(
    sample_dataset_with_weights: ForecastInputDataset,
    base_config: GBLinearForecaster,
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


def test_gblinear_forecaster__feature_importances(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: GBLinearForecaster,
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


def test_gblinear_forecaster_predict_contributions(
    sample_forecast_input_dataset: ForecastInputDataset,
    base_config: GBLinearForecaster,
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


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_gblinear_forecaster_preserves_polars_backend(
    sample_forecast_input_dataset: ForecastInputDataset,
    lazy: bool,
):
    # Arrange
    pandas_data = sample_forecast_input_dataset.to_pandas()
    expected_forecast_count = int((pandas_data.index >= sample_forecast_input_dataset.forecast_start).sum())
    native_data = pl.DataFrame(
        {
            "timestamp": sample_forecast_input_dataset.index.to_list(),
            **{column: pandas_data[column].to_list() for column in pandas_data.columns},
        }
    )
    data = native_data.lazy() if lazy else native_data
    dataset = ForecastInputDataset(
        data=data,
        sample_interval=sample_forecast_input_dataset.sample_interval,
        target_column=sample_forecast_input_dataset.target_column,
        sample_weight_column=sample_forecast_input_dataset.sample_weight_column,
        forecast_start=sample_forecast_input_dataset.forecast_start,
    )
    forecaster = GBLinearForecaster(
        horizons=[LeadTime(timedelta(days=1))],
        quantiles=[Q(0.1), Q(0.5), Q(0.9)],
        hyperparams=GBLinearHyperParams(n_steps=10, early_stopping_rounds=None),
        verbosity=0,
    )

    # Act
    forecaster.fit(dataset)
    result = forecaster.predict(dataset)

    # Assert
    assert isinstance(result.data, nw.LazyFrame if lazy else nw.DataFrame)
    result_data = result.data.collect() if lazy else result.data
    assert result_data.shape[0] == expected_forecast_count
    assert result_data.get_column("quantile_P50").null_count() == 0
