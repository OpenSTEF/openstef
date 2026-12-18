# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the Scaler transform."""

from datetime import timedelta

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from pydantic import ValidationError

from openstef_core.datasets import TimeSeriesDataset
from openstef_core.exceptions import NotFittedError
from openstef_models.transforms.general import Scaler


@pytest.fixture
def sample_dataset() -> TimeSeriesDataset:
    """Sample dataset for scaler tests."""
    data = pd.DataFrame(
        {"load": [0.0, 50.0, 100.0], "temperature": [10.0, 20.0, 30.0]},
        index=pd.date_range("2023-01-01", periods=3, freq="1h"),
    )
    return TimeSeriesDataset(data, sample_interval=timedelta(hours=1))


def test_scaler_invalid_method():
    """Test Scaler raises ValidationError for invalid scaling method."""
    with pytest.raises(ValidationError, match="Input should be"):
        Scaler(method="invalid_method")  # ty: ignore[invalid-argument-type]


def test_scaler_not_fitted_error(sample_dataset: TimeSeriesDataset):
    """Test that transform raises error when not fitted first."""
    # Arrange
    scaler = Scaler(method="standard")

    # Act & Assert
    with pytest.raises(NotFittedError, match="Scaler"):
        scaler.transform(sample_dataset)


def test_standard_scaler_basic():
    """Test StandardScaler with simple data."""
    # Arrange
    data = pd.DataFrame(
        {"load": [0.0, 10.0, 20.0]},  # mean=10, std=10
        index=pd.date_range("2023-01-01", periods=3, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))
    scaler = Scaler(method="standard")

    # Act
    scaler.fit(dataset)
    result = scaler.transform(dataset)

    # Assert
    assert result.sample_interval == dataset.sample_interval
    assert result.feature_names == ["load"]
    # StandardScaler: (x - mean) / std where std uses ddof=1 (sample std)
    # mean=10, std=10, so: 0->-1.0, 10->0.0, 20->1.0 scaled by sqrt(3/2)
    expected = [-1.224744871391589, 0.0, 1.224744871391589]
    assert np.allclose(result.to_native()["load"].to_numpy(), expected)


def test_minmax_scaler_basic():
    """Test MinMaxScaler with simple data."""
    # Arrange
    data = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},  # min=10, max=30, range=20
        index=pd.date_range("2023-01-01", periods=3, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))
    scaler = Scaler(method="min-max")

    # Act
    scaler.fit(dataset)
    result = scaler.transform(dataset)

    # Assert
    # MinMaxScaler: (x - min) / (max - min) = (x - 10) / 20  # noqa: ERA001
    expected = [0.0, 0.5, 1.0]
    assert np.allclose(result.to_native()["load"].to_numpy(), expected)


def test_fit_on_one_dataset_transform_another():
    """Test critical use case: fit on training data, transform test data."""
    # Arrange
    train_data = pd.DataFrame(
        {"load": [0.0, 100.0]},  # Range: 0-100
        index=pd.date_range("2023-01-01", periods=2, freq="1h"),
    )
    train_dataset = TimeSeriesDataset(train_data, timedelta(hours=1))

    test_data = pd.DataFrame(
        {"load": [50.0, 150.0]},  # Different values, 150 is outside training range
        index=pd.date_range("2023-01-02", periods=2, freq="1h"),
    )
    test_dataset = TimeSeriesDataset(test_data, timedelta(hours=1))

    scaler = Scaler(method="min-max")

    # Act
    scaler.fit(train_dataset)
    result = scaler.transform(test_dataset)

    # Assert
    # Scaling based on training data: (x - 0) / (100 - 0) = x / 100
    expected = [0.5, 1.5]  # 50->0.5, 150->1.5 (can exceed [0,1] for new data)
    assert np.allclose(result.to_native()["load"].to_numpy(), expected)


def test_multiple_columns(sample_dataset: TimeSeriesDataset):
    """Test scaler works with multiple columns."""
    # Arrange
    scaler = Scaler(method="min-max")

    # Act
    scaler.fit(sample_dataset)
    result = scaler.transform(sample_dataset)

    # Assert
    assert set(result.feature_names) == {"load", "temperature"}

    # Each column scaled independently: [0,50,100] -> [0,0.5,1], [10,20,30] -> [0,0.5,1]
    native_result = result.to_native()
    assert np.allclose(native_result["load"].to_numpy(), [0.0, 0.5, 1.0])
    assert np.allclose(native_result["temperature"].to_numpy(), [0.0, 0.5, 1.0])


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_standard_scaler_does_not_amplify_near_constant_features(backend: str):
    # Arrange
    timestamps = pd.date_range("2024-02-01", periods=3, freq="h")
    training_values = [0.8660254037844387, 0.8660254037844386, 0.8660254037844387]
    future_values = [0.5]
    if backend == "pandas":
        training_data = pd.DataFrame({"month_sine": training_values}, index=timestamps)
        future_data = pd.DataFrame({"month_sine": future_values}, index=timestamps[-1:] + pd.Timedelta(hours=1))
    else:
        training_data = pl.DataFrame({"timestamp": timestamps.to_list(), "month_sine": training_values})
        future_data = pl.DataFrame(
            {"timestamp": (timestamps[-1:] + pd.Timedelta(hours=1)).to_list(), "month_sine": future_values}
        )
    training_dataset = TimeSeriesDataset(training_data, sample_interval=timedelta(hours=1))
    future_dataset = TimeSeriesDataset(future_data, sample_interval=timedelta(hours=1))
    scaler = Scaler(method="standard")

    # Act
    scaler.fit(training_dataset)
    result = scaler.transform(future_dataset).to_native()

    # Assert
    expected = future_values[0] - np.mean(training_values)
    assert np.allclose(result["month_sine"].to_numpy(), [expected], rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["min-max", "max-abs", "standard", "robust"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_scaler_preserves_polars_backend_and_matches_pandas(method: str, lazy: bool):
    # Arrange
    timestamps = pd.date_range("2025-01-01", periods=5, freq="h")
    values = {"load": [0.0, 1.0, 2.0, 3.0, 100.0], "temperature": [3.0, 2.0, 2.0, 8.0, 10.0]}
    pandas_dataset = TimeSeriesDataset(pd.DataFrame(values, index=timestamps), timedelta(hours=1))
    pandas_scaler = Scaler(method=method)
    pandas_scaler.fit(pandas_dataset)
    expected = pandas_scaler.transform(pandas_dataset).to_native()
    native_data = pl.DataFrame({"timestamp": timestamps.to_list(), **values})
    data = native_data.lazy() if lazy else native_data
    scaler = Scaler(method=method)
    scaler.fit(TimeSeriesDataset(data, timedelta(hours=1)))

    # Act
    result = scaler.transform(TimeSeriesDataset(data, timedelta(hours=1)))

    # Assert
    assert isinstance(result.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_result = result.to_native()
    assert isinstance(native_result, pl.LazyFrame if lazy else pl.DataFrame)
    result_data = native_result.collect() if lazy else native_result
    for column in pandas_dataset.feature_names:
        np.testing.assert_allclose(result_data.get_column(column).to_numpy(), expected[column].to_numpy())
