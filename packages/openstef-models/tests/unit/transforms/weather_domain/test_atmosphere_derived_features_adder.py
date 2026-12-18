# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets import TimeSeriesDataset
from openstef_models.transforms.weather_domain.atmosphere_derived_features_adder import (
    AtmosphereDerivedFeaturesAdder,
)


@pytest.fixture
def sample_data() -> TimeSeriesDataset:
    data = pd.DataFrame(
        {
            "temperature": [10, 15, 20, 25, 30],  # Celsius
            "pressure": [1013, 1010, 1007, 1005, 1002],  # hPa
            "relative_humidity": [50, 60, 70, 80, 90],  # %
        },
        index=pd.date_range("2025-01-01", periods=5, freq="h"),
    )
    return TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))


def _evaluate_expression(expression: nw.Expr, values: dict[str, list[float]]) -> np.ndarray:
    """Evaluate a Narwhals expression against a small pandas-backed frame."""
    frame = nw.from_native(pd.DataFrame(values))
    return frame.select(expression.alias("result")).to_native()["result"].to_numpy(dtype=np.float64)


def test_transform_adds_all_features(sample_data: TimeSeriesDataset) -> None:
    transform = AtmosphereDerivedFeaturesAdder()
    result = transform.transform(sample_data)
    native_result = result.to_native()
    for feature in ["saturation_vapour_pressure", "vapour_pressure", "dewpoint", "air_density"]:
        assert feature in native_result.columns
        assert not native_result[feature].isna().any()
    pd.testing.assert_series_equal(native_result["relative_humidity"], sample_data.to_native()["relative_humidity"])
    pd.testing.assert_series_equal(native_result["pressure"], sample_data.to_native()["pressure"])


def test_transform_handles_object_dtype_inputs() -> None:
    # Arrange
    index = pd.date_range("2025-01-01", periods=2, freq="h")
    data = pd.DataFrame(
        {
            "temperature": pd.Series([10.0, pd.NA], index=index, dtype=object),
            "pressure": pd.Series([1013.0, pd.NA], index=index, dtype=object),
            "relative_humidity": pd.Series([50.0, pd.NA], index=index, dtype=object),
        },
        index=index,
    )
    dataset = TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))
    transform = AtmosphereDerivedFeaturesAdder()

    # Act
    result = transform.transform(dataset)
    native_result = result.to_native()

    # Assert
    derived_features = ["saturation_vapour_pressure", "vapour_pressure", "dewpoint", "air_density"]
    for feature in derived_features:
        assert native_result[feature].dtype == np.dtype("float64")
        assert native_result[feature].iloc[0] > 0
        assert pd.isna(native_result[feature].iloc[1])
    assert result.index.to_list() == index.to_list()
    assert dataset.to_native()["temperature"].dtype == object


def test_transform_included_features_subset(sample_data: TimeSeriesDataset) -> None:
    transform = AtmosphereDerivedFeaturesAdder(included_features=["dewpoint", "air_density"])
    result = transform.transform(sample_data)
    assert "dewpoint" in result.data.columns
    assert "air_density" in result.data.columns
    assert "saturation_vapour_pressure" not in result.data.columns
    assert "vapour_pressure" not in result.data.columns


def test_transform_missing_columns() -> None:
    data = pd.DataFrame(
        {
            "temperature": [10, 15, 20, 25, 30],  # Celsius
            "relative_humidity": [50, 60, 70, 80, 90],  # %
        },
        index=pd.date_range("2025-01-01", periods=5, freq="h"),
    )
    dataset = TimeSeriesDataset(data=data, sample_interval=timedelta(hours=1))
    transform = AtmosphereDerivedFeaturesAdder()

    # Act
    result = transform.transform(dataset)

    # Assert
    assert "saturation_vapour_pressure" in result.feature_names
    assert "vapour_pressure" in result.feature_names
    assert "dewpoint" in result.feature_names


def test_saturation_vapour_pressure_calculation() -> None:
    result = _evaluate_expression(
        AtmosphereDerivedFeaturesAdder._calculate_saturation_vapour_pressure(nw.col("temperature")),
        {"temperature": [-10.0, 20.0, 30.0]},
    )
    assert np.all(result > 0)
    # Saturation vapour pressure should increase with temperature
    assert np.all(np.diff(result) > 0)
    np.testing.assert_allclose(result, [286.56, 2338.34, 4245.126], atol=0.001)


def test_vapour_pressure_calculation() -> None:
    transform = AtmosphereDerivedFeaturesAdder()
    relative_humidity = pd.Series([50.0, 50.0, 80.0])
    original_relative_humidity = relative_humidity.copy()
    result = _evaluate_expression(
        transform._calculate_vapour_pressure(nw.col("temperature"), nw.col("relative_humidity")),
        {"temperature": [-10.0, 10.0, 20.0], "relative_humidity": relative_humidity.tolist()},
    )
    assert np.all(result > 0)
    # Vapour pressure should increase with temperature
    assert np.all(np.diff(result) > 0)
    pd.testing.assert_series_equal(relative_humidity, original_relative_humidity)
    np.testing.assert_allclose(result, [143.28017, 613.93008, 1870.67198], atol=0.001)


def test_dewpoint_calculation() -> None:
    relative_humidity = pd.Series([50.0, 50.0, 80.0])
    original_relative_humidity = relative_humidity.copy()
    result = _evaluate_expression(
        AtmosphereDerivedFeaturesAdder._calculate_dewpoint(nw.col("temperature"), nw.col("relative_humidity")),
        {"temperature": [-10.0, 10.0, 20.0], "relative_humidity": relative_humidity.tolist()},
    )
    # Dewpoint should not exceed temperature
    assert np.all(result < np.array([-10.0, 10.0, 20.0]) + 1)
    pd.testing.assert_series_equal(relative_humidity, original_relative_humidity)
    np.testing.assert_allclose(result, [-18.468, 0.047, 16.444], atol=0.001)


def test_air_density_calculation() -> None:
    transform = AtmosphereDerivedFeaturesAdder()
    relative_humidity = pd.Series([80.0, 50.0, 50.0])
    pressure = pd.Series([1000.0, 1000.0, 1020.0])
    original_relative_humidity = relative_humidity.copy()
    original_pressure = pressure.copy()
    result = _evaluate_expression(
        transform._calculate_air_density(
            nw.col("temperature"), nw.col("relative_humidity"), nw.col("pressure")
        ),
        {
            "temperature": [20.0, 10.0, -10.0],
            "relative_humidity": relative_humidity.tolist(),
            "pressure": pressure.tolist(),
        },
    )
    assert np.all(result > 0)
    # Air density increases as temperature decreases, relative humidity decreases and pressure increases
    assert np.all(np.diff(result) > 0)
    pd.testing.assert_series_equal(relative_humidity, original_relative_humidity)
    pd.testing.assert_series_equal(pressure, original_pressure)


def test_air_density_uses_percent_humidity_and_hectopascal_pressure() -> None:
    transform = AtmosphereDerivedFeaturesAdder()
    result = _evaluate_expression(
        transform._calculate_air_density(
            nw.col("temperature"), nw.col("relative_humidity"), nw.col("pressure")
        ),
        {"temperature": [20.0], "relative_humidity": [60.0], "pressure": [1013.25]},
    )
    np.testing.assert_allclose(result, [1.1978158468], atol=0.001)
