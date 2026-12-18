# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the DatetimeFeaturesAdder."""

from datetime import timedelta

import narwhals as nw
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets import TimeSeriesDataset
from openstef_models.transforms.time_domain import DatetimeFeaturesAdder


def test_datetime_features_basic():
    """Test basic datetime features generation and data preservation."""
    # Create test data with multiple columns and known dates
    data = pd.DataFrame(
        {"load": [100.0, 200.0], "temperature": [15.5, 16.2]},
        index=pd.DatetimeIndex(["2025-01-06", "2025-01-07"]),  # Mon, Tue
    )
    input_data = TimeSeriesDataset(data, timedelta(days=1))

    transform = DatetimeFeaturesAdder()
    result = transform.transform(input_data)

    # Check that all expected columns are added
    expected_cols = {
        "load",
        "temperature",
        "timestamp",
        "is_week_day",
        "is_weekend_day",
        "is_sunday",
        "month_of_year",
        "quarter_of_year",
    }
    assert set(result.data.columns) == expected_cols

    # Original columns should be preserved with exact values
    assert result.data["load"].to_list()[0] == 100.0
    assert result.data["temperature"].to_list()[1] == 16.2


def test_datetime_features_weekday_weekend():
    """Test weekday/weekend classification with known dates."""
    # Monday and Saturday to test weekday vs weekend
    data = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2025-01-06", "2025-01-11"]),  # Monday, Saturday
    )
    input_data = TimeSeriesDataset(data, timedelta(days=1))

    transform = DatetimeFeaturesAdder()
    result = transform.transform(input_data)

    # Monday should be weekday, Saturday should be weekend
    assert result.data["is_week_day"].to_list() == [1, 0]
    assert result.data["is_weekend_day"].to_list() == [0, 1]


def test_datetime_features_sunday_detection():
    """Test Sunday detection with known date."""
    data = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2025-01-11", "2025-01-12"]),  # Saturday, Sunday
    )
    input_data = TimeSeriesDataset(data, timedelta(days=1))

    transform = DatetimeFeaturesAdder()
    result = transform.transform(input_data)

    # Only Sunday should be marked as Sunday
    assert result.data["is_sunday"].to_list() == [0, 1]  # Saturday, Sunday


def test_datetime_features_month_quarter():
    """Test month and quarter features with known dates."""
    data = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]},
        index=pd.DatetimeIndex(["2025-01-15", "2025-04-15", "2025-10-15"]),  # Jan Q1, Apr Q2, Oct Q4
    )
    input_data = TimeSeriesDataset(data, timedelta(days=1))

    transform = DatetimeFeaturesAdder()
    result = transform.transform(input_data)

    # Check specific month and quarter values
    assert result.data["month_of_year"].to_list() == [1, 4, 10]
    assert result.data["quarter_of_year"].to_list() == [1, 2, 4]


def test_datetime_features_onehot_encoding():
    """Test one-hot encoding functionality."""
    data = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2025-01-15", "2025-04-15"]),  # Jan, Apr
    )
    input_data = TimeSeriesDataset(data, timedelta(days=1))

    transform = DatetimeFeaturesAdder(onehot_encode=True)
    result = transform.transform(input_data)

    # Should have one-hot encoded month and quarter columns
    assert "month_1" in result.data.columns
    assert "month_4" in result.data.columns
    assert "quarter_1" in result.data.columns
    assert "quarter_2" in result.data.columns

    # Should NOT have regular month/quarter columns
    assert "month_of_year" not in result.data.columns
    assert "quarter_of_year" not in result.data.columns


def test_features_added_matches_columns_without_onehot():
    """features_added() reports exactly the columns transform() adds (non-one-hot)."""
    data = pd.DataFrame({"load": [1.0, 2.0, 3.0]}, index=pd.date_range("2025-01-01", periods=3, freq="D"))
    dataset = TimeSeriesDataset(data, timedelta(days=1))
    transform = DatetimeFeaturesAdder(onehot_encode=False)

    result = transform.transform(dataset)
    added = [col for col in result.feature_names if col != "load"]

    assert set(transform.features_added()) == set(added)


def test_features_added_matches_columns_with_onehot():
    """features_added() matches the one-hot columns, which span all months and quarters."""
    data = pd.DataFrame(
        {"load": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2025-01-15", "2025-04-15"]),
    )
    dataset = TimeSeriesDataset(data, timedelta(days=1))
    transform = DatetimeFeaturesAdder(onehot_encode=True)

    result = transform.transform(dataset)
    added = [col for col in result.feature_names if col != "load"]

    assert set(transform.features_added()) == set(added)
    assert all(f"month_{month}" in added for month in range(1, 13))
    assert all(f"quarter_{quarter}" in added for quarter in range(1, 5))


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("onehot_encode", [False, True], ids=["numeric", "onehot"])
def test_datetime_features_preserve_polars_and_match_pandas(lazy: bool, onehot_encode: bool):
    # Arrange
    timestamps = pd.date_range("2025-01-04", periods=4, freq="1D", tz="UTC")
    pandas_dataset = TimeSeriesDataset(
        pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]}, index=timestamps),
        timedelta(days=1),
    )
    expected = DatetimeFeaturesAdder(onehot_encode=onehot_encode).transform(pandas_dataset).data
    polars_data = pl.DataFrame(
        {"timestamp": timestamps.to_pydatetime().tolist(), "value": [1.0, 2.0, 3.0, 4.0]}
    )
    data = polars_data.lazy() if lazy else polars_data

    # Act
    result = DatetimeFeaturesAdder(onehot_encode=onehot_encode).transform(TimeSeriesDataset(data, timedelta(days=1)))

    # Assert
    assert isinstance(result.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_result = result.to_native()
    assert isinstance(native_result, pl.LazyFrame if lazy else pl.DataFrame)
    result_data = native_result.collect() if lazy else native_result
    feature_columns = [column for column in expected.columns if column != "timestamp"]
    assert set(result_data.columns) - {"timestamp"} == set(feature_columns)
    assert result_data.get_column("timestamp").to_list() == expected["timestamp"].to_list()
    for column in feature_columns:
        assert result_data.get_column(column).to_list() == expected[column].to_list()
