# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets import TimeSeriesDataset
from openstef_core.exceptions import MissingColumnsError
from openstef_core.types import LeadTime
from openstef_models.transforms.time_domain import RollingAggregatesAdder


def test_rolling_aggregate_features_preserve_lazy_execution_mode():
    # Arrange
    timestamps = pd.date_range("2023-01-01 00:00:00", periods=5, freq="1h")
    dataset = TimeSeriesDataset(
        pl.DataFrame({"timestamp": timestamps.to_list(), "load": [1.0, 2.0, 3.0, 4.0, 5.0]}).lazy(),
        sample_interval=timedelta(hours=1),
    )
    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert
    assert isinstance(result.data, nw.LazyFrame)
    assert result.data.collect().get_column("rolling_mean_load_PT2H").to_list() == [1.0, 1.5, 2.5, 3.5, 4.5]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_rolling_aggregate_features_use_timestamp_duration_for_irregular_intervals(lazy: bool):
    # Arrange
    timestamps = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 00:45", "2023-01-01 01:45"])
    native_data = pl.DataFrame({"timestamp": timestamps.to_list(), "load": [1.0, 2.0, 3.0]})
    dataset = TimeSeriesDataset(native_data.lazy() if lazy else native_data, sample_interval=timedelta(minutes=45))
    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=1),
        aggregation_functions=["mean"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert
    result_frame = result.data.collect() if lazy else result.data
    assert result_frame.get_column("rolling_mean_load_PT1H").to_list() == [1.0, 1.5, 3.0]


def test_rolling_aggregate_features_basic():
    """Test basic rolling aggregation with simple data."""
    # Arrange
    data = pd.DataFrame(
        {"load": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=5, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),  # 2-hour window
        aggregation_functions=["mean", "max", "min"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert
    assert result.sample_interval == dataset.sample_interval

    # Check columns exist
    assert "rolling_mean_load_PT2H" in result.data.columns
    assert "rolling_max_load_PT2H" in result.data.columns
    assert "rolling_min_load_PT2H" in result.data.columns

    # Check values (2-hour rolling window)
    # Index 0: [1] -> mean=1, max=1, min=1
    # Index 1: [1,2] -> mean=1.5, max=2, min=1
    # Index 2: [2,3] -> mean=2.5, max=3, min=2
    # Index 3: [3,4] -> mean=3.5, max=4, min=3
    # Index 4: [4,5] -> mean=4.5, max=5, min=4
    expected_mean = [1.0, 1.5, 2.5, 3.5, 4.5]
    expected_max = [1.0, 2.0, 3.0, 4.0, 5.0]
    expected_min = [1.0, 1.0, 2.0, 3.0, 4.0]

    assert result.data["rolling_mean_load_PT2H"].to_list() == expected_mean
    assert result.data["rolling_max_load_PT2H"].to_list() == expected_max
    assert result.data["rolling_min_load_PT2H"].to_list() == expected_min


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_rolling_aggregates_preserve_polars_window_semantics_with_missing_values(lazy: bool):
    # Arrange
    timestamps = pd.date_range("2023-01-01 00:00:00", periods=6, freq="1h")
    native_data = pl.DataFrame(
        {"timestamp": timestamps.to_list(), "load": [10.0, None, 30.0, 40.0, np.nan, 60.0]}
    )
    dataset = TimeSeriesDataset(native_data.lazy() if lazy else native_data, sample_interval=timedelta(hours=1))
    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=3),
        aggregation_functions=["mean", "median", "max", "min"],
        horizons=[LeadTime.from_string("PT36H")],
    )
    transform.fit(dataset)

    # Act
    result = transform.transform(dataset)

    # Assert
    assert isinstance(result.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_result = result.to_native()
    result_frame = native_result.collect() if lazy else native_result
    expected = {
        "mean": [10.0, 10.0, 20.0, 35.0, 35.0, 50.0],
        "median": [10.0, 10.0, 20.0, 35.0, 35.0, 50.0],
        "max": [10.0, 10.0, 30.0, 40.0, 40.0, 60.0],
        "min": [10.0, 10.0, 10.0, 30.0, 30.0, 40.0],
    }
    for function, expected_values in expected.items():
        column = f"rolling_{function}_load_PT3H"
        assert result_frame.get_column(column).to_list() == expected_values


def test_rolling_aggregate_features_with_nan():
    """Test rolling aggregation handles NaN values correctly."""
    # Arrange
    data = pd.DataFrame(
        {"load": [1.0, np.nan, 3.0, 4.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=4, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert
    # Index 0: [1] -> mean=1.0
    # Index 1: [1, NaN] -> mean=1.0 (pandas ignores NaN)
    # Index 2: [NaN, 3] -> mean=3.0 (pandas ignores NaN)
    # Index 3: [3, 4] -> mean=3.5
    expected_mean = [1.0, 1.0, 3.0, 3.5]

    assert result.data["rolling_mean_load_PT2H"].to_list() == expected_mean


def test_rolling_aggregates_eager_polars_use_training_fallback_when_inference_is_missing():
    # Arrange
    train_timestamps = pd.date_range("2023-01-01 00:00:00", periods=5, freq="1h")
    train_dataset = TimeSeriesDataset(
        pl.DataFrame({"timestamp": train_timestamps.to_list(), "load": [10.0, 20.0, 30.0, 40.0, 50.0]}),
        sample_interval=timedelta(hours=1),
    )
    inference_timestamps = pd.date_range("2023-01-01 03:00:00", periods=3, freq="1h")
    inference_dataset = TimeSeriesDataset(
        pl.DataFrame({"timestamp": inference_timestamps.to_list(), "load": [None, None, None]}),
        sample_interval=timedelta(hours=1),
    )
    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean", "max"],
        horizons=[LeadTime.from_string("PT36H")],
    )
    transform.fit(train_dataset)

    # Act
    result = transform.transform(inference_dataset)

    # Assert
    assert result.data.get_column("rolling_mean_load_PT2H").to_list() == [45.0, 45.0, 45.0]
    assert result.data.get_column("rolling_max_load_PT2H").to_list() == [50.0, 50.0, 50.0]


def test_rolling_aggregate_features_missing_column_raises_error():
    """Test that transform raises error when required column is missing."""
    # Arrange
    data = pd.DataFrame(
        {"not_load": [1.0, 2.0, 3.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=3, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))
    transform = RollingAggregatesAdder(
        feature="load",
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act & Assert
    with pytest.raises(MissingColumnsError, match="Missing required columns"):
        transform.fit(dataset)

    with pytest.raises(MissingColumnsError, match="Missing required columns"):
        transform.transform(dataset)


def test_rolling_aggregate_features_empty_feature_on_fit():
    """Test that transform applies fallback strategy when feature is fully missing during inference."""
    # Arrange
    train_data = pd.DataFrame(
        {"load": [np.nan, np.nan, np.nan]},
        index=pd.date_range("2023-01-01 00:00:00", periods=3, freq="1h"),
    )
    train_dataset = TimeSeriesDataset(train_data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(train_dataset)
    result = transform.transform(train_dataset)

    # Assert
    assert "rolling_mean_load_PT2H" in result.data.columns
    assert np.isnan(result.data["rolling_mean_load_PT2H"].to_list()).all()


def test_rolling_aggregate_features_partial_missing_during_inference():
    """Test that transform computes fresh aggregates when recent data is available."""
    # Arrange - training data
    train_data = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=3, freq="1h"),
    )
    train_dataset = TimeSeriesDataset(train_data, sample_interval=timedelta(hours=1))

    # Inference data: some recent values available, then NaN for forecast horizon
    test_data = pd.DataFrame(
        {"load": [40.0, 50.0, np.nan, np.nan]},
        index=pd.date_range("2023-01-01 03:00:00", periods=4, freq="1h"),
    )
    test_dataset = TimeSeriesDataset(test_data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean", "max"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(train_dataset)
    result = transform.transform(test_dataset)

    # Assert
    assert not np.isnan(result.data["rolling_mean_load_PT2H"].to_list()).any()
    assert not np.isnan(result.data["rolling_max_load_PT2H"].to_list()).any()

    # First row: only 40 in window → mean=40, max=40
    mean_values = result.data["rolling_mean_load_PT2H"].to_list()
    max_values = result.data["rolling_max_load_PT2H"].to_list()
    assert mean_values[0] == 40.0
    assert max_values[0] == 40.0

    # Second row: [40, 50] in window → mean=45, max=50
    assert mean_values[1] == 45.0
    assert max_values[1] == 50.0

    # Third and fourth rows: NaN target, forward-fill from last computed
    assert mean_values[2:] == [45.0, 45.0]
    assert max_values[2:] == [50.0, 50.0]


def test_rolling_aggregate_fallback_uses_last_valid_from_training():
    """Test fallback uses last valid aggregate from training when inference data is all NaN."""
    # Arrange
    train_data = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0, 40.0, 50.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=5, freq="1h"),
    )
    train_dataset = TimeSeriesDataset(train_data, sample_interval=timedelta(hours=1))

    # Inference data with no valid target values
    test_data = pd.DataFrame(
        {"load": [np.nan, np.nan, np.nan]},
        index=pd.date_range("2023-01-01 03:00:00", periods=3, freq="1h"),
    )
    test_dataset = TimeSeriesDataset(test_data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean", "max"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(train_dataset)
    result = transform.transform(test_dataset)

    # Assert - all values filled with last valid aggregate from training
    # Last valid from training: mean of [40, 50] = 45.0, max = 50.0
    assert "rolling_mean_load_PT2H" in result.data.columns
    assert "rolling_max_load_PT2H" in result.data.columns
    assert not np.isnan(result.data["rolling_mean_load_PT2H"].to_list()).any()
    assert not np.isnan(result.data["rolling_max_load_PT2H"].to_list()).any()

    assert result.data["rolling_mean_load_PT2H"].to_list() == [45.0] * 3
    assert result.data["rolling_max_load_PT2H"].to_list() == [50.0] * 3


def test_rolling_aggregate_features_default_parameters():
    """Test transform works with default parameters."""
    # Arrange
    data = pd.DataFrame(
        {"load": [1.0, 2.0, 3.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=3, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        horizons=[LeadTime.from_string("PT36H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert - default is 24-hour window with median, min, max
    assert "rolling_median_load_P1D" in result.data.columns
    assert "rolling_min_load_P1D" in result.data.columns
    assert "rolling_max_load_P1D" in result.data.columns


def test_features_added_lists_columns_for_single_horizon():
    """features_added() reports the rolling-aggregate columns for a single horizon."""
    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean", "max"],
        horizons=[LeadTime.from_string("PT36H")],
    )

    assert transform.features_added() == ["rolling_mean_load_PT2H", "rolling_max_load_PT2H"]


def test_features_added_empty_when_multiple_horizons():
    """features_added() must match transform()'s no-op when multiple horizons are configured.

    Regression: features_added() previously promised rolling-aggregate columns that
    transform() does not add when len(horizons) > 1, so downstream consumers relying
    on features_added() expected columns that never materialized.
    """
    # Arrange
    data = pd.DataFrame(
        {"load": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=pd.date_range("2023-01-01 00:00:00", periods=5, freq="1h"),
    )
    dataset = TimeSeriesDataset(data, sample_interval=timedelta(hours=1))

    transform = RollingAggregatesAdder(
        feature="load",
        rolling_window_size=timedelta(hours=2),
        aggregation_functions=["mean", "max"],
        horizons=[LeadTime.from_string("PT24H"), LeadTime.from_string("PT48H")],
    )
    transform.fit(dataset)

    # Act - transform() is a no-op for multiple horizons
    result = transform.transform(dataset)

    # Assert - no columns added, and features_added() reports nothing (consistent)
    assert list(result.data.columns) == list(dataset.data.columns)
    assert transform.features_added() == []
