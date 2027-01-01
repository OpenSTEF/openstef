# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets import TimeSeriesDataset
from openstef_core.exceptions import MissingColumnsError
from openstef_core.types import LeadTime
from openstef_models.transforms.time_domain import RollingAggregatesAdder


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
        horizons=[LeadTime.from_string("PT1H")],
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

    # Check values (2-hour rolling window that ends one horizon, here 1 hour, before the row)
    # Index 0: nothing known yet
    # Index 1: [1] -> mean=1, max=1, min=1
    # Index 2: [1,2] -> mean=1.5, max=2, min=1
    # Index 3: [2,3] -> mean=2.5, max=3, min=2
    # Index 4: [3,4] -> mean=3.5, max=4, min=3
    expected_mean = [np.nan, 1.0, 1.5, 2.5, 3.5]
    expected_max = [np.nan, 1.0, 2.0, 3.0, 4.0]
    expected_min = [np.nan, 1.0, 1.0, 2.0, 3.0]

    np.testing.assert_array_equal(result.data["rolling_mean_load_PT2H"], expected_mean)
    np.testing.assert_array_equal(result.data["rolling_max_load_PT2H"], expected_max)
    np.testing.assert_array_equal(result.data["rolling_min_load_PT2H"], expected_min)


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
        horizons=[LeadTime.from_string("PT1H")],
    )

    # Act
    transform.fit(dataset)
    result = transform.transform(dataset)

    # Assert
    # Index 0: nothing known yet
    # Index 1: [1] -> mean=1.0
    # Index 2: [1, NaN] -> mean=1.0 (the last known aggregate)
    # Index 3: [NaN, 3] -> mean=3.0 (pandas ignores NaN)
    expected_mean = [np.nan, 1.0, 1.0, 3.0]

    np.testing.assert_array_equal(result.data["rolling_mean_load_PT2H"], expected_mean)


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
    assert result.data["rolling_mean_load_PT2H"].isna().all()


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
        horizons=[LeadTime.from_string("PT1H")],
    )

    # Act
    transform.fit(train_dataset)
    result = transform.transform(test_dataset)

    # Assert
    # First row: nothing known yet. Second row: [40]. Third row: [40, 50].
    # Fourth row: beyond the horizon, so the last known aggregate.
    np.testing.assert_array_equal(result.data["rolling_mean_load_PT2H"], [np.nan, 40.0, 45.0, 45.0])
    np.testing.assert_array_equal(result.data["rolling_max_load_PT2H"], [np.nan, 40.0, 50.0, 50.0])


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
    assert not result.data["rolling_mean_load_PT2H"].isna().any()
    assert not result.data["rolling_max_load_PT2H"].isna().any()

    for i in range(3):
        assert result.data["rolling_mean_load_PT2H"].iloc[i] == 45.0
        assert result.data["rolling_max_load_PT2H"].iloc[i] == 50.0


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
    assert result.data.columns.tolist() == dataset.data.columns.tolist()
    assert transform.features_added() == []


@pytest.fixture
def quarter_hourly_load() -> TimeSeriesDataset:
    """Ten days of random load."""
    index = pd.date_range("2024-06-01", periods=10 * 96, freq="15min")
    load = np.random.default_rng(0).normal(size=len(index))
    return TimeSeriesDataset(pd.DataFrame({"load": load}, index=index), sample_interval=timedelta(minutes=15))


def test_rolling_aggregate_features_exclude_load_within_horizon(quarter_hourly_load: TimeSeriesDataset):
    """Test that load that is unknown when the forecast is made does not change the features."""
    # Arrange
    transform = RollingAggregatesAdder(
        feature="load",
        aggregation_functions=["mean", "median", "max", "min"],
        horizons=[LeadTime.from_string("PT36H")],
    )
    transform.fit(quarter_hourly_load)
    row = quarter_hourly_load.data.index[-1]
    changed = quarter_hourly_load.data.copy()
    changed.loc[changed.index > row - timedelta(hours=36), "load"] = 1000.0

    # Act
    before = transform.transform(quarter_hourly_load).data.loc[row, transform.features_added()]
    after = transform.transform(quarter_hourly_load.copy_with(changed)).data.loc[row, transform.features_added()]

    # Assert
    pd.testing.assert_series_equal(before, after)


def test_rolling_aggregate_features_equal_in_training_and_inference(quarter_hourly_load: TimeSeriesDataset):
    """Test that the features of a moment are the same in training and in a real forecast."""
    # Arrange
    horizon = timedelta(hours=36)
    transform = RollingAggregatesAdder(
        feature="load", aggregation_functions=["mean", "max"], horizons=[LeadTime(horizon)]
    )
    transform.fit(quarter_hourly_load)
    forecast_start = quarter_hourly_load.data.index[-1] - horizon
    unknown = quarter_hourly_load.data.copy()
    unknown.loc[unknown.index > forecast_start, "load"] = np.nan

    # Act
    training = transform.transform(quarter_hourly_load).data
    inference = transform.transform(quarter_hourly_load.copy_with(unknown)).data

    # Assert
    pd.testing.assert_frame_equal(training[transform.features_added()], inference[transform.features_added()])
