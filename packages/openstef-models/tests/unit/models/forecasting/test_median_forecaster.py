# SPDX-FileCopyrightText: 2017-2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0
import re
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets import ForecastInputDataset
from openstef_core.testing import create_timeseries_dataset
from openstef_core.types import LeadTime, Q
from openstef_models.models.forecasting.forecaster import ForecastDataset
from openstef_models.models.forecasting.median_forecaster import MedianForecaster


def test_median_returns_median():
    # Arrange
    index = pd.date_range("2020-01-01T00:00", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 4.0, 7.0],
        load_lag_PT1H=[1.0, np.nan, np.nan],
        load_lag_PT2H=[4.0, 1.0, np.nan],
        load_lag_PT3H=[7.0, 4.0, 1.0],
        check_frequency=True,
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [4.0, 4.0, 4.0],
            },
            index=index,
        ),
        sample_interval=training_input_data.sample_interval,
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT36H")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_handles_some_missing_data():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1H=[1.0, np.nan, np.nan],
        load_lag_PT2H=[np.nan, 1.0, np.nan],
        load_lag_PT3H=[3.0, np.nan, 1.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [2.0, 1.5, 1.5],
            },
            index=index,
        ),
        sample_interval=training_input_data.sample_interval,
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_handles_missing_data_for_some_horizons():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[5.0, 5.0, 5.0],
        load_lag_PT1H=[5.0, np.nan, np.nan],
        load_lag_PT2H=[np.nan, 5.0, np.nan],
        load_lag_PT3H=[np.nan, np.nan, 5.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [5.0, 5.0, 5.0],
            },
            index=index,
        ),
        sample_interval=training_input_data.sample_interval,
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_handles_all_missing_data():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[np.nan, np.nan, np.nan],
        load_lag_PT1H=[np.nan, np.nan, np.nan],
        load_lag_PT2H=[np.nan, np.nan, np.nan],
        load_lag_PT3H=[np.nan, np.nan, np.nan],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [],
            },
            # Slice `index` rather than building a bare `DatetimeIndex([], freq="h")` so the
            # (empty) expected index shares its dtype resolution with the one produced by the
            # real prediction pipeline (pandas infers datetime64 resolution from context, and
            # an index with no data to infer from does not necessarily match one derived from
            # actual timestamps).
            index=index[:0],
        ),
        sample_interval=training_input_data.sample_interval,
        forecast_start=training_input_data.forecast_start,
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_uses_lag_features_if_available():
    # Arrange
    index = pd.date_range("2023-01-01T00:00", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[4.0, 5.0, 6.0],
        load_lag_PT1H=[1.0, 2.0, 3.0],
        load_lag_PT2H=[4.0, 5.0, 6.0],
        load_lag_PT3H=[7.0, 8.0, 9.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [4.0, 5.0, 6.0],
            },
            index=index,
        ),
        sample_interval=training_input_data.sample_interval,
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_handles_small_gap():
    # Arrange
    index = pd.date_range("2023-01-01T00:00", periods=5, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[
            5.0,
            4.0,
            3.0,
            2.0,
            1.0,
        ],
        load_lag_PT1H=[1.0, np.nan, np.nan, np.nan, np.nan],
        load_lag_PT2H=[2.0, 1.0, np.nan, np.nan, np.nan],
        load_lag_PT3H=[3.0, 2.0, 1.0, np.nan, np.nan],
        load_lag_PT4H=[4.0, 3.0, 2.0, 1.0, np.nan],
        load_lag_PT5H=[5.0, 4.0, 3.0, 2.0, 1.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    # Remove the second row to create a small gap
    input_native = training_input_data.to_pandas()
    training_input_data = ForecastInputDataset(
        data=input_native.drop(index=pd.Timestamp("2023-01-01T01:00")),
        sample_interval=training_input_data.sample_interval,
        target_column=training_input_data.target_column,
        forecast_start=training_input_data.forecast_start,
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [3.0, 3.0, 3.0, 3.0],
            },
            index=pd.date_range("2023-01-01T00:00", periods=5, freq="h").delete(1),
        ),
        sample_interval=training_input_data.sample_interval,
    )
    expected_result.index.freq = None  # ty: ignore[invalid-assignment]

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_pandas(), expected_result.to_pandas(), check_freq=False)


def test_median_handles_large_gap():
    # Arrange
    index_1 = pd.date_range("2023-01-01T00:00", periods=3, freq="h")
    training_data_1 = create_timeseries_dataset(
        index=index_1,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1H=[4.0, 5.0, 6.0],
        load_lag_PT2H=[7.0, 8.0, 9.0],
    )

    index_2 = pd.date_range("2023-01-02T01:00", periods=3, freq="h")
    training_data_2 = create_timeseries_dataset(
        index=index_2,
        load=[10.0, 11.0, 12.0],
        load_lag_PT1H=[13.0, 14.0, 15.0],
        load_lag_PT2H=[16.0, 17.0, 18.0],
    )

    training_data = training_data_1.copy_with(
        data=pd.concat([training_data_1.to_native(), training_data_2.to_native()]),
        is_sorted=True,
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index_1[0],
    )

    expected_result = ForecastDataset(
        data=pd.DataFrame(
            {
                "quantile_P50": [5.5, 6.5, 7.5, 14.5, 15.5, 16.5],
            },
            index=pd.DatetimeIndex(pd.concat([index_1.to_series(), index_2.to_series()])),
        ),
        sample_interval=training_input_data.sample_interval,
    )
    expected_result.index.freq = None  # ty: ignore[invalid-assignment]

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act
    model.fit(training_input_data)
    result = model.predict(training_input_data)

    # Assert
    assert result.sample_interval == expected_result.sample_interval
    pd.testing.assert_frame_equal(result.to_native(), expected_result.to_native(), check_freq=False)


def test_median_fit_with_missing_features_raises():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1H=[1.0, 2.0, 3.0],
        load_lag_PT2H=[4.0, 5.0, 6.0],
        load_lag_PT3H=[7.0, 8.0, 9.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3H")])
    model = config
    model.fit(training_input_data)

    # Create prediction data missing one lag feature
    prediction_data = training_data.to_native().drop(columns=["load_lag_PT3H"])
    prediction_input_data = ForecastInputDataset(
        data=prediction_data,
        target_column="load",
        forecast_start=index[0],
        sample_interval=training_input_data.sample_interval,
    )

    # Act & Assert
    with pytest.raises(ValueError, match="The input data is missing the following lag features"):
        model.predict(prediction_input_data)


def test_median_fit_with_no_lag_features_raises():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        unrelated_feature=[1.0, 2.0, 3.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3H")])
    model = config

    # Act & Assert
    with pytest.raises(ValueError, match=r"No lag features found in the input data."):
        model.fit(training_input_data)


def test_median_fit_with_inconsistent_lag_features_raises():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="h")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1H=[1.0, 2.0, 3.0],
        load_lag_PT5H=[4.0, 5.0, 6.0],
        load_lag_PT60H=[7.0, 8.0, 9.0],
        load_lag_P4D=[10.0, 11.0, 12.0],
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3H")])
    model = config

    # Act & Assert
    with pytest.raises(ValueError, match="Lag features are not evenly spaced"):
        model.fit(training_input_data)


def test_median_fit_with_inconsistent_frequency_raises():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="min")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1H=[1.0, 2.0, 3.0],
        load_lag_PT2H=[4.0, 5.0, 6.0],
        load_lag_PT3H=[7.0, 8.0, 9.0],
        sample_interval=timedelta(minutes=1),
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3H")])
    model = config

    # Act & Assert
    with pytest.raises(
        ValueError,
        match=re.escape(
            r"Lag feature interval (1:00:00) does not match data frequency (0:01:00). Please ensure lag features match the data frequency."
        ),
    ):
        model.fit(training_input_data)


def test_predicting_without_fitting_raises():
    # Arrange
    index = pd.date_range("2023-01-01", periods=3, freq="min")
    training_data = create_timeseries_dataset(
        index=index,
        load=[1.0, 2.0, 3.0],
        load_lag_PT1M=[1.0, 2.0, 3.0],
        load_lag_PT2M=[4.0, 5.0, 6.0],
        load_lag_PT3M=[7.0, 8.0, 9.0],
        sample_interval=timedelta(minutes=1),
    )

    training_input_data = ForecastInputDataset.from_timeseries(
        dataset=training_data,
        target_column="load",
        forecast_start=index[0],
    )

    config = MedianForecaster(quantiles=[Q(0.5)], horizons=[LeadTime.from_string("PT3M")])
    model = config

    # Act & Assert
    with pytest.raises(AttributeError, match="This MedianForecaster instance is not fitted yet"):
        model.predict(training_input_data)
