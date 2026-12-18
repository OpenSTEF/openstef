# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for ResidualsStandardDeviationAdder transform."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets import ForecastDataset
from openstef_core.exceptions import NotFittedError
from openstef_core.types import Quantile
from openstef_models.transforms.postprocessing.residuals_standard_deviation_adder import (
    ResidualsStandardDeviationAdder,
)


@pytest.fixture
def validation_predictions() -> ForecastDataset:
    """Validation predictions spanning 6 days."""
    index = pd.date_range("2018-01-01 00:00:00", periods=144, freq="1h")

    return ForecastDataset(
        data=pd.DataFrame(
            {
                "load": np.tile([4.0, 2.0, 5.0, 2.0, 4.0, 2.0, 5.0, 2.0], 18),
                Quantile(0.5).format(): np.tile([5.0, 6.0, 7.0, 8.0], 36),
                "horizon": [timedelta(hours=6)] * 72 + [timedelta(hours=12)] * 72,
            },
            index=index,
        ),
        sample_interval=timedelta(minutes=15),
        forecast_start=datetime.fromisoformat("2018-01-01T00:00:00"),
    )


@pytest.fixture
def predictions() -> ForecastDataset:
    """Predictions to be processed."""
    forecast_start = datetime.fromisoformat("2018-01-03T00:00:00")
    forecast_index = pd.date_range(forecast_start, periods=10, freq="1h")
    return ForecastDataset(
        data=pd.DataFrame(
            {
                "load": [4.0, 2.0, 5.0, 2.0, 4.0, 2.0, 5.0, 2.0, 4.0, 2.0],
                Quantile(0.5).format(): np.ones(10) * 10.0,
                "horizon": timedelta(days=6),
            },
            index=forecast_index,
        ),
        sample_interval=timedelta(minutes=15),
        forecast_start=forecast_start,
    )


def test_single_horizon_workflow(
    validation_predictions: ForecastDataset,
    predictions: ForecastDataset,
):
    """Test complete single-horizon workflow with quantile generation."""
    # Arrange
    quantiles = [Quantile(0.1), Quantile(0.5), Quantile(0.9)]
    applicator = ResidualsStandardDeviationAdder(quantiles=quantiles)

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)
    native_result = result.to_native()

    # Assert
    # Should have all quantile columns
    for q in quantiles:
        assert q.format() in native_result.columns

    # Quantiles should follow normal distribution properties: P10 <= P50 <= P90
    assert (native_result["quantile_P10"] <= native_result["quantile_P50"]).all()
    assert (native_result["quantile_P50"] <= native_result["quantile_P90"]).all()

    # P50 should match original median (within floating point tolerance)
    pd.testing.assert_series_equal(
        native_result["quantile_P50"],
        predictions.to_native()["quantile_P50"],
        rtol=1e-10,
    )

    # No NaN values
    assert not native_result["quantile_P10"].isna().any()
    assert not native_result["quantile_P50"].isna().any()
    assert not native_result["quantile_P90"].isna().any()
    assert not native_result["stdev"].isna().any()


def test_no_add_quantiles_from_std(
    validation_predictions: ForecastDataset,
    predictions: ForecastDataset,
):
    """Test complete single-horizon workflow with quantile generation."""
    # Arrange
    quantiles = [Quantile(0.1), Quantile(0.5), Quantile(0.9)]
    applicator = ResidualsStandardDeviationAdder(quantiles=quantiles, add_quantiles_from_std=False)

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)
    native_result = result.to_native()

    # Assert
    assert "quantile_P10" not in native_result.columns
    assert "quantile_P90" not in native_result.columns
    assert "quantile_P50" in native_result.columns
    assert "stdev" in native_result.columns
    assert not native_result["quantile_P50"].isna().any()
    assert not native_result["stdev"].isna().any()


@pytest.mark.parametrize("add_quantiles_from_std", [True, False])
def test_quantiles_none(
    add_quantiles_from_std: bool,
    validation_predictions: ForecastDataset,
    predictions: ForecastDataset,
):
    """Test complete single-horizon workflow with quantile generation."""
    # Arrange
    applicator = ResidualsStandardDeviationAdder(quantiles=None, add_quantiles_from_std=add_quantiles_from_std)

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)

    # Assert
    pd.testing.assert_frame_equal(result.to_native(), predictions.to_native(), check_freq=False)


def test_multi_horizon_workflow(
    validation_predictions: ForecastDataset,
    predictions: ForecastDataset,
):
    """Test complete multi-horizon workflow."""
    # Arrange
    applicator = ResidualsStandardDeviationAdder(quantiles=[Quantile(0.1), Quantile(0.5), Quantile(0.9)])

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)
    native_result = result.to_native()

    # Assert
    # Should learn stdev for both horizons
    assert applicator.standard_deviation.shape == (24, 2)
    assert "PT6H" in applicator.standard_deviation.columns
    assert "PT12H" in applicator.standard_deviation.columns

    # Should have quantile columns
    assert "quantile_P10" in native_result.columns
    assert "quantile_P50" in native_result.columns
    assert "quantile_P90" in native_result.columns
    assert "stdev" in native_result.columns

    # Quantiles should follow normal distribution properties
    assert (native_result["quantile_P10"] <= native_result["quantile_P50"]).all()
    assert (native_result["quantile_P50"] <= native_result["quantile_P90"]).all()

    # P50 should match original median
    pd.testing.assert_series_equal(
        native_result["quantile_P50"],
        predictions.to_native()["quantile_P50"],
        rtol=1e-10,
    )

    # Uncertainty (quantile spread) should increase with forecast horizon
    spread = native_result["quantile_P90"] - native_result["quantile_P10"]
    assert spread.iloc[5:].mean() >= spread.iloc[:5].mean()


def test_fit__computes_hourly_standard_deviation_correctly(
    validation_predictions: ForecastDataset,
):
    """Test that fit() correctly computes hour-specific standard deviations."""
    # Arrange
    applicator = ResidualsStandardDeviationAdder()

    # Act
    applicator.fit(validation_predictions)

    # Assert
    stdev_df = applicator.standard_deviation
    assert stdev_df.index.name == "hour"
    assert len(stdev_df) == 24
    assert stdev_df.shape[1] == 2  # Two horizons: 6h and 12h
    assert (stdev_df >= 0).all().all()
    assert not stdev_df.isna().any().any()


def test_fit__uses_pooled_std_for_under_sampled_hours(
    predictions: ForecastDataset,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing and singleton hourly groups use pooled same-horizon uncertainty."""
    # Arrange
    index = pd.date_range("2026-01-01", periods=48, freq="1h").delete(29)
    residuals = np.arange(len(index), dtype=float)
    validation_predictions = ForecastDataset(
        data=pd.DataFrame(
            {
                "load": residuals,
                Quantile(0.5).format(): np.zeros(len(index)),
                "horizon": [timedelta(hours=6)] * len(index),
            },
            index=index,
        ),
        sample_interval=timedelta(hours=1),
        forecast_start=index[0],
    )
    applicator = ResidualsStandardDeviationAdder(quantiles=[Quantile(0.5)])

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)

    # Assert
    pooled_std = pd.Series(residuals).std()
    hourly_std = applicator.standard_deviation["PT6H"]
    assert hourly_std.loc[5] == pooled_std
    assert hourly_std.loc[0] == pd.Series([residuals[0], residuals[24]]).std()
    assert result.to_native()["stdev"].notna().all()
    assert "pooled uncertainty is used" in caplog.text


def test_fit__passes_through_when_pooled_std_is_unavailable(
    predictions: ForecastDataset,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One finite residual cannot estimate uncertainty and does not block forecasting."""
    # Arrange
    index = pd.date_range("2026-01-01", periods=1, freq="1h")
    validation_predictions = ForecastDataset(
        data=pd.DataFrame(
            {
                "load": [1.0],
                Quantile(0.5).format(): [0.0],
                "horizon": [timedelta(hours=6)],
            },
            index=index,
        ),
        sample_interval=timedelta(hours=1),
        forecast_start=index[0],
    )
    applicator = ResidualsStandardDeviationAdder(quantiles=[Quantile(0.5)])

    # Act
    applicator.fit(validation_predictions)
    result = applicator.transform(predictions)

    # Assert
    assert applicator.is_fitted
    pd.testing.assert_frame_equal(result.to_native(), predictions.to_native(), check_freq=False)
    assert "cannot be estimated" in caplog.text


def test_transform__raises_error_when_not_fitted(
    predictions: ForecastDataset,
):
    """Test that transform() raises NotFittedError when called before fit()."""
    # Arrange
    applicator = ResidualsStandardDeviationAdder(quantiles=[Quantile(0.5)])

    # Act & Assert
    with pytest.raises(NotFittedError, match="ResidualsStandardDeviationAdder"):
        applicator.transform(predictions)
