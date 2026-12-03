# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import numpy as np
import pandas as pd

from openstef_core.datasets import ForecastDataset
from openstef_models.transforms.postprocessing import QuantileSorter


def test_quantile_sorter_transform_enforces_monotonic_ordering():
    """Test that QuantileSorter correctly sorts quantiles to enforce monotonic ordering."""
    # Arrange
    sorter = QuantileSorter()
    unsorted_dataset = ForecastDataset(
        data=pd.DataFrame(
            {
                "load": [0.7, 1.7, 2.7],
                "quantile_P10": [1.0, 2.0, 3.0],
                "quantile_P50": [0.5, 1.5, 2.5],  # Violates ordering
                "quantile_P90": [2.0, 3.0, 4.0],
                "horizon": timedelta(hours=1),
            },
            index=pd.date_range("2025-01-01", periods=3, freq="1h"),
        ),
        sample_interval=timedelta(hours=1),
    )
    expected_sorted_data = pd.DataFrame(
        {
            "quantile_P10": [0.5, 1.5, 2.5],
            "quantile_P50": [1.0, 2.0, 3.0],
            "quantile_P90": [2.0, 3.0, 4.0],
        },
        index=unsorted_dataset.data.index,
    )

    # Act - PostprocessingTransform expects tuple[I, O] where I is input data (unused here)
    sorted_dataset = sorter.transform(unsorted_dataset)

    # Assert
    # Check that all rows have the expected sorted values
    pd.testing.assert_frame_equal(sorted_dataset.quantiles_data, expected_sorted_data)

    # Check that sample interval and index are preserved
    assert sorted_dataset.sample_interval == unsorted_dataset.sample_interval
    pd.testing.assert_index_equal(sorted_dataset.data.index, unsorted_dataset.data.index)


def test_quantile_sorter_preserves_nonfinite_positions():
    # Arrange
    index = pd.date_range("2026-01-01", periods=3, tz="UTC", freq="15min")
    quantiles = ["quantile_P10", "quantile_P30", "quantile_P50", "quantile_P90"]
    predictions = pd.DataFrame(
        [[8.0, np.nan, 2.0, 4.0], [np.inf, 9.0, -np.inf, 3.0], [np.nan, np.inf, -np.inf, np.nan]],
        columns=quantiles,
        index=index,
    )
    expected = pd.DataFrame(
        [[2.0, np.nan, 4.0, 8.0], [np.inf, 3.0, -np.inf, 9.0], [np.nan, np.inf, -np.inf, np.nan]],
        columns=quantiles,
        index=index,
    )
    dataset = ForecastDataset(predictions)

    # Act
    result = QuantileSorter().transform(dataset)

    # Assert
    pd.testing.assert_frame_equal(result.quantiles_data, expected)
    pd.testing.assert_frame_equal(dataset.quantiles_data, predictions)
