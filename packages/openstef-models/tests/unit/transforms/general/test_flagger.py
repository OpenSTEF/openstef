# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <short.term.energy.forecasts@alliander.com>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import timedelta

import narwhals as nw
import pandas as pd
import polars as pl
import pytest

from openstef_core.datasets import TimeSeriesDataset
from openstef_models.transforms.general import Flagger
from openstef_models.utils.feature_selection import FeatureSelection


@pytest.fixture
def train_dataset() -> TimeSeriesDataset:
    """Training dataset with three features A, B, C."""
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0], "C": [1.0, 2.0, 3.0]},
            index=pd.date_range("2025-01-01", periods=3, freq="1h"),
        ),
        sample_interval=timedelta(hours=1),
    )


@pytest.fixture
def test_dataset() -> TimeSeriesDataset:
    """Test dataset with values outside training ranges."""
    return TimeSeriesDataset(
        data=pd.DataFrame(
            {"A": [2, 2], "B": [0.0, 2.0], "C": [1, 4]},
            index=pd.date_range("2025-01-06", periods=2, freq="1h"),
        ),
        sample_interval=timedelta(hours=1),
    )


def test_flagger__fit_transform(
    train_dataset: TimeSeriesDataset,
    test_dataset: TimeSeriesDataset,
):
    """Test fit and transform flags correctly."""
    # Arrange
    flagger = Flagger(selection=FeatureSelection(include={"A", "B", "C"}))

    # Act
    flagger.fit(train_dataset)
    transformed_dataset = flagger.transform(test_dataset)

    # Assert
    expected_df = pd.DataFrame(
        {
            "A": [1, 1],
            "B": [0, 1],
            "C": [0, 0],
        },
        index=pd.DatetimeIndex(test_dataset.index.to_list(), name=test_dataset.index.name),
    )
    pd.testing.assert_frame_equal(transformed_dataset.to_pandas(), expected_df)
    assert transformed_dataset.sample_interval == test_dataset.sample_interval


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_flagger_preserves_polars_backend_and_boundary_behavior(lazy: bool) -> None:
    # Arrange
    train_data = pl.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=3, freq="h").to_list(),
            "A": [1.0, 2.0, 3.0],
            "B": [10.0, 20.0, 30.0],
            "unused": [0.0, 1.0, 2.0],
        }
    )
    test_data = pl.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-02", periods=3, freq="h").to_list(),
            "A": [1.0, 2.0, 4.0],
            "B": [15.0, 30.0, 31.0],
            "unused": [3.0, 4.0, 5.0],
        }
    )
    training_dataset = TimeSeriesDataset(train_data.lazy() if lazy else train_data, timedelta(hours=1))
    test_dataset = TimeSeriesDataset(test_data.lazy() if lazy else test_data, timedelta(hours=1))
    flagger = Flagger(selection=FeatureSelection(include={"A", "B"}))

    # Act
    flagger.fit(training_dataset)
    result = flagger.transform(test_dataset)

    # Assert
    assert isinstance(result.data, nw.LazyFrame if lazy else nw.DataFrame)
    native_result = result.to_native(collect=True)
    assert isinstance(native_result, pl.DataFrame)
    assert native_result.columns == ["timestamp", "A", "B"]
    assert native_result.get_column("A").to_list() == [0, 1, 0]
    assert native_result.get_column("B").to_list() == [1, 0, 0]
