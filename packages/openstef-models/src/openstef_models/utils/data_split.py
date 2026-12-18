# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Time series dataset splitting utilities for training and evaluation.

Provides various strategies for splitting time series datasets into training,
validation, and test sets. Supports chronological splits, stratified splits
based on extreme values, and custom date-based splits.

Key functions handle the temporal nature of forecasting data, ensuring that
training data always precedes test data to prevent information leakage.
"""

import math
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Any, cast

import narwhals as nw
import numpy as np
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals_timeseries, to_native_timeseries
from openstef_core.exceptions import InsufficientlyCompleteError


def split_by_dates[T: TimeSeriesDataset](
    dataset: T,
    dates_test: Iterable[datetime],
) -> tuple[T, T]:
    """Split a dataset into train and test sets based on specific dates.

    Args:
        dataset: The dataset to split.
        dates_test: Dates to include in the test set. All other dates go to training.

    Returns:
        Tuple of (train_dataset, test_dataset).
    """
    frame, index_column = into_narwhals_timeseries(dataset.data)
    timestamp = nw.col(index_column)
    date_key = (
        timestamp.dt.year().cast(nw.Int64) * 10_000
        + timestamp.dt.month().cast(nw.Int64) * 100
        + timestamp.dt.day().cast(nw.Int64)
    )
    test_date_values = [value.year * 10_000 + value.month * 100 + value.day for value in dates_test]
    is_test_date = date_key.is_in(test_date_values)
    train_data = to_native_timeseries(dataset.data, frame.filter(~is_test_date), index_column)
    test_data = to_native_timeseries(dataset.data, frame.filter(is_test_date), index_column)
    return dataset._copy_with_data(train_data), dataset._copy_with_data(test_data)  # noqa: SLF001 - allow protected access, invariants are maintained


def split_by_date[T: TimeSeriesDataset](
    dataset: T,
    split_date: datetime,
) -> tuple[T, T]:
    """Split a dataset into train and test sets based on a specific date.

    Args:
        dataset: The dataset to split.
        split_date: The date to split on. Data before this date goes to train,
            data at/after goes to test.

    Returns:
        Tuple of (train_dataset, test_dataset).
    """
    frame, index_column = into_narwhals_timeseries(dataset.data)
    train_data = to_native_timeseries(dataset.data, frame.filter(nw.col(index_column) < split_date), index_column)
    test_data = to_native_timeseries(dataset.data, frame.filter(nw.col(index_column) >= split_date), index_column)
    return dataset._copy_with_data(train_data), dataset._copy_with_data(test_data)  # noqa: SLF001 - allow protected access, invariants are maintained


def chronological_train_test_split[T: TimeSeriesDataset](
    dataset: T,
    test_fraction: float,
) -> tuple[T, T]:
    """Split a dataset into train and test sets chronologically.

    Divides the dataset into training and testing sets based on temporal order,
    ensuring that all training data comes before all testing data. This is the
    standard approach for time series forecasting evaluation.

    The split point is determined by the test_fraction parameter, placing the
    most recent portion of data in the test set.

    Args:
        dataset: The dataset to split.
        test_fraction: Fraction of data to include in the test split.

    Returns:
        Tuple of (train_dataset, test_dataset).

    Raises:
        ValueError: If test_fraction is not between 0 and 1.
        InsufficientlyCompleteError: If dataset has fewer than 2 unique timestamps.
    """
    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")

    if test_fraction <= 0.0:  # validated >= 0.0 above, so this is equivalent to == 0.0 without float equality
        # No test set
        empty_data = dataset.data.filter(nw.col(dataset.index_name).is_in([]))
        return dataset, dataset._copy_with_data(empty_data)  # noqa: SLF001 - allow protected access, invariants are maintained

    index_unique = sorted(set(dataset.index.to_list()))

    n_total = len(index_unique)
    min_timestamps = 2
    if n_total < min_timestamps:
        msg = f"Dataset has {n_total} unique timestamps, need at least {min_timestamps} to split into train/test."
        raise InsufficientlyCompleteError(msg)
    n_test = int(n_total * test_fraction)
    n_test = min(n_test, n_total - 1)  # Ensure at least one for train if possible
    if n_total > 1 and n_test == 0:
        n_test = 1  # Ensure at least one for test if possible
    n_train = n_total - n_test

    split_date = index_unique[n_train]

    return split_by_date(dataset=dataset, split_date=split_date)


def stratified_train_test_split[T: TimeSeriesDataset](
    dataset: T,
    test_fraction: float,
    stratification_fraction: float = 0.15,
    target_column: str = "load",
    random_state: int = 42,
    min_days_for_stratification: int = 4,
) -> tuple[T, T]:
    """Split a dataset into train and test sets with stratification on extreme values.

    Splits data while ensuring that extreme high and low values are proportionally
    represented in both training and testing sets. This helps maintain representative
    distributions for model evaluation, especially important for forecasting tasks
    where extreme events are critical.

    Args:
        dataset: The dataset to split.
        test_fraction: Fraction of data to include in the test split.
        stratification_fraction: Fraction of extreme days to consider for stratification.
        target_column: Column name containing the values to stratify on.
        random_state: Random seed for reproducible splits.
        min_days_for_stratification: Minimum days required for stratification.

    Returns:
        Tuple of (train_dataset, test_dataset).

    Raises:
        ValueError: If test_fraction is not between 0 and 1.

    Note:
        Falls back to chronological splitting if there are too few days for stratification.
    """
    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")

    frame, index_column = into_narwhals_timeseries(dataset.data)
    if isinstance(frame, nw.LazyFrame):
        day_count = collect_if_lazy(
            frame.select(nw.col(index_column).drop_nulls().dt.date().n_unique().alias("n_unique_days"))
        )
        n_unique_days = int(day_count.get_column("n_unique_days").to_list()[0])
    else:
        n_unique_days = len({timestamp.date() for timestamp in dataset.index.to_list()})

    # If not enough days, fall back to simple chronological split
    if n_unique_days < min_days_for_stratification:
        return chronological_train_test_split(dataset=dataset, test_fraction=test_fraction)

    rng = np.random.default_rng(random_state)

    # Get extreme day groups
    target_dataset = dataset.select_features([target_column]).select_version()
    target_frame, index_column = into_narwhals_timeseries(target_dataset.data)
    target_data = target_frame.select(index_column, target_column)
    max_days, min_days, other_days = _get_extreme_days(target_data=target_data, fraction=stratification_fraction)

    # Split each group proportionally between train and test
    _, test_max_days = _sample_dates_for_split(dates=max_days, test_fraction=test_fraction, rng=rng)
    _, test_min_days = _sample_dates_for_split(dates=min_days, test_fraction=test_fraction, rng=rng)
    _, test_other_days = _sample_dates_for_split(dates=other_days, test_fraction=test_fraction, rng=rng)

    # Combine all train and test dates
    test_dates = sorted(set(test_max_days + test_min_days + test_other_days))

    return split_by_dates(dataset=dataset, dates_test=test_dates)


def _sample_dates_for_split(
    dates: list[datetime],
    test_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[datetime], list[datetime]]:
    if not dates:
        return [], []

    min_test_days = 1 if test_fraction > 0.0 else 0
    n_test = max(min_test_days, int(test_fraction * len(dates)))
    n_test = min(n_test, len(dates) - 1)  # Ensure at least one for train if possible

    if len(dates) == 1:
        # Only one date, put in train
        return [], dates

    test_indices = np.sort(rng.choice(len(dates), size=n_test, replace=False))
    test_dates = [dates[int(index)] for index in test_indices]
    test_date_set = set(test_dates)
    train_dates = [date for date in dates if date not in test_date_set]

    return train_dates, test_dates


def _get_extreme_days(
    target_data: nw.DataFrame[Any] | nw.LazyFrame[Any],
    fraction: float = 0.1,
) -> tuple[list[datetime], list[datetime], list[datetime]]:
    frame = collect_if_lazy(target_data)
    timestamp_columns = [column for column in frame.columns if column != "timestamp"]
    if len(timestamp_columns) != 1:
        raise ValueError("Stratified target data must contain one value column besides 'timestamp'.")
    timestamps = frame.get_column("timestamp").to_list()
    values = frame.get_column(timestamp_columns[0]).to_list()
    if not timestamps:
        return [], [], []

    daily_values: dict[datetime, list[float]] = {}
    for timestamp, value in zip(timestamps, values, strict=True):
        if value is None or math.isnan(float(value)):
            continue
        day = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        daily_values.setdefault(day, []).append(float(value))

    first_day = min(timestamps).replace(hour=0, minute=0, second=0, microsecond=0)
    last_day = max(timestamps).replace(hour=0, minute=0, second=0, microsecond=0)
    all_days: list[datetime] = []
    current_day = first_day
    while current_day <= last_day:
        all_days.append(current_day)
        current_day += timedelta(days=1)

    n_days = len(all_days)
    n_extremes = max(int(fraction * n_days), 2)

    populated_days = [day for day in all_days if day in daily_values]
    max_days = sorted(populated_days, key=lambda day: max(daily_values[day]), reverse=True)[:n_extremes]
    min_days = sorted(populated_days, key=lambda day: min(daily_values[day]))[:n_extremes]
    extreme_days = set(max_days) | set(min_days)
    other_days = [day for day in all_days if day not in extreme_days]

    return max_days, min_days, other_days


def train_val_test_split[T](
    dataset: T,
    split_func: Callable[[T, float], tuple[T, T]],
    val_fraction: float,
    test_fraction: float,
) -> tuple[T, T, T]:
    """Split a dataset into train, validation, and test sets chronologically.

    Divides the dataset into training, validation, and testing sets based on temporal order,
    ensuring that all training data comes before all validation data, which comes before all testing data.

    The split points are determined by the val_fraction and test_fraction parameters.

    Args:
        dataset: The dataset to split.
        split_func: Function to use for splitting the dataset into two parts.
        val_fraction: Fraction of data to include in the validation split.
        test_fraction: Fraction of data to include in the test split.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).

    Raises:
        ValueError: If test_fraction + val_fraction is not less than 1.0.
    """
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")

    if test_fraction + val_fraction >= 1.0:
        msg = f"test_fraction ({test_fraction}) + val_fraction ({val_fraction}) must be less than 1.0"
        raise ValueError(msg)

    # First split: separate test set from train+val
    train_val, test = split_func(dataset, test_fraction)

    # Calculate adjusted validation fraction for the remaining data
    # We want val_fraction of the *original* dataset size
    # From the remaining (1 - test_fraction), we need val_fraction
    # So: adjusted = val_fraction / (1 - test_fraction).
    adjusted_val_fraction = val_fraction / (1 - test_fraction)

    # Second split: separate validation from training
    train, val = split_func(train_val, adjusted_val_fraction)

    return train, val, test


class DataSplitter(BaseConfig):
    """Handles splitting of time series data into train, validation, and test sets.

    Supports stratified splitting to ensure representative data distribution
    across splits, particularly for extreme values in forecasting scenarios.
    """

    val_fraction: float = Field(
        default=0.15,
        description="Fraction of data to reserve for the validation set when automatic splitting is used.",
    )
    test_fraction: float = Field(
        default=0.1,
        description="Fraction of data to reserve for the test set when automatic splitting is used.",
    )
    stratification_fraction: float = Field(
        default=0.15,
        description="Fraction of extreme values to use for stratified splitting into train/test sets.",
    )
    min_days_for_stratification: int = Field(
        default=4,
        description="Minimum number of unique days required to perform stratified splitting.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for reproducible splits when stratification is used.",
    )

    def split_dataset[T: TimeSeriesDataset](
        self,
        data: T,
        data_val: T | None = None,
        data_test: T | None = None,
        target_column: str = "load",
    ) -> tuple[T, T | None, T | None]:
        """Prepare and split input data into train, validation, and test sets.

        Args:
            data: Full dataset to split.
            data_val: Optional pre-split validation data.
            data_test: Optional pre-split test data.
            target_column: Column name containing the target variable for stratification.

        Returns:
            Tuple of (train_data, val_data, test_data) where val_data and test_data may be None.
        """
        # Apply splitting strategy
        input_data_train, input_data_val, input_data_test = train_val_test_split(
            dataset=data,
            split_func=lambda dataset, fraction: stratified_train_test_split(
                dataset=dataset,
                test_fraction=fraction,
                stratification_fraction=self.stratification_fraction,
                target_column=target_column,
                random_state=self.random_state,
                min_days_for_stratification=self.min_days_for_stratification,
            ),
            val_fraction=self.val_fraction if data_val is None else 0.0,
            test_fraction=self.test_fraction if data_test is None else 0.0,
        )
        input_data_val = data_val or input_data_val
        input_data_test = data_test or input_data_test

        if len(input_data_val.index) == 0:
            input_data_val = None
        if len(input_data_test.index) == 0:
            input_data_test = None

        return cast("tuple[T, T | None, T | None]", (input_data_train, input_data_val, input_data_test))


__all__ = [
    "DataSplitter",
    "chronological_train_test_split",
    "split_by_date",
    "split_by_dates",
    "stratified_train_test_split",
    "train_val_test_split",
]
