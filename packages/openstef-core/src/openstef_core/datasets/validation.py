# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Validation utilities for time series datasets.

This module provides functions to validate dataset compatibility and integrity,
particularly for operations that combine multiple datasets.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import timedelta

import narwhals as nw
from narwhals.typing import IntoSeries

from openstef_core.datasets.dataframe import FrameInputType, frame_columns, into_narwhals
from openstef_core.datasets.mixins import TimeSeriesMixin
from openstef_core.exceptions import InvalidColumnTypeError, MissingColumnsError, TimeSeriesValidationError


def validate_required_columns(df: FrameInputType, required_columns: Sequence[str]) -> None:
    """Check if the dataset contains all required columns.

    Validates that the dataset includes all specified required columns,
    raising an error if any are missing.

    Args:
        df: The time series dataset to validate.
        required_columns: List of column names that must be present in the dataset.

    Raises:
        MissingColumnsError: If any required columns are missing from the dataset.
    """
    columns = frame_columns(into_narwhals(df))
    missing_columns = [col for col in required_columns if col not in columns]
    if missing_columns:
        raise MissingColumnsError(missing_columns=missing_columns, columns=columns)


def validate_disjoint_columns(datasets: Iterable[TimeSeriesMixin]) -> list[str]:
    """Check if the datasets have overlapping feature names.

    Validates that all datasets have completely disjoint feature sets,
    ensuring no feature appears in multiple datasets.

    Args:
        datasets: Sequence of time series datasets to validate.

    Returns:
        The combined list of all feature names across the datasets.

    Raises:
        TimeSeriesValidationError: If any feature name appears in multiple datasets.
    """
    all_features: list[str] = [feature for d in datasets for feature in d.feature_names]
    if len(all_features) != len(set(all_features)):
        duplicate_features = [item for item, count in Counter(all_features).items() if count > 1]
        raise TimeSeriesValidationError("Datasets have overlapping feature names: " + ", ".join(duplicate_features))

    return all_features


def validate_same_columns(datasets: Iterable[TimeSeriesMixin]) -> list[str]:
    """Check if the datasets have the same feature names.

    Validates that all datasets contain identical sets of feature names,
    which is required for safe concatenation and combination operations.

    Args:
        datasets: Sequence of time series datasets to validate.

    Returns:
        The common list of feature names shared by all datasets.

    Raises:
        TimeSeriesValidationError: If datasets have different feature names.
    """
    feature_sets = {frozenset(d.feature_names) for d in datasets}
    if len(feature_sets) > 1:
        raise TimeSeriesValidationError(
            "Datasets have different feature names: " + "; ".join([", ".join(sorted(fs)) for fs in feature_sets])
        )

    return list(feature_sets.pop())


def validate_same_sample_intervals(datasets: Iterable[TimeSeriesMixin]) -> timedelta:
    """Check if the datasets have the same sample interval.

    Validates that all datasets use identical sampling intervals, which is
    required for safe concatenation and combination operations.

    Args:
        datasets: Sequence of time series datasets to validate.

    Returns:
        The common sample interval shared by all datasets.

    Raises:
        TimeSeriesValidationError: If datasets have different sample intervals.
    """
    sample_intervals = {d.sample_interval for d in datasets}
    if len(sample_intervals) > 1:
        raise TimeSeriesValidationError(
            "Datasets have different sample intervals: " + ", ".join(map(str, sample_intervals))
        )

    return sample_intervals.pop()


def _column_dtype_and_name(
    series: IntoSeries | nw.dtypes.DType,
    column_name: str | None,
) -> tuple[nw.dtypes.DType, str | None]:
    if isinstance(series, nw.dtypes.DType):
        return series, column_name
    narwhals_series = nw.from_native(series, series_only=True)
    name = narwhals_series.name
    return narwhals_series.dtype, name if isinstance(name, str) and name else column_name


def validate_datetime_column(series: IntoSeries | nw.dtypes.DType, column_name: str | None = None) -> None:
    """Validate that a series has a datetime dtype.

    Args:
        series: The series or schema dtype to validate.
        column_name: Name of the column being validated (for error messages).

    Raises:
        InvalidColumnTypeError: If the series is not of datetime type.
    """
    dtype, name = _column_dtype_and_name(series, column_name)
    if not isinstance(dtype, nw.Datetime):
        raise InvalidColumnTypeError(
            str(name),
            expected_type="datetime",
            actual_type=str(dtype),
        )


def validate_timedelta_column(series: IntoSeries | nw.dtypes.DType, column_name: str | None = None) -> None:
    """Validate that a series has a timedelta dtype.

    Args:
        series: The series or schema dtype to validate.
        column_name: Name of the column being validated (for error messages).

    Raises:
        InvalidColumnTypeError: If the series is not of datetime type.
    """
    dtype, name = _column_dtype_and_name(series, column_name)
    if not isinstance(dtype, nw.Duration):
        raise InvalidColumnTypeError(
            str(name),
            expected_type="timedelta",
            actual_type=str(dtype),
        )


__all__ = [
    "validate_datetime_column",
    "validate_disjoint_columns",
    "validate_required_columns",
    "validate_same_columns",
    "validate_same_sample_intervals",
]
