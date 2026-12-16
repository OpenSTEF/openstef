# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform that adds holiday features to time series data.

This module provides functionality to compute holiday features based on the
datetime index of time series datasets. It uses the `holidays` library to identify
public holidays for a specified country and adds binary features indicating
whether a date is a holiday or a specific holiday.
"""

import re
import unicodedata
from datetime import UTC, datetime
from functools import lru_cache
from typing import override

import holidays
import narwhals as nw
import pandas as pd
from pydantic import Field
from pydantic_extra_types.country import CountryAlpha2

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals_timeseries, to_native_timeseries
from openstef_core.transforms import TimeSeriesTransform

_DEFAULT_RESERVED_DATETIME_FEATURES: frozenset[str] = frozenset({"sunday", "week_day", "weekend_day"})


class HolidayFeatureAdder(BaseConfig, TimeSeriesTransform):
    """Transform that adds holiday features to time series data.

    Computes features that indicate whether a date is a holiday
    based on the specified country and categories.

    The features added are:

        - is_holiday: 1 if the day is a public holiday, 0 otherwise.
        - is_{holiday_name}: 1 if the day is a specific holiday, 0 otherwise.

    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.time_domain import (
        ...     HolidayFeatureAdder
        ... )
        >>>
        >>> # Create sample dataset
        >>> data = pd.DataFrame({
        ...     'load': [100] * 5
        ... }, index=pd.date_range('2025-12-24', periods=5, freq='D'))
        >>> dataset = TimeSeriesDataset(data, sample_interval=timedelta(days=1))
        >>> transform = HolidayFeatureAdder(country_code='NL')
        >>> transformed_data = transform.transform(dataset).data
        >>> transformed_data["is_holiday"].tolist()
        [0, 1, 1, 0, 0]
        >>> transformed_data["is_christmas_day"].tolist()
        [0, 1, 0, 0, 0]
        >>> transformed_data["is_second_day_of_christmas"].tolist()
        [0, 0, 1, 0, 0]
    """

    country_code: CountryAlpha2 = Field(description="Country code for holiday calculation.")
    reserved_datetime_features: frozenset[str] = Field(
        default=_DEFAULT_RESERVED_DATETIME_FEATURES,
        description="Holiday names (after sanitization) that collide with other features and must be excluded.",
    )

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        """Transform the dataset by adding holiday features.

        Args:
            data: Input time series dataset.

        Returns:
            Transformed dataset with holiday features added.
        """
        frame, index_column = into_narwhals_timeseries(data.data)
        year_bounds = collect_if_lazy(
            frame.select(
                nw.col(index_column).dt.year().min().alias("first_year"),
                nw.col(index_column).dt.year().max().alias("last_year"),
            )
        )
        first_year, last_year = (year_bounds.get_column(name).to_list()[0] for name in ("first_year", "last_year"))
        years = range(first_year, last_year + 1) if first_year is not None and last_year is not None else []
        holiday_names = get_holiday_names(
            country_code=self.country_code, reserved_features=self.reserved_datetime_features
        )
        country_holidays = holidays.country_holidays(
            country=str(self.country_code), categories=["public"], years=years, language="en_US"
        )
        allowed_names = set(holiday_names)
        dates_by_name: dict[str, list[int]] = {}
        for holiday_date, holiday_name in country_holidays.items():
            name = sanitize_holiday_name(holiday_name)
            if name in allowed_names:
                dates_by_name.setdefault(name, []).append(holiday_date.year * 10_000 + holiday_date.month * 100 + holiday_date.day)

        timestamp = nw.col(index_column)
        date_expression = (
            timestamp.dt.year().cast(nw.Int64) * 10_000
            + timestamp.dt.month().cast(nw.Int64) * 100
            + timestamp.dt.day().cast(nw.Int64)
        )
        holiday_dates = [holiday_date.year * 10_000 + holiday_date.month * 100 + holiday_date.day for holiday_date in country_holidays]
        features = [
            date_expression.is_in(holiday_dates).cast(nw.Int64).alias("is_holiday"),
            *[
                date_expression.is_in(dates_by_name.get(name, [])).cast(nw.Int64).alias(f"is_{name}")
                for name in holiday_names
            ],
        ]
        transformed = frame.with_columns(features)
        native_data = to_native_timeseries(data.data, transformed, index_column)
        return data.copy_with(data=native_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return [
            "is_holiday",
            *[f"is_{name}" for name in get_holiday_names(self.country_code, self.reserved_datetime_features)],
        ]


def sanitize_holiday_name(holiday_name: str) -> str:
    """Convert holiday name to a valid Python identifier for feature names.

    Args:
        holiday_name: Original holiday name from holidays library.

    Returns:
        Sanitized feature name (lowercase, underscores, no special chars).
    """
    # Normalize Unicode and convert to ASCII
    normalized = unicodedata.normalize("NFKD", holiday_name)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    # Replace non-alphanumeric with underscores and clean up
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", ascii_text.lower())).strip("_")


@lru_cache(maxsize=5)
def get_holiday_names(
    country_code: CountryAlpha2, reserved_features: frozenset[str] = _DEFAULT_RESERVED_DATETIME_FEATURES
) -> list[str]:
    """Get list of original holiday names for the country.

    Returns:
        List of unique holiday names in their original form.
    """
    # Years used to fetch holiday names. If new holidays are added later, this needs to be updated.
    current_year = datetime.now(tz=UTC).year
    reference_years = range(current_year - 5, current_year + 1)

    country_holidays = holidays.country_holidays(
        country=str(country_code), categories=["public"], years=reference_years, language="en_US"
    )
    return sorted(
        [
            sanitize_holiday_name(holiday_name)
            for holiday_name in set(country_holidays.values())
            if sanitize_holiday_name(holiday_name) and sanitize_holiday_name(holiday_name) not in reserved_features
        ]
    )


def get_holidays(
    index: pd.DatetimeIndex,
    country: CountryAlpha2,
    reserved_features: frozenset[str] = _DEFAULT_RESERVED_DATETIME_FEATURES,
) -> pd.DataFrame:
    """Get holidays for the dataset's date range as a cleaned DataFrame.

    Args:
        index: DatetimeIndex of the dataset.
        country: Country code for holiday calculation.
        reserved_features: Holiday names to exclude from results.

    Returns:
        DataFrame with columns: date, holiday_name, sanitized_name.
        Empty DataFrame if no holidays found.
        Sanitized names are pre-cleaned (no empty strings, duplicates handled).
    """
    years = range(int(index.year.min()), int(index.year.max()) + 1)
    country_holidays = holidays.country_holidays(str(country), categories=["public"], years=years, language="en_US")
    all_country_holiday_names = get_holiday_names(country, reserved_features)

    if not country_holidays:
        return pd.DataFrame(columns=["date", "holiday_name", "sanitized_name"])

    return pd.DataFrame(
        data=[
            {
                "date": holiday_date,
                "holiday_name": holiday_name,
                "sanitized_name": sanitize_holiday_name(holiday_name),
            }
            for holiday_date, holiday_name in country_holidays.items()
            if sanitize_holiday_name(holiday_name) in all_country_holiday_names
        ]
    )
