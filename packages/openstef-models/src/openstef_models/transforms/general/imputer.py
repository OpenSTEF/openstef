# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Missing values imputation transform for time series datasets.

This module provides functionality for handling missing values in time series data
through various imputation strategies.
"""

import logging
from datetime import datetime
from typing import Any, Literal, cast, override

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
from pydantic import Field, PrivateAttr, model_validator

# This imputer is still experimental for now:
# default parameters or details of behaviour might change without any deprecation cycle.
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import (
    collect_if_lazy,
    into_narwhals,
    into_narwhals_timeseries,
    to_native_timeseries,
)
from openstef_core.exceptions import NotFittedError
from openstef_core.transforms import TimeSeriesTransform
from openstef_models.utils.feature_selection import FeatureSelection

type ImputationStrategy = Literal["mean", "median", "most_frequent", "constant", "iterative"]
type _TimestampBound = datetime | nw.Expr | None


def _check_for_empty_columns(
    frame: nw.DataFrame[Any] | nw.LazyFrame[Any], columns: list[str], missing_value: float
) -> set[str]:
    """Check for completely empty columns and return their names.

    Args:
        frame: Narwhals frame to check for empty columns.
        columns: Feature columns to validate.
        missing_value: The placeholder for missing values

    Returns:
        Set of column names that are completely empty

    Raises:
        ValueError: If any columns are completely empty
    """
    expressions = []
    for column in columns:
        values = nw.col(column)
        missing = (
            values.is_null() | values.is_nan().fill_null(value=False)
            if np.isnan(missing_value)
            else values == missing_value
        )
        expressions.append(nw.when(missing).then(0).otherwise(1).sum().alias(column))
    summary = collect_if_lazy(frame.select(expressions))
    empty_columns = {
        column for column in columns if summary.get_column(column).to_list()[0] == 0
    }

    if empty_columns:
        msg = (
            f"Cannot impute completely empty columns: {empty_columns}. "
            "Use EmptyFeatureRemover first to remove these columns."
        )
        raise ValueError(msg)

    return empty_columns


def _to_float_matrix(frame: nw.DataFrame[Any] | nw.LazyFrame[Any]) -> np.ndarray:
    native = collect_if_lazy(frame).to_native()
    if isinstance(native, pd.DataFrame):
        return native.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(native.to_numpy(), dtype=np.float64)


class Imputer(BaseConfig, TimeSeriesTransform):
    """Transform that imputes missing values in specified columns of time series data.

    This transform applies imputation strategies to handle missing values in the dataset.
    It focuses solely on missing value imputation and avoids filling future values by
    preserving trailing NaNs after the last valid value in each column.

    The transform works by:

    1. Validating that selected columns are not completely empty
    2. Applying imputation to the specified columns
    3. Restoring trailing NaNs to preserve time series integrity

    Imputation Strategies:

        - Simple strategies (mean, median, most_frequent, constant): Use statistics
          computed during fit()
        - Iterative strategy: Multivariate imputation (default: BayesianRidge()).
          Leverages relations between features but can be slower and needs parameter tuning.

    Note: If you have completely empty columns, use EmptyFeatureRemover first
    to remove them before applying imputation.

    Example:
        >>> from datetime import timedelta
        >>> import numpy as np
        >>> import pandas as pd
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.general import (
        ...     Imputer,
        ... )
        >>> data = pd.DataFrame(
        ...     {
        ...         "radiation": [100, np.nan, 110, np.nan],
        ...         "temperature": [20, np.nan, 24, 21],
        ...         "wind_speed": [5, 6, np.nan, np.nan]
        ...     },
        ...     index=pd.date_range("2025-01-01", periods=4, freq="1h"),
        ... )
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>> # Apply imputation to all columns (default behavior)
        >>> transform_all = Imputer(imputation_strategy="mean")
        >>> transform_all.fit(dataset)
        >>> result_all = transform_all.transform(dataset)
        >>> # Apply imputation only to specific columns
        >>> from openstef_models.utils.feature_selection import FeatureSelection
        >>> transform_selective = Imputer(
        ...     imputation_strategy="mean",
        ...     selection=FeatureSelection(include={"temperature", "wind_speed"})
        ... )
        >>> transform_selective.fit(dataset)
        >>> result_selective = transform_selective.transform(dataset)
        >>> result_selective.to_native()["temperature"].isna().sum() == 0  # Temperature NaNs filled
        np.True_
        >>> result_selective.to_native()["radiation"].isna().sum() == 2  # Radiation NaNs preserved
        np.True_
        >>> # Use iterative imputation with custom estimator
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> transform_iterative = Imputer(
        ...     imputation_strategy="iterative",
        ...     selection=FeatureSelection(include={"temperature", "radiation"}),
        ...     impute_estimator=RandomForestRegressor(
        ...         n_estimators=2,  # not many trees for test speed
        ...         max_depth=3,  # shallow tree for test speed
        ...         bootstrap=True,
        ...         n_jobs=1,
        ...         random_state=0,
        ...     ),
        ...     max_iterations=20,
        ...     tolerance=0.1
        ... )
        >>> transform_iterative.fit(dataset)
        >>> result_iterative = transform_iterative.transform(dataset)
        >>> result_iterative.to_native()["temperature"].isna().sum() == 0  # Temperature NaNs filled
        np.True_
        >>> np.isnan(result_iterative.to_native()["radiation"].iloc[1])  # Radiation first NaN replaced
        np.False_
        >>> np.isnan(result_iterative.to_native()["radiation"].iloc[3]) # Check if trailing NaN is preserved
        np.True_
        >>> result_iterative.to_native()["wind_speed"].isna().sum() == 2  # Wind speed NaNs preserved
        np.True_
    """

    imputation_strategy: ImputationStrategy = Field(
        ...,
        description="The strategy to use for imputation",
    )
    missing_value: float = Field(
        default=np.nan,
        description="The placeholder for missing values that should be imputed",
    )
    fill_value: float | str | None = Field(
        default=None,
        description="Value to use when imputation_strategy is CONSTANT",
    )
    impute_estimator: Any = Field(
        default_factory=BayesianRidge,
        description="Estimator to use for IterativeImputer. Defaults to BayesianRidge.",
    )
    initial_strategy: Literal["mean", "median", "most_frequent", "constant"] = Field(
        default="mean",
        description="Initial imputation strategy for IterativeImputer",
    )
    tolerance: float = Field(
        default=1e-3,
        description="Threshold for differences between consecutive iterations for IterativeImputer convergence",
    )
    max_iterations: int = Field(
        default=40,
        description="Maximum iterations for IterativeImputer",
    )
    selection: FeatureSelection = Field(
        default=FeatureSelection.ALL,
        description=(
            "Features to impute. If strategy is 'iterative', these features are also used as predictors for imputation."
        ),
    )
    fill_future_values: FeatureSelection = Field(
        default=FeatureSelection.NONE,
        description=(
            "Features for which to fill future missing values. "
            "This transform does not fill future missing values by default to preserve time series integrity."
        ),
    )

    _imputer: IterativeImputer | None = PrivateAttr(default=None)
    _imputation_values: dict[str, float | int | str] = PrivateAttr(default_factory=dict[str, float | int | str])
    _is_fitted: bool = PrivateAttr(default=False)
    _logger: logging.Logger = PrivateAttr(default=logging.getLogger(__name__))

    @model_validator(mode="after")
    def validate_fill_value_with_strategy(self) -> "Imputer":
        """Validate that fill_value is provided when strategy is CONSTANT.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If imputation_strategy is CONSTANT but fill_value is None.
        """
        if self.imputation_strategy == "constant" and self.fill_value is None:
            raise ValueError("fill_value must be provided when imputation_strategy is CONSTANT")
        return self

    @override
    def model_post_init(self, context: Any) -> None:
        if self.imputation_strategy == "iterative":
            self._imputer = IterativeImputer(
                random_state=0,
                estimator=self.impute_estimator,
                initial_strategy=self.initial_strategy,
                max_iter=self.max_iterations,
                tol=self.tolerance,
            )

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        features = self.selection.resolve(data.feature_names)
        if not features:
            self._is_fitted = True
            return

        frame = into_narwhals(data.data)
        _check_for_empty_columns(frame, features, self.missing_value)

        if self.imputation_strategy == "iterative":
            if self._imputer is None:
                raise RuntimeError("Iterative imputer is not initialized.")
            self._imputer.fit(_to_float_matrix(frame.select(features)))
        elif self.imputation_strategy in {"mean", "median"}:
            aggregates = []
            for feature in features:
                values = nw.col(feature)
                valid_values = values.fill_nan(None)
                if not np.isnan(self.missing_value):
                    valid_values = nw.when(values == self.missing_value).then(float("nan")).otherwise(values)
                valid_values = valid_values.fill_nan(None)
                aggregate = valid_values.mean() if self.imputation_strategy == "mean" else valid_values.median()
                aggregates.append(aggregate.alias(feature))

            summary = collect_if_lazy(frame.select(aggregates))
            self._imputation_values.update(
                {
                    feature: cast(float | int | str, summary.get_column(feature).to_list()[0])
                    for feature in features
                }
            )
        elif self.imputation_strategy == "constant":
            self._imputation_values.update(
                {feature: cast(float | int | str, self.fill_value) for feature in features}
            )
        else:
            for feature in features:
                missing = self._missing_expression(feature)
                frequencies = (
                    frame.filter(~missing)
                    .group_by(feature)
                    .agg(nw.len().alias("frequency"))
                    .sort(by=["frequency", feature], descending=[True, False])
                    .head(1)
                )
                imputation_value = collect_if_lazy(frequencies).get_column(feature).to_list()[0]
                self._imputation_values[feature] = cast(float | int | str, imputation_value)
        self._is_fitted = True

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        if not self._is_fitted:
            raise NotFittedError(self.__class__.__name__)

        features = self.selection.resolve(data.feature_names)
        if not features:
            return data

        # Warn if using iterative imputation with only one feature
        if self.imputation_strategy == "iterative" and len(features) < 2:  # noqa: PLR2004
            self._logger.warning(
                "Iterative imputer with only one feature will fall back to initial_strategy. "
                "Using '%s' for imputation.",
                self.initial_strategy,
            )

        frame, index_column = into_narwhals_timeseries(data.data)
        fill_future_features = self.fill_future_values.resolve(features)
        no_fill_future_features = set(features) - set(fill_future_features)

        if self.imputation_strategy == "iterative":
            transformed = self._transform_iterative(frame, features, no_fill_future_features)
        else:
            transformed = self._transform_simple(frame, index_column, features, no_fill_future_features)

        native_data = to_native_timeseries(data.data, transformed, index_column)
        return data.copy_with(data=native_data, is_sorted=True)

    def _transform_iterative(
        self,
        frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
        features: list[str],
        no_fill_future_features: set[str],
    ) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
        if self._imputer is None:
            raise RuntimeError("Iterative imputer is not initialized.")

        data_subset = _to_float_matrix(frame.select(features))
        data_transformed = self._imputer.transform(data_subset)
        for index, feature in enumerate(features):
            if feature in no_fill_future_features:
                missing = (
                    np.isnan(data_subset[:, index])
                    if np.isnan(self.missing_value)
                    else data_subset[:, index] == self.missing_value
                )
                valid_rows = np.flatnonzero(~missing)
                first_trailing_row = valid_rows[-1] + 1 if valid_rows.size else 1
                data_transformed[first_trailing_row:, index] = np.nan
        return frame.with_columns(
            [
                nw.new_series(feature, data_transformed[:, index], backend=frame.implementation)
                for index, feature in enumerate(features)
            ]
        )

    def _transform_simple(
        self,
        frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
        index_column: str,
        features: list[str],
        no_fill_future_features: set[str],
    ) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
        if isinstance(frame, nw.DataFrame) and frame.implementation is nw.Implementation.POLARS:
            native_frame = cast(pl.DataFrame, frame.to_native())
            transformed = self._transform_polars_simple(
                native_frame,
                index_column,
                features,
                no_fill_future_features,
            )
            return cast(nw.DataFrame[Any], nw.from_native(transformed, eager_only=True))

        first_timestamp, last_valid_timestamps = self._simple_no_fill_future_bounds(
            frame, index_column, no_fill_future_features
        )
        expressions = [
            self._simple_feature_expression(
                frame,
                index_column,
                feature,
                no_fill_future_features,
                first_timestamp,
                last_valid_timestamps,
            )
            for feature in features
        ]
        return frame.with_columns(expressions)

    def _simple_no_fill_future_bounds(
        self,
        frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
        index_column: str,
        features: set[str],
    ) -> tuple[_TimestampBound, dict[str, _TimestampBound]]:
        if not features:
            return None, {}
        if frame.implementation is not nw.Implementation.POLARS:
            return self._collect_no_fill_future_bounds(frame, index_column, features)

        first_timestamp = nw.col(index_column).min()
        last_valid_timestamps: dict[str, _TimestampBound] = {}
        for feature in features:
            last_valid_timestamps[feature] = nw.coalesce(
                nw.when(~self._missing_expression(feature)).then(nw.col(index_column)).max(), first_timestamp
            )

        return first_timestamp, last_valid_timestamps

    def _simple_feature_expression(
        self,
        frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
        index_column: str,
        feature: str,
        no_fill_future_features: set[str],
        first_timestamp: _TimestampBound,
        last_valid_timestamps: dict[str, _TimestampBound],
    ) -> nw.Expr:
        values = nw.col(feature)
        missing = self._missing_expression(feature)
        imputed = nw.when(missing).then(nw.lit(self._imputation_values[feature])).otherwise(values)
        if feature not in no_fill_future_features:
            return imputed.alias(feature)

        last_valid = last_valid_timestamps[feature]
        if frame.implementation is nw.Implementation.POLARS or last_valid is not None:
            cutoff = last_valid
        else:
            cutoff = first_timestamp
        if cutoff is None:
            return imputed.alias(feature)
        return nw.when(nw.col(index_column) <= cutoff).then(imputed).otherwise(None).alias(feature)

    def _transform_polars_simple(
        self,
        frame: pl.DataFrame,
        index_column: str,
        features: list[str],
        no_fill_future_features: set[str],
    ) -> pl.DataFrame:
        last_valid_timestamps: dict[str, pl.Expr] = {}
        if no_fill_future_features:
            first_timestamp = pl.col(index_column).min()
            for feature in no_fill_future_features:
                missing = self._polars_missing_expression(feature)
                last_valid_timestamps[feature] = pl.coalesce(
                    [pl.when(~missing).then(pl.col(index_column)).max(), first_timestamp]
                )

        expressions: list[pl.Expr] = []
        for feature in features:
            values = pl.col(feature)
            missing = self._polars_missing_expression(feature)
            imputed = pl.when(missing).then(pl.lit(self._imputation_values[feature])).otherwise(values)
            if feature in no_fill_future_features:
                imputed = (
                    pl.when(pl.col(index_column) <= last_valid_timestamps[feature])
                    .then(imputed)
                    .otherwise(None)
                )
            expressions.append(imputed.alias(feature))
        return frame.with_columns(expressions)

    def _polars_missing_expression(self, feature: str) -> pl.Expr:
        values = pl.col(feature)
        if np.isnan(self.missing_value):
            return values.is_null() | values.is_nan().fill_null(value=False)
        return values.is_null() | (values == self.missing_value)

    def _missing_expression(self, feature: str) -> nw.Expr:
        values = nw.col(feature)
        if np.isnan(self.missing_value):
            return values.is_null() | values.is_nan().fill_null(value=False)
        return values.is_null() | (values == self.missing_value)

    def _collect_no_fill_future_bounds(
        self,
        frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
        index_column: str,
        features: set[str],
    ) -> tuple[_TimestampBound, dict[str, _TimestampBound]]:
        if not features:
            return None, {}

        first_timestamp_alias = "__openstef_imputer_first_timestamp__"
        while first_timestamp_alias in features or first_timestamp_alias == index_column:
            first_timestamp_alias += "_"
        expressions = [nw.col(index_column).min().alias(first_timestamp_alias)]
        expressions.extend(
            [
                nw.when(~self._missing_expression(feature))
                .then(nw.col(index_column))
                .max()
                .alias(feature)
                for feature in features
            ]
        )
        summary = collect_if_lazy(frame.select(expressions))
        first_timestamp = cast(_TimestampBound, summary.get_column(first_timestamp_alias).to_list()[0])
        last_valid_timestamps = {
            feature: cast(_TimestampBound, summary.get_column(feature).to_list()[0]) for feature in features
        }
        return first_timestamp, last_valid_timestamps

    @override
    def features_added(self) -> list[str]:
        return []
