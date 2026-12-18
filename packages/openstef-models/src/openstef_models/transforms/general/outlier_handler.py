# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for handling out-of-range feature values.

This module provides functionality to learn feature value bounds during training
and handle out-of-range values during inference, either by clipping them to the
learned bounds or replacing them with NaN.
"""

from typing import Literal, override

import narwhals as nw
from pydantic import Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals, to_native
from openstef_core.exceptions import NotFittedError
from openstef_core.transforms import TimeSeriesTransform
from openstef_models.utils.feature_selection import FeatureSelection

type ClipMode = Literal["minmax", "standard"]
type OutlierAction = Literal["clip", "nan"]

OUTLIER_NAN_MASK_PREFIX = "__outlier_nan_"


class OutlierHandler(BaseConfig, TimeSeriesTransform):
    """Transform that handles out-of-range values for selected features.

    During fitting, this transform learns feature bounds from the training data.
    During transformation, values outside those bounds are either:

    - clipped to the learned bounds, or
    - replaced with NaN

    The bound definition depends on the selected mode:

    - ``minmax``: uses the observed minimum and maximum values
    - ``standard``: uses ``mean ± n_std * std``

    Examples:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.general.outlier_handler import OutlierHandler
        >>> from openstef_models.utils.feature_selection import FeatureSelection
        >>>
        >>> training_data = pd.DataFrame({
        ...     "load": [100, 120, 110, 130, 125],
        ...     "temperature": [20, 22, 21, 23, 24],
        ... }, index=pd.date_range("2025-01-01", periods=5, freq="1h"))
        >>> training_dataset = TimeSeriesDataset(training_data, timedelta(hours=1))
        >>>
        >>> test_data = pd.DataFrame({
        ...     "load": [90, 140, 115],
        ...     "temperature": [19, 25, 22],
        ... }, index=pd.date_range("2025-01-06", periods=3, freq="1h"))
        >>> test_dataset = TimeSeriesDataset(test_data, timedelta(hours=1))
        >>>
        >>> # Default behavior: clip outliers
        >>> handler = OutlierHandler(
        ...     selection=FeatureSelection(include=["load", "temperature"]),
        ...     mode="minmax",
        ... )
        >>> handler.fit(training_dataset)
        >>> transformed_dataset = handler.transform(test_dataset)
        >>> transformed_dataset.to_native()["load"].tolist()
        [100, 130, 115]
        >>> transformed_dataset.to_native()["temperature"].tolist()
        [20, 24, 22]
        >>>
        >>> # Optional behavior: replace outliers with NaN
        >>> handler_nan = OutlierHandler(
        ...     selection=FeatureSelection(include=["load", "temperature"]),
        ...     mode="minmax",
        ...     outlier_action="nan",
        ... )
        >>> handler_nan.fit(training_dataset)
        >>> transformed_nan_dataset = handler_nan.transform(test_dataset)
        >>> transformed_nan_dataset.to_native()["load"].tolist()
        [nan, nan, 115.0]
        >>> transformed_nan_dataset.to_native()["temperature"].tolist()
        [nan, nan, 22.0]
    """

    selection: FeatureSelection = Field(default=FeatureSelection.ALL, description="Features to handle.")
    mode: ClipMode = Field(
        default="minmax",
        description="Boundary mode: 'minmax' uses observed min/max, 'standard' uses mean ± n_std * std.",
    )
    outlier_action: OutlierAction = Field(
        default="clip",
        description=(
            "How to handle out-of-range values: 'clip' clips the values to bounds, 'nan' replaces them with NaN."
        ),
    )
    n_std: float = Field(
        default=2.0,
        gt=0.0,
        description="Number of standard deviations to use when mode='standard'.",
    )

    _feature_mins: dict[str, float] = PrivateAttr(default_factory=dict)
    _feature_maxs: dict[str, float] = PrivateAttr(default_factory=dict)
    _feature_means: dict[str, float] = PrivateAttr(default_factory=dict)
    _feature_stds: dict[str, float] = PrivateAttr(default_factory=dict)
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        features = self.selection.resolve(data.feature_names)
        frame = into_narwhals(data.data)
        expressions: list[nw.Expr] = []
        for index, feature in enumerate(features):
            values = nw.col(feature).filter(~nw.col(feature).is_nan().fill_null(False))
            if self.mode == "minmax":
                expressions.extend(
                    [values.min().alias(f"stat_{index}_min"), values.max().alias(f"stat_{index}_max")]
                )
            else:
                expressions.extend(
                    [values.mean().alias(f"stat_{index}_mean"), values.std(ddof=1).alias(f"stat_{index}_std")]
                )

        stats = collect_if_lazy(frame.select(expressions)) if expressions else None
        if stats is not None:
            for index, feature in enumerate(features):
                if self.mode == "minmax":
                    minimum, maximum = (
                        stats.get_column(f"stat_{index}_{suffix}").to_list()[0] for suffix in ("min", "max")
                    )
                    self._feature_mins[feature] = float(minimum) if minimum is not None else float("nan")
                    self._feature_maxs[feature] = float(maximum) if maximum is not None else float("nan")
                else:
                    mean, standard_deviation = (
                        stats.get_column(f"stat_{index}_{suffix}").to_list()[0] for suffix in ("mean", "std")
                    )
                    self._feature_means[feature] = float(mean) if mean is not None else float("nan")
                    self._feature_stds[feature] = (
                        float(standard_deviation) if standard_deviation is not None else float("nan")
                    )

        self._is_fitted = True

    def _get_bounds(self, features: list[str]) -> tuple[dict[str, float], dict[str, float]]:
        if self.mode == "minmax":
            lower_bound = {feature: self._feature_mins.get(feature, float("nan")) for feature in features}
            upper_bound = {feature: self._feature_maxs.get(feature, float("nan")) for feature in features}
        else:  # mode == "standard"
            lower_bound = {
                feature: self._feature_means.get(feature, float("nan"))
                - self.n_std * self._feature_stds.get(feature, float("nan"))
                for feature in features
            }
            upper_bound = {
                feature: self._feature_means.get(feature, float("nan"))
                + self.n_std * self._feature_stds.get(feature, float("nan"))
                for feature in features
            }

        return lower_bound, upper_bound

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        if not self._is_fitted:
            raise NotFittedError(self.__class__.__name__)

        features = self.selection.resolve(data.feature_names)
        lower_bound, upper_bound = self._get_bounds(features)
        frame = into_narwhals(data.data)
        expressions: list[nw.Expr] = []
        outlier_expressions: dict[str, nw.Expr] = {}

        for feature in features:
            column = nw.col(feature)
            is_outlier = ((column < lower_bound[feature]) | (column > upper_bound[feature])).fill_null(False)
            is_outlier = is_outlier & ~column.is_nan().fill_null(False)
            if self.outlier_action == "clip":
                expressions.append(column.clip(lower_bound[feature], upper_bound[feature]).alias(feature))
            else:
                expressions.append(nw.when(is_outlier).then(float("nan")).otherwise(column).alias(feature))
                outlier_expressions[feature] = is_outlier

        if outlier_expressions:
            mask_summaries = collect_if_lazy(
                frame.select(
                    *(
                        expression.any().alias(f"has_outlier_{index}")
                        for index, expression in enumerate(outlier_expressions.values())
                    )
                )
            )
            for index, (feature, expression) in enumerate(outlier_expressions.items()):
                if mask_summaries.get_column(f"has_outlier_{index}").to_list()[0]:
                    expressions.append(expression.alias(f"{OUTLIER_NAN_MASK_PREFIX}{feature}__"))

        transformed_data = to_native(frame.with_columns(expressions)) if expressions else data.data

        return data.copy_with(data=transformed_data, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return []
