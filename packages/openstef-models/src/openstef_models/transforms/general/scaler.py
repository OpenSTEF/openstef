# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for scaling features in time series data.

This module provides data scaling functionality using various scaling methods
from scikit-learn to normalize and standardize features in time series datasets
for improved machine learning model performance.
"""

from sys import float_info
from typing import Literal, override

import narwhals as nw
from pydantic import Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals, to_native
from openstef_core.exceptions import NotFittedError
from openstef_core.transforms import TimeSeriesTransform
from openstef_models.utils.feature_selection import FeatureSelection

type ScalingMethod = Literal["min-max", "max-abs", "standard", "robust"]


class Scaler(BaseConfig, TimeSeriesTransform):
    """Transform that scales time series data using various scikit-learn scaling methods.

    Available methods include:

        - MinMaxScaler: Scales features based on min/max of training set (between 0 and 1).
        - MaxAbs: Scales features by their maximum absolute value (between -1 and 1).
        - Standard: Standardizes features by removing the mean and scaling to unit variance (0 mean, 1 std).
        - Robust: Scales features using statistics that are robust to outliers: median and IQR.

    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.general import Scaler
        >>>
        >>> # Create sample data
        >>> data = pd.DataFrame({
        ...     'load': [100, 200, 300],
        ...     'temperature': [20, 25, 30]
        ... }, index=pd.date_range('2025-01-01', periods=3, freq='h'))
        >>> dataset = TimeSeriesDataset(data, timedelta(hours=1))
        >>>
        >>> # Initialize and apply transform
        >>> scaler = Scaler(method="standard")
        >>> scaler.fit(dataset)
        >>> transformed_dataset = scaler.transform(dataset)
        >>> abs(float(transformed_dataset.to_native()['load'].mean().round(6)))
        0.0
        >>> # use ddof=0 to get population std (as used by StandardScaler)
        >>> float(transformed_dataset.to_native()['load'].std(ddof=0).round(6))
        1.0
        >>> abs(float(transformed_dataset.to_native()['temperature'].mean().round(6)))
        0.0
        >>> float(transformed_dataset.to_native()['temperature'].std(ddof=0).round(6))
        1.0
    """

    method: ScalingMethod = Field(default="standard", description="Scaling method to use.")
    selection: FeatureSelection = Field(
        default=FeatureSelection.ALL,
        description="Features to scale.",
    )

    _center: dict[str, float] = PrivateAttr(default_factory=dict[str, float])
    _scale: dict[str, float] = PrivateAttr(default_factory=dict[str, float])
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        """Fit the scaler to the input time series data.

        Args:
            data: Time series dataset.
        """
        features = self.selection.resolve(data.feature_names)
        if not features:
            self._is_fitted = True
            return

        expressions: list[nw.Expr] = []
        for index, feature in enumerate(features):
            values = nw.col(feature).fill_nan(None)
            center_name = f"__center_{index}"
            scale_name = f"__scale_{index}"
            match self.method:
                case "min-max":
                    minimum = values.min()
                    expressions.extend([minimum.alias(center_name), (values.max() - minimum).alias(scale_name)])
                case "max-abs":
                    expressions.extend([nw.lit(0.0).alias(center_name), values.abs().max().alias(scale_name)])
                case "standard":
                    expressions.extend([values.mean().alias(center_name), values.std(ddof=0).alias(scale_name)])
                case "robust":
                    median = values.median()
                    expressions.extend(
                        [
                            median.alias(center_name),
                            (
                                values.quantile(0.75, interpolation="linear")
                                - values.quantile(0.25, interpolation="linear")
                            ).alias(scale_name),
                        ]
                    )

        summary = collect_if_lazy(into_narwhals(data.data).select(expressions))
        for index, feature in enumerate(features):
            center_value, scale_value = (
                summary.get_column(f"__{name}_{index}").to_list()[0] for name in ("center", "scale")
            )
            self._center[feature] = float(center_value) if center_value is not None else float("nan")
            scale = float(scale_value) if scale_value is not None else float("nan")
            self._scale[feature] = 1.0 if scale < 10 * float_info.epsilon else scale
        self._is_fitted = True

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        if not self._is_fitted:
            raise NotFittedError(self.__class__.__name__)

        features = self.selection.resolve(data.feature_names)
        if not features:
            return data

        frame = into_narwhals(data.data)
        expressions = [
            ((nw.col(feature) - self._center[feature]) / self._scale[feature]).alias(feature) for feature in features
        ]
        return data.copy_with(data=to_native(frame.with_columns(expressions)), is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return []
