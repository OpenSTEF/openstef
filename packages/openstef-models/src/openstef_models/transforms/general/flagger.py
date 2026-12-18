# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <short.term.energy.forecasts@alliander.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Transform for flagging feature values inside or outside observed training ranges.

This module provides functionality to clip feature values to their observed
minimum and maximum ranges during training. It is useful to flag data drift and
can be used to inform forecast combiners which models might perform better.
"""

from typing import override

import narwhals as nw
from pydantic import Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals_timeseries, to_native_timeseries
from openstef_core.exceptions import NotFittedError
from openstef_core.transforms import TimeSeriesTransform
from openstef_models.utils.feature_selection import FeatureSelection


class Flagger(BaseConfig, TimeSeriesTransform):
    """Transform that flags specified features to their observed min and max values.

    This transform flags the peaks for the metalearner to know when to expect outliers and
    extrapolate from its training set.


    Example:
        >>> import pandas as pd
        >>> from datetime import timedelta
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> from openstef_models.transforms.general import Flagger
        >>> from openstef_models.utils.feature_selection import FeatureSelection
        >>> # Create sample training dataset
        >>> training_data = pd.DataFrame({
        ...     'load': [100, 90, 110],
        ...     'temperature': [19, 20, 21]
        ... }, index=pd.date_range('2025-01-01', periods=3, freq='1h'))
        >>> training_dataset = TimeSeriesDataset(training_data, timedelta(hours=1))
        >>> test_data = pd.DataFrame({
        ...     'load': [90, 140, 100],
        ...     'temperature': [18, 20, 22]
        ... }, index=pd.date_range('2025-01-06', periods=3,
        ... freq='1h'))
        >>> test_dataset = TimeSeriesDataset(test_data, timedelta(hours=1))
        >>> # Initialize and apply transform
        >>> flagger = Flagger(selection=FeatureSelection(include=['load', 'temperature']))
        >>> flagger.fit(training_dataset)
        >>> transformed_dataset = flagger.transform(test_dataset)
        >>> transformed_dataset.to_native()['load'].tolist()
        [0, 0, 1]
        >>> transformed_dataset.to_native()['temperature'].tolist()
        [0, 1, 0]

    """

    selection: FeatureSelection = Field(default=FeatureSelection.ALL, description="Features to flag.")

    _feature_mins: dict[str, float] = PrivateAttr(default_factory=dict)
    _feature_maxs: dict[str, float] = PrivateAttr(default_factory=dict)
    _is_fitted: bool = PrivateAttr(default=False)

    @property
    @override
    def is_fitted(self) -> bool:
        return self._is_fitted

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        features = self.selection.resolve(data.feature_names)
        frame = data.data
        aliases = [(f"min_{index}", f"max_{index}") for index in range(len(features))]
        aggregates = [
            expression
            for index, feature in enumerate(features)
            for expression in (
                nw.col(feature).min().alias(aliases[index][0]),
                nw.col(feature).max().alias(aliases[index][1]),
            )
        ]
        summary = collect_if_lazy(frame.select(aggregates))
        self._feature_mins = {
            feature: float(summary.get_column(aliases[index][0]).to_list()[0])
            for index, feature in enumerate(features)
        }
        self._feature_maxs = {
            feature: float(summary.get_column(aliases[index][1]).to_list()[0])
            for index, feature in enumerate(features)
        }
        self._is_fitted = True

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        if not self._is_fitted:
            raise NotFittedError(self.__class__.__name__)

        features = self.selection.resolve(data.feature_names)
        frame, index_column = into_narwhals_timeseries(data.data)
        expressions = []
        for feature in features:
            if feature not in self._feature_mins:
                expressions.append(nw.lit(1).alias(feature))
                continue
            values = nw.col(feature)
            outside = (values <= self._feature_mins[feature]) | (values >= self._feature_maxs[feature])
            expressions.append((~outside).cast(nw.Int64).alias(feature))
        transformed = frame.with_columns(expressions).select([index_column, *features])
        native_data = to_native_timeseries(data.data, transformed, index_column)
        return data._copy_with_data(native_data)  # noqa: SLF001 - preserve dataset metadata

    @override
    def features_added(self) -> list[str]:
        return []
