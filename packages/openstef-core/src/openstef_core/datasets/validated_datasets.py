# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Validated dataset classes for time series forecasting.

Specialized dataset classes with domain-specific validation for different stages
of the forecasting pipeline. These datasets inherit from TimeSeriesDataset and add
validation to catch data quality issues early.
"""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Self, cast, override

import narwhals as nw
import numpy as np
from narwhals.typing import IntoSeries

from openstef_core.datasets.dataframe import (
    DataFrameType,
    FrameInputType,
    collect_if_lazy,
    frame_columns,
    into_narwhals,
    into_narwhals_timeseries,
)
from openstef_core.datasets.timeseries_dataset import TimeSeriesDataset
from openstef_core.datasets.validation import validate_required_columns
from openstef_core.exceptions import MissingColumnsError
from openstef_core.types import EnergyComponentType, LeadTime, Quantile

ENSEMBLE_COLUMN_SEP: str = "__"


def _series_from_frame(frame: nw.DataFrame | nw.LazyFrame, column: str) -> nw.Series[IntoSeries]:
    values = collect_if_lazy(frame.select(nw.col(column)))
    return values.get_column(column)


def _indexed_series_frame(
    series: IntoSeries | nw.Series[IntoSeries],
    column: str,
    like: nw.DataFrame | nw.LazyFrame,
    timestamps: nw.Series[IntoSeries],
) -> nw.DataFrame | nw.LazyFrame:
    values = nw.from_native(series).to_list()
    timestamp_values = timestamps.to_list()
    if len(values) != len(timestamp_values):
        raise ValueError(f"'{column}' must have the same number of values as the timestamp series.")
    frame = nw.from_dict(
        {"timestamp": timestamp_values, column: values},
        backend=like.implementation,
    )
    return frame.lazy() if isinstance(like, nw.LazyFrame) else frame


def _full_join_on_timestamp(
    left: nw.DataFrame | nw.LazyFrame, right: nw.DataFrame | nw.LazyFrame
) -> nw.DataFrame | nw.LazyFrame:
    joined = left.join(right, on="timestamp", how="full")
    if "timestamp_right" not in frame_columns(joined):
        return joined
    return joined.with_columns(nw.coalesce(nw.col("timestamp"), nw.col("timestamp_right")).alias("timestamp")).drop(
        "timestamp_right"
    )


class ForecastInputDataset(TimeSeriesDataset):
    """Time series dataset for forecasting with validated target column.

    Used for training and prediction data where a specific target column
    must exist. The target column represents the value being forecasted.

    Invariants:
        - Target column must exist in the dataset
        - Inherits all TimeSeriesDataset guarantees (sorted timestamps, consistent intervals)

    Attrs:
        target_column: Name of the target column to forecast.
        sample_weight_column: Name of the column containing sample weights.
        forecast_start: Optional timestamp indicating when the forecast period starts.

    Example:
        >>> import narwhals as nw
        >>> from datetime import datetime
        >>> from datetime import timedelta
        >>> data = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1), datetime(2025, 1, 1, 1), datetime(2025, 1, 1, 2)],
        ...     'load': [100, 120, 110],
        ...     'temperature': [20, 22, 21],
        ...     'weights': [1.0, 0.5, 1.0],
        ... }, backend='polars')
        >>> dataset = ForecastInputDataset(
        ...     data=data,
        ...     sample_interval=timedelta(hours=1),
        ...     target_column='load',
        ...     sample_weight_column='weights',
        ... )
        >>> dataset.target_column
        'load'
        >>> dataset.sample_weight_column
        'weights'
        >>> len(dataset.target_series)
        3
        >>> len(dataset.sample_weight_series)
        3

    See Also:
        TimeSeriesDataset: Base class for time series datasets.
        ForecastDataset: For storing probabilistic forecast results.
        TimeSeriesEnergyComponentDataset: For energy component analysis.
    """

    target_column: str
    sample_weight_column: str

    _forecast_start: datetime | None

    @override
    def __init__(
        self,
        data: FrameInputType,
        sample_interval: timedelta = timedelta(minutes=15),
        forecast_start: datetime | None = None,
        *,
        horizon_column: str = "horizon",
        available_at_column: str = "available_at",
        is_sorted: bool = False,
        check_frequency: bool = False,
        sample_weight_column: str = "sample_weight",
        target_column: str = "load",
    ) -> None:
        self.target_column = target_column
        self.sample_weight_column = sample_weight_column
        self._forecast_start = forecast_start

        validate_required_columns(data, required_columns=[self.target_column])

        super().__init__(
            data=data,
            sample_interval=sample_interval,
            horizon_column=horizon_column,
            available_at_column=available_at_column,
            is_sorted=is_sorted,
            check_frequency=check_frequency,
        )
        self._internal_columns.add(self.sample_weight_column)
        columns = frame_columns(into_narwhals(self.data))
        self._feature_names = [col for col in columns if col not in self._internal_columns]

    @property
    def forecast_start(self) -> datetime:
        """Get the forecast start timestamp.

        Returns:
            Datetime indicating when the forecast period starts.
        """
        if self._forecast_start is not None:
            return self._forecast_start
        timestamp = collect_if_lazy(into_narwhals(self.data).select(nw.col(self.index_name).min()))
        return cast(datetime, timestamp.get_column(self.index_name).to_list()[0])

    @property
    def target_series(self) -> nw.Series[IntoSeries]:
        """Extract target values as a Narwhals Series.

        Returns:
            Target values in timestamp row order.
        """
        return _series_from_frame(self.data, self.target_column)

    @property
    def sample_weight_series(self) -> nw.Series[IntoSeries]:
        """Extract sample weights as a Narwhals Series.

        Returns:
            Sample weights in timestamp row order, or ones when the column is absent.
        """
        if self.sample_weight_column in frame_columns(self.data):
            return _series_from_frame(self.data, self.sample_weight_column)

        values = collect_if_lazy(
            self.data.select(nw.col(self.index_name), nw.lit(1).alias(self.sample_weight_column))
        )
        return values.get_column(self.sample_weight_column)

    def drop_missing_target_values(self) -> Self:
        """Return a copy without rows whose target is null or NaN."""
        target = nw.col(self.target_column)
        data = self.data.filter(~target.is_null() & ~target.is_nan())
        return self.copy_with(data=data, is_sorted=True)

    def input_data(self, start: datetime | None = None) -> nw.DataFrame | nw.LazyFrame:
        """Extract the input features excluding the target column.

        Args:
            start: Optional datetime to filter data from. If provided, only includes
                data points with timestamps at or after this date.

        Returns:
            Narwhals frame containing input features and a timestamp column.
        """
        drop_columns = [self.target_column, self.sample_weight_column]
        if self._version_column is not None:
            drop_columns.append(self._version_column)
        keep_columns = [column for column in frame_columns(self.data) if column not in drop_columns]
        input_frame = self.data
        if start is not None:
            input_frame = input_frame.filter(nw.col(self.index_name) >= start)
        return input_frame.select(keep_columns)

    @classmethod
    def from_timeseries(
        cls,
        dataset: TimeSeriesDataset,
        target_column: str = "load",
        forecast_start: datetime | None = None,
    ) -> Self:
        """Create ForecastInputDataset from a generic TimeSeriesDataset.

        Args:
            dataset: Input TimeSeriesDataset to convert.
            target_column: Name of the target column to forecast.
            forecast_start: Optional timestamp indicating forecast start.

        Returns:
            Instance of ForecastInputDataset with specified target column.
        """
        result = cls(
            data=dataset.data,
            sample_interval=dataset.sample_interval,
            target_column=target_column,
            forecast_start=forecast_start,
        )
        return result

    def create_forecast_range(self, horizon: LeadTime) -> list[datetime]:
        """Create forecast index for given horizon starting from forecast_start.

        Args:
            horizon: Lead time horizon for the forecast.

        Returns:
            Timestamp values including both endpoints when the horizon aligns to the sample interval.
        """
        count = horizon.value // self.sample_interval + 1
        timestamps = [self.forecast_start + self.sample_interval * position for position in range(count)]
        return timestamps

    @override
    def to_pandas(self) -> DataFrameType:
        return super().to_pandas(
            attrs={
                "target_column": self.target_column,
                "sample_weight_column": self.sample_weight_column,
                "forecast_start": self.forecast_start.isoformat(),
            }
        )


class ForecastDataset(TimeSeriesDataset):
    """Time series dataset containing probabilistic forecasts with quantile estimates.

    Contains forecast results with column names following quantile naming convention
    (e.g., 'quantile_P50' for median). Enables consistent handling of probabilistic
    forecasts with uncertainty quantification.

    Invariants:
        - Forecast quantile columns use valid quantile strings (e.g., 'quantile_P10')
        - Inherits all TimeSeriesDataset guarantees (sorted timestamps, consistent intervals)

    Attrs:
        forecast_start: Timestamp indicating when the forecast period starts.
        quantiles: List of Quantile values represented in the dataset.

    Example:
        >>> import narwhals as nw
        >>> import numpy as np
        >>> from datetime import datetime
        >>> from datetime import timedelta
        >>> forecast_data = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1), datetime(2025, 1, 1, 1)],
        ...     'load': [100, np.nan],
        ...     'quantile_P10': [90, 95],
        ...     'quantile_P50': [100, 110],
        ...     'quantile_P90': [115, 125]
        ... }, backend='polars')
        >>> dataset = ForecastDataset(forecast_data, timedelta(hours=1))
        >>> len(dataset.quantiles)
        3
        >>> dataset.quantiles[1]
        0.5

    See Also:
        TimeSeriesDataset: Base class for time series datasets.
        ForecastInputDataset: For preparing forecasting input data.
        Quantile: Type for handling quantile values and naming conventions.
    """

    forecast_start: datetime
    quantiles: list[Quantile]
    target_column: str

    @override
    def __init__(
        self,
        data: FrameInputType,
        sample_interval: timedelta = timedelta(minutes=15),
        forecast_start: datetime | None = None,
        target_column: str = "load",
        *,
        horizon_column: str = "horizon",
        available_at_column: str = "available_at",
        is_sorted: bool = False,
        check_frequency: bool = False,
        standard_deviation_column: str = "stdev",
        forecast_mean_column: str = "forecast_mean",
    ) -> None:
        self.target_column = target_column
        self.standard_deviation_column = standard_deviation_column
        self.forecast_mean_column = forecast_mean_column

        super().__init__(
            data=data,
            sample_interval=sample_interval,
            horizon_column=horizon_column,
            available_at_column=available_at_column,
            is_sorted=is_sorted,
            check_frequency=check_frequency,
        )

        if forecast_start is not None:
            self.forecast_start = forecast_start
        else:
            minimum_timestamp = collect_if_lazy(self.data.select(nw.col(self.index_name).min()))
            self.forecast_start = cast(datetime, minimum_timestamp.get_column(self.index_name).to_list()[0])

        exclude_columns = {self.target_column, self.standard_deviation_column, self.forecast_mean_column}
        quantile_feature_names = [col for col in self.feature_names if col not in exclude_columns]
        if not all(Quantile.is_valid_quantile_string(col) for col in quantile_feature_names):
            raise ValueError("All feature names must be valid quantile strings.")

        self.quantiles = [Quantile.parse(col) for col in quantile_feature_names]

    @classmethod
    def from_quantile_predictions(
        cls,
        predictions: np.ndarray,
        index: Iterable[datetime] | nw.Series[IntoSeries],
        quantiles: list[Quantile],
        sample_interval: timedelta,
        data_template: FrameInputType | TimeSeriesDataset | None = None,
        forecast_start: datetime | None = None,
        *,
        target_column: str = "load",
    ) -> "ForecastDataset":
        """Build a ``ForecastDataset`` from a raw predictions array.

        Args:
            predictions: Shape ``(n_samples, n_quantiles)``.
            index: Time index for the predictions.
            quantiles: Quantiles the model was trained on, in the same order as columns in *predictions*.
            sample_interval: Temporal resolution of the dataset.
            target_column: Name of the target column to attach to the dataset.
            data_template: Optional input frame that determines the output dataframe backend.
            forecast_start: Optional timestamp indicating when the forecast period starts.

        Returns:
            ``ForecastDataset`` with quantile columns and the provided time index.
        """
        quantile_columns = [q.format() for q in quantiles]
        source_dataset = data_template if isinstance(data_template, TimeSeriesDataset) else None
        template_data = source_dataset.data if source_dataset is not None else data_template
        template = into_narwhals(template_data) if template_data is not None else None
        index_values = index.to_list() if isinstance(index, nw.Series) else list(index)
        sorted_positions = sorted(range(len(index_values)), key=index_values.__getitem__)
        index_values = [index_values[position] for position in sorted_positions]
        ordered_predictions = predictions[sorted_positions]
        backend = template.implementation if template is not None else "pyarrow"
        values = {"timestamp": index_values}
        values.update({column: ordered_predictions[:, position] for position, column in enumerate(quantile_columns)})
        result = nw.from_dict(values, backend=backend)
        if isinstance(template, nw.LazyFrame):
            result = result.lazy()
        dataset = cls(
            data=result,
            sample_interval=sample_interval,
            target_column=target_column,
            forecast_start=forecast_start,
            is_sorted=True,
        )
        return dataset

    @property
    def target_series(self) -> nw.Series[IntoSeries] | None:
        """Extract target values as a Narwhals Series.

        Returns:
            Target values in timestamp row order, or None when the target is absent.
        """
        if self.target_column not in frame_columns(self.data):
            return None
        return self._get_series(self.target_column)

    def _get_series(self, column: str) -> nw.Series[IntoSeries]:
        return _series_from_frame(self.data, column)

    @property
    def median_series(self) -> nw.Series[IntoSeries]:
        """Extract median (50th percentile) forecast values.

        Returns:
            Median forecast values in timestamp row order.

        Raises:
            MissingColumnsError: If the median quantile column is not found.
        """
        median_col = Quantile(0.5).format()
        if median_col not in self.feature_names:
            raise MissingColumnsError(missing_columns=[median_col])
        return self._get_series(median_col)

    @property
    def standard_deviation_series(self) -> nw.Series[IntoSeries]:
        """Extract standard deviation values.

        Returns:
            Standard deviation values in timestamp row order.

        Raises:
            MissingColumnsError: If the standard deviation column is not found.
        """
        if self.standard_deviation_column not in frame_columns(self.data):
            raise MissingColumnsError(missing_columns=[self.standard_deviation_column])
        return self._get_series(self.standard_deviation_column)

    @property
    def forecast_mean_series(self) -> nw.Series[IntoSeries]:
        """Extract forecast mean values.

        Returns:
            Forecast mean values in timestamp row order.

        Raises:
            MissingColumnsError: If the forecast mean column is not found.
        """
        if self.forecast_mean_column not in frame_columns(self.data):
            raise MissingColumnsError(missing_columns=[self.forecast_mean_column])
        return self._get_series(self.forecast_mean_column)

    @property
    def quantiles_data(self) -> nw.DataFrame | nw.LazyFrame:
        """Extract DataFrame containing only the quantile forecast columns.

        Returns:
            Narwhals frame with quantile columns. Timestamps remain available through `index`.
        """
        quantile_columns = [q.format() for q in self.quantiles]
        return self.data.select(quantile_columns)

    def filter_quantiles(self, quantiles: list[Quantile]) -> Self:
        """Select a subset of quantiles from the forecast dataset.

        Args:
            quantiles: List of Quantile values to select.

        Returns:
            New ForecastDataset containing only the specified quantile columns.
        """
        selected_quantiles = [q.format() for q in quantiles]
        validate_required_columns(self.data, required_columns=selected_quantiles)

        all_quantiles = [q.format() for q in self.quantiles]
        drop_columns = list(set(all_quantiles) - set(selected_quantiles))
        data_filtered = self.data.drop(drop_columns, strict=False)

        result = self._copy_with_data(data=data_filtered)
        result.quantiles = quantiles
        return result

    @override
    def to_pandas(self) -> DataFrameType:
        return super().to_pandas(
            attrs={
                "target_column": self.target_column,
                "forecast_start": self.forecast_start.isoformat(),
                "standard_deviation_column": self.standard_deviation_column,
                "forecast_mean_column": self.forecast_mean_column,
            }
        )

    @classmethod
    def from_timeseries(
        cls,
        dataset: TimeSeriesDataset,
        target_column: str = "load",
        forecast_start: datetime | None = None,
    ) -> Self:
        """Create ForecastInputDataset from a generic TimeSeriesDataset.

        Args:
            dataset: Input TimeSeriesDataset to convert.
            target_column: Name of the target column to forecast.
            forecast_start: Optional timestamp indicating forecast start.

        Returns:
            Instance of ForecastInputDataset with specified target column.
        """
        result = cls(
            data=dataset.data,
            sample_interval=dataset.sample_interval,
            target_column=target_column,
            forecast_start=forecast_start,
        )
        return result


class EnergyComponentDataset(TimeSeriesDataset):
    """Time series dataset for energy generation by component type.

    Validates that all required energy component columns (wind, solar, other)
    are present. Used for energy sector analysis and component-specific forecasting.

    Invariants:
        - Must contain columns for all energy component types
        - Inherits all TimeSeriesDataset guarantees (sorted timestamps, consistent intervals)

    Example:
        >>> import narwhals as nw
        >>> from datetime import datetime
        >>> from datetime import timedelta
        >>> energy_data = nw.from_dict({
        ...     'timestamp': [datetime(2025, 1, 1), datetime(2025, 1, 1, 1)],
        ...     'wind': [50, 60],
        ...     'solar': [30, 40],
        ...     'other': [20, 25]
        ... }, backend='polars')
        >>> dataset = EnergyComponentDataset(energy_data, timedelta(hours=1))
        >>> 'wind' in dataset.feature_names
        True
        >>> len(dataset.feature_names)
        3

    See Also:
        TimeSeriesDataset: Base class for time series datasets.
        ForecastInputDataset: For general forecasting input data.
        EnergyComponentType: Enum defining required energy component types.
    """

    @override
    def __init__(
        self,
        data: FrameInputType,
        sample_interval: timedelta = timedelta(minutes=15),
        *,
        horizon_column: str = "horizon",
        available_at_column: str = "available_at",
        is_sorted: bool = False,
        check_frequency: bool = False,
    ) -> None:
        validate_required_columns(
            data,
            required_columns=[item.value for item in EnergyComponentType],
        )
        super().__init__(
            data=data,
            sample_interval=sample_interval,
            horizon_column=horizon_column,
            available_at_column=available_at_column,
            is_sorted=is_sorted,
            check_frequency=check_frequency,
        )


class EnsembleForecastDataset(TimeSeriesDataset):
    """First stage output format for ensemble forecasters."""

    forecast_start: datetime
    quantiles: list[Quantile]
    forecaster_names: list[str]
    target_column: str

    @override
    def __init__(
        self,
        data: FrameInputType,
        sample_interval: timedelta = timedelta(minutes=15),
        forecast_start: datetime | None = None,
        target_column: str = "load",
        *,
        horizon_column: str = "horizon",
        available_at_column: str = "available_at",
        is_sorted: bool = False,
        check_frequency: bool = False,
    ) -> None:
        if forecast_start is not None:
            self.forecast_start = forecast_start
        else:
            frame, index_column = into_narwhals_timeseries(data)
            if index_column != self.index_name:
                frame = frame.rename({index_column: self.index_name})
            minimum_timestamp = collect_if_lazy(frame.select(nw.col("timestamp").min()))
            self.forecast_start = cast(datetime, minimum_timestamp.get_column("timestamp").to_list()[0])
        self.target_column = target_column

        super().__init__(
            data=data,
            sample_interval=sample_interval,
            horizon_column=horizon_column,
            available_at_column=available_at_column,
            is_sorted=is_sorted,
            check_frequency=check_frequency,
        )
        quantile_feature_names = [col for col in self.feature_names if col != self.target_column]

        self.forecaster_names, self.quantiles = self.get_learner_and_quantile(quantile_feature_names)
        for name in self.forecaster_names:
            if ENSEMBLE_COLUMN_SEP in name:
                msg = f"Forecaster name '{name}' must not contain separator '{ENSEMBLE_COLUMN_SEP}'."
                raise ValueError(msg)
        n_cols = len(self.forecaster_names) * len(self.quantiles)
        data_column_count = len(frame_columns(self.data)) - 1
        if data_column_count not in {n_cols + 1, n_cols}:
            raise ValueError("Data columns do not match the expected number based on base forecasters and quantiles.")

    @property
    def target_series(self) -> nw.Series[IntoSeries] | None:
        """Return the target series if available."""
        if self.target_column in frame_columns(self.data):
            return _series_from_frame(self.data, self.target_column)
        return None

    @staticmethod
    def get_learner_and_quantile(feature_names: Sequence[str]) -> tuple[list[str], list[Quantile]]:
        """Extract base forecaster names and quantiles from feature names.

        Column format is ``{learner}{ENSEMBLE_COLUMN_SEP}{quantile.format()}``,
        e.g. ``lgbm__quantile_P50``.

        Args:
            feature_names: Index of feature names in the dataset.

        Returns:
            Tuple containing a list of base forecaster names and a list of quantiles.

        Raises:
            ValueError: If a column cannot be parsed or has an invalid quantile string.
        """
        forecasters: set[str] = set()
        quantiles: set[Quantile] = set()

        for feature_name in feature_names:
            parts = feature_name.split(ENSEMBLE_COLUMN_SEP, maxsplit=1)
            if len(parts) != 2:  # noqa: PLR2004
                msg = f"Column missing separator '{ENSEMBLE_COLUMN_SEP}': {feature_name}"
                raise ValueError(msg)
            learner_part, quantile_part = parts
            if not Quantile.is_valid_quantile_string(quantile_part):
                msg = f"Column has no valid quantile string: {feature_name}"
                raise ValueError(msg)

            forecasters.add(learner_part)
            quantiles.add(Quantile.parse(quantile_part))

        return list(forecasters), list(quantiles)

    @classmethod
    def from_forecast_datasets(
        cls,
        datasets: dict[str, ForecastDataset],
        target_series: IntoSeries | nw.Series[IntoSeries] | None = None,
        sample_weights: IntoSeries | nw.Series[IntoSeries] | None = None,
    ) -> Self:
        """Create an EnsembleForecastDataset from multiple ForecastDatasets.

        Args:
            datasets: Dict of ForecastDatasets to combine.
            target_series: Optional target series to include in the dataset.
            sample_weights: Optional sample weights series to include in the dataset.

        Returns:
            EnsembleForecastDataset combining all input datasets.
        """
        dataset_items = list(datasets.items())
        ds1 = dataset_items[0][1]
        combined_data = ds1.data.select(nw.col("timestamp"))
        for learner, dataset in dataset_items:
            prediction_columns = [
                nw.col(quantile.format()).alias(f"{learner}{ENSEMBLE_COLUMN_SEP}{quantile.format()}")
                for quantile in dataset.quantiles
            ]
            predictions = dataset.data.select(nw.col("timestamp"), *prediction_columns)
            combined_data = _full_join_on_timestamp(combined_data, predictions)

        if ds1.target_column in frame_columns(ds1.data):
            target_frame = ds1.data.select(nw.col("timestamp"), nw.col(ds1.target_column))
            combined_data = _full_join_on_timestamp(combined_data, target_frame)
        elif target_series is not None:
            target_frame = _indexed_series_frame(target_series, ds1.target_column, combined_data, ds1.index)
            combined_data = _full_join_on_timestamp(combined_data, target_frame)

        if sample_weights is not None:
            weight_frame = _indexed_series_frame(sample_weights, "sample_weight", combined_data, ds1.index)
            combined_data = _full_join_on_timestamp(combined_data, weight_frame)

        ensemble = cls(
            data=combined_data,
            sample_interval=ds1.sample_interval,
            forecast_start=ds1.forecast_start,
            target_column=ds1.target_column,
        )
        return ensemble

    def get_base_predictions_for_quantile(self, quantile: Quantile) -> ForecastInputDataset:
        """Get base forecaster predictions for a specific quantile.

        Args:
            quantile: Quantile to select.

        Returns:
            ForecastInputDataset containing predictions from all base forecasters at the specified quantile.
        """
        prediction_columns = [
            nw.col(f"{learner}{ENSEMBLE_COLUMN_SEP}{quantile.format()}").alias(learner)
            for learner in self.forecaster_names
        ]
        prediction_data = self.data.select(nw.col("timestamp"), *prediction_columns, nw.col(self.target_column))

        result = ForecastInputDataset(
            data=prediction_data,
            sample_interval=self.sample_interval,
            target_column=self.target_column,
            forecast_start=self.forecast_start,
        )
        return result


__all__ = [
    "ENSEMBLE_COLUMN_SEP",
    "EnergyComponentDataset",
    "EnsembleForecastDataset",
    "ForecastDataset",
    "ForecastInputDataset",
]
