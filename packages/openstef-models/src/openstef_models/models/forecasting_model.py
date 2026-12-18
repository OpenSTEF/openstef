# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""High-level forecasting models that orchestrate the complete prediction pipeline.

Provides ``BaseForecastingModel`` — the abstract base shared by single-model and
ensemble pipelines — and ``ForecastingModel``, the concrete single-forecaster
implementation.  Both combine preprocessing, prediction, and postprocessing into a
unified interface while providing consistent data transformation and validation.
"""

import logging
from abc import abstractmethod
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Self, cast, override

import narwhals as nw
import pandas as pd
from pydantic import Field, PrivateAttr, model_validator

from openstef_beam.evaluation import EvaluationConfig, EvaluationPipeline, SubsetMetric
from openstef_beam.evaluation.metric_providers import MetricProvider, ObservedProbabilityProvider, R2Provider
from openstef_core.base_model import BaseModel
from openstef_core.datasets import (
    ForecastDataset,
    ForecastInputDataset,
    TimeSeriesDataset,
)
from openstef_core.datasets.dataframe import (
    collect_if_lazy,
    frame_columns,
    into_narwhals,
    into_narwhals_timeseries,
    to_native_timeseries,
)
from openstef_core.datasets.timeseries_dataset import validate_horizons_present
from openstef_core.exceptions import InsufficientlyCompleteError, NotFittedError, PredictError
from openstef_core.mixins import HyperParams, Predictor, TransformPipeline
from openstef_core.types import LeadTime, Quantile
from openstef_models.explainability.mixins import ContributionsMixin, ExplainableForecaster
from openstef_models.models.forecasting.forecaster import Forecaster
from openstef_models.transforms.general.outlier_handler import OUTLIER_NAN_MASK_PREFIX
from openstef_models.utils.data_split import DataSplitter

_logger = logging.getLogger(__name__)


class ModelFitResult(BaseModel):
    """Result of fitting a forecasting model.

    Contains the original input dataset, split datasets used for training/validation/testing,
    and evaluation metrics computed on each subset.
    """

    input_dataset: TimeSeriesDataset = Field(description="Original time series dataset used for model fitting.")

    input_data_train: ForecastInputDataset = Field(description="Training dataset after preprocessing and splitting.")
    input_data_val: ForecastInputDataset | None = Field(
        default=None, description="Validation dataset after preprocessing and splitting, or None if not used."
    )
    input_data_test: ForecastInputDataset | None = Field(
        default=None, description="Test dataset after preprocessing and splitting, or None if not used."
    )

    metrics_train: SubsetMetric = Field(description="Evaluation metrics computed on the training dataset.")
    metrics_val: SubsetMetric | None = Field(
        default=None, description="Evaluation metrics computed on the validation dataset, or None if not used."
    )
    metrics_test: SubsetMetric | None = Field(
        default=None, description="Evaluation metrics computed on the test dataset, or None if not used."
    )
    metrics_full: SubsetMetric = Field(description="Evaluation metrics computed on the full original dataset.")

    def metrics_to_flat_dict(self) -> dict[str, float]:
        """Flatten all split metrics into a single dict for logging.

        Keys are prefixed with ``full_``, ``train_``, ``val_``, ``test_`` respectively.
        Subclasses with child results (e.g. per-forecaster) should override to include
        them.

        Returns:
            Flat mapping of metric names to values.
        """
        result = self.metrics_full.to_flat_dict(prefix="full_")
        result.update(self.metrics_train.to_flat_dict(prefix="train_"))
        if self.metrics_val is not None:
            result.update(self.metrics_val.to_flat_dict(prefix="val_"))
        if self.metrics_test is not None:
            result.update(self.metrics_test.to_flat_dict(prefix="test_"))
        return result

    @property
    def component_fit_results(self) -> dict[str, "ModelFitResult"]:
        """Per-component fit results (e.g. per-forecaster in an ensemble).

        Returns:
            Empty dict by default; ensemble subclasses override.
        """
        return {}


class BaseForecastingModel(BaseModel, Predictor[TimeSeriesDataset, ForecastDataset]):
    """Abstract base for forecasting models (single-forecaster and ensemble).

    Provides the shared pipeline skeleton: preprocessing -> predict -> postprocessing,
    data preparation, scoring, and evaluation.  Concrete subclasses must implement the
    abstract hooks ``fit``, ``is_fitted``, ``quantiles``, and ``max_horizon``.
    Subclasses following the single-input template method pattern should also override
    ``_predict``; those with a different predict flow (e.g. ensemble) can override
    ``predict()`` directly.

    Important:
        The ``cutoff_history`` parameter is crucial when using lag-based features in
        preprocessing.  For example, a lag-14 transformation creates NaN values for the
        first 14 days of data.  Set ``cutoff_history`` to exclude these incomplete rows
        from training.
    """

    preprocessing: TransformPipeline[TimeSeriesDataset] = Field(
        default_factory=TransformPipeline[TimeSeriesDataset],
        description="Feature engineering pipeline for transforming raw input data into model-ready features.",
        exclude=True,
    )
    postprocessing: TransformPipeline[ForecastDataset] = Field(
        default_factory=TransformPipeline[ForecastDataset],
        description="Postprocessing pipeline for transforming model outputs into final forecasts.",
        exclude=True,
    )
    target_column: str = Field(
        default="load",
        description="Name of the target variable column in datasets.",
    )
    data_splitter: DataSplitter = Field(
        default_factory=DataSplitter,
        description="Data splitting strategy for train/validation/test sets.",
    )
    cutoff_history: timedelta = Field(
        default=timedelta(days=0),
        description="Amount of historical data to exclude from training and prediction due to incomplete features "
        "from lag-based preprocessing. When using lag transforms (e.g., lag-14), the first N days contain NaN values. "
        "Set this to match your maximum lag duration (e.g., timedelta(days=14)). "
        "Default of 0 assumes no invalid rows are created by preprocessing.",
    )

    evaluation_metrics: list[MetricProvider] = Field(  # ty: ignore[invalid-assignment]
        default_factory=lambda: [R2Provider(), ObservedProbabilityProvider()],
        description="List of metric providers for evaluating model score.",
    )

    tags: dict[str, str] = Field(
        default_factory=dict,
        description="Optional metadata tags for the model.",
    )

    _logger: logging.Logger = PrivateAttr(default=logging.getLogger(__name__))

    @property
    @abstractmethod
    def quantiles(self) -> list[Quantile]:
        """Quantile levels this model produces forecasts for."""

    @property
    @abstractmethod
    def max_horizon(self) -> LeadTime:
        """Maximum lead-time (horizon) supported by this model."""

    @property
    def hyperparams(self) -> HyperParams:
        """Hyperparameters for this model.

        Override in subclasses to expose the relevant hyperparameters.  Used by
        integrations (e.g. MLflow) to log tuning parameters without needing
        to know the model's internal structure.

        Returns:
            HyperParams instance (defaults to empty base HyperParams).
        """
        return HyperParams()

    @property
    def component_hyperparams(self) -> dict[str, HyperParams]:
        """Per-component hyperparameters (e.g. per-forecaster in an ensemble).

        Returns:
            Empty dict by default; ensemble subclasses override.
        """
        return {}

    @model_validator(mode="after")
    def _validate_tuning_ready(self) -> Self:
        """Reject models that are constructed with unresolved tuning ranges.

        Returns:
            Validated model instance.

        Raises:
            ValueError: If any hyperparameter config still carries unresolved tuning ranges.
        """
        unresolved = [f"hyperparams.{name}" for name in self.hyperparams.get_tuning_overrides()]
        unresolved.extend(
            f"components.{component_name}.{param_name}"
            for component_name, hyperparams in self.component_hyperparams.items()
            for param_name in hyperparams.get_tuning_overrides()
        )
        if unresolved:
            msg = (
                "Model contains unresolved tuning ranges: "
                f"{sorted(unresolved)}. "
                "Use HyperparameterTuner.tune()/fit_with_tuning() first or replace the ranges with concrete values."
            )
            raise ValueError(msg)
        return self

    def get_explainable_components(self) -> dict[str, ExplainableForecaster]:
        """Return named components that support feature-importance plotting.

        Keys are used as filename suffixes; an empty key means no suffix.
        Override in subclasses to expose forecasters and/or combiners.

        Returns:
            Empty dict by default.
        """
        return {}

    @abstractmethod
    @override
    def fit(
        self,
        data: TimeSeriesDataset,
        data_val: TimeSeriesDataset | None = None,
        data_test: TimeSeriesDataset | None = None,
    ) -> ModelFitResult:
        """Train the forecasting model on the provided dataset.

        Args:
            data: Historical time series data with features and target values.
            data_val: Optional validation data.
            data_test: Optional test data.

        Returns:
            Result containing training details and metrics.
        """

    def _predict(self, input_data: ForecastInputDataset) -> ForecastDataset:
        """Generate raw predictions from preprocessed input data.

        Subclasses that follow the single-input template method pattern implement this.
        Subclasses that require a different predict flow (e.g. ensemble) should override
        ``predict()`` directly and may leave this unimplemented.
        """
        msg = f"{type(self).__name__} does not implement _predict; override predict() instead."
        raise NotImplementedError(msg)

    def prepare_input(
        self,
        data: TimeSeriesDataset,
        forecast_start: datetime | None = None,
    ) -> ForecastInputDataset:
        """Prepare input data for forecasting by applying preprocessing and filtering.

        Transforms raw time series data through the preprocessing pipeline, restores
        the target column, and filters out incomplete historical data to ensure
        training quality.

        Args:
            data: Raw time series dataset to prepare for forecasting.
            forecast_start: Optional start time for forecasts. If provided and earlier
                than the cutoff time, overrides the cutoff for data filtering.

        Returns:
            Processed forecast input dataset ready for model prediction.
        """
        input_data = self.preprocessing.transform(data=data)
        input_data = restore_target(dataset=input_data, original_dataset=data, target_column=self.target_column)

        first_timestamp = collect_if_lazy(
            into_narwhals(input_data.data).select(
                nw.col(input_data.index_name).min().alias("first_timestamp")
            )
        ).get_column("first_timestamp").to_list()[0]
        if first_timestamp is None:
            raise ValueError("min() arg is an empty sequence")
        input_data_start = pd.Timestamp(first_timestamp).to_pydatetime()
        input_data_cutoff = input_data_start + self.cutoff_history
        if forecast_start is not None and forecast_start < input_data_cutoff:
            input_data_cutoff = forecast_start
            self._logger.warning(
                "Forecast start %s is before input data start + cutoff history %s. Using forecast start as cutoff.",
                forecast_start,
                input_data_cutoff,
            )
        input_data = input_data.filter_by_range(start=input_data_cutoff)

        return ForecastInputDataset.from_timeseries(
            dataset=input_data,
            target_column=self.target_column,
            forecast_start=forecast_start,
        )

    @override
    def predict(self, data: TimeSeriesDataset, forecast_start: datetime | None = None) -> ForecastDataset:
        """Generate forecasts using the trained model.

        Transforms input data through the preprocessing pipeline, generates predictions
        using the underlying forecaster(s), and applies postprocessing transformations.

        Args:
            data: Input time series data for generating forecasts.
            forecast_start: Starting time for forecasts. If None, uses data end time.

        Returns:
            Processed forecast dataset with predictions and uncertainty estimates.

        Raises:
            NotFittedError: If the model hasn't been trained yet.
        """
        if not self.is_fitted:
            raise NotFittedError(type(self).__name__)

        input_data = self.prepare_input(data=data, forecast_start=forecast_start)
        raw_predictions = self._predict(input_data=input_data)

        return self.postprocessing.transform(data=raw_predictions)

    def predict_batch(
        self,
        data: list[TimeSeriesDataset],
        forecast_start: Sequence[datetime],
    ) -> list[ForecastDataset]:
        """Generate forecasts for a batch of inputs with one model instance.

        Each item is preprocessed independently (keeping its own ``forecast_start``);
        the preprocessed batch is then forecast together via ``_predict_batch`` and
        each raw forecast is postprocessed.

        Args:
            data: One ``TimeSeriesDataset`` per location/series to forecast.
            forecast_start: One forecast start per item, in input order. Pass
                ``[origin] * len(data)`` to share a single origin across the batch.

        Returns:
            One ``ForecastDataset`` per input, in input order.

        Raises:
            NotFittedError: If the model has not been fitted.
            ValueError: If ``forecast_start`` length differs from the batch size.
        """
        if not self.is_fitted:
            raise NotFittedError(type(self).__name__)
        if not data:
            return []
        if len(forecast_start) != len(data):
            msg = f"forecast_start sequence length {len(forecast_start)} != batch size {len(data)}."
            raise ValueError(msg)

        inputs = [
            self.prepare_input(data=item, forecast_start=start)
            for item, start in zip(data, forecast_start, strict=True)
        ]
        raw = self._predict_batch(input_data=inputs)
        return [self.postprocessing.transform(data=forecast) for forecast in raw]

    def _predict_batch(self, input_data: list[ForecastInputDataset]) -> list[ForecastDataset]:
        """Generate raw forecasts for a preprocessed batch.

        The default fallback loops ``_predict`` item by item. Subclasses backed by a
        batch-native forecaster override this to issue a single batched call.

        Args:
            input_data: One preprocessed ``ForecastInputDataset`` per batch item.

        Returns:
            One raw ``ForecastDataset`` per input, in input order.
        """
        return [self._predict(input_data=item) for item in input_data]

    def score(self, data: TimeSeriesDataset) -> SubsetMetric:
        """Evaluate model performance on the provided dataset.

        Generates predictions for the dataset and calculates evaluation metrics
        by comparing against ground truth values.

        Args:
            data: Time series dataset containing both features and target values
                for evaluation.

        Returns:
            Evaluation metrics computed at the maximum forecast horizon.
        """
        prediction = self.predict(data=data)
        return self._calculate_score(prediction=prediction)

    def _calculate_score(self, prediction: ForecastDataset) -> SubsetMetric:
        if prediction.target_column not in frame_columns(into_narwhals(prediction.data)):
            raise ValueError("Prediction dataset must contain target series for scoring.")

        prediction = _drop_missing_target(prediction, self.target_column)

        pipeline = EvaluationPipeline(
            config=EvaluationConfig(available_ats=[], lead_times=[self.max_horizon]),
            quantiles=self.quantiles,
            window_metric_providers=[],
            global_metric_providers=self.evaluation_metrics,
        )

        evaluation_result = pipeline.run_for_subset(
            filtering=self.max_horizon,
            predictions=prediction,
        )
        global_metric = evaluation_result.get_global_metric()
        if not global_metric:
            return SubsetMetric(
                window="global",
                timestamp=prediction.forecast_start,
                metrics={},
            )

        return global_metric

    def predict_contributions(
        self,
        data: TimeSeriesDataset,
        forecast_start: datetime | None = None,
    ) -> TimeSeriesDataset:
        """Compute per-sample feature contributions for predictions.

        Not all models support contributions.  The default raises
        ``NotImplementedError``; subclasses backed by a ``ContributionsMixin``
        forecaster override this to delegate.

        Args:
            data: Raw time series data (will be preprocessed internally).
            forecast_start: Optional start time for forecasts.

        Raises:
            NotImplementedError: If the model does not support contributions.
        """
        msg = f"{type(self).__name__} does not support predict_contributions"
        raise NotImplementedError(msg)


class ForecastingModel(BaseForecastingModel):
    """Single-forecaster pipeline: preprocessing -> forecaster -> postprocessing.

    Orchestrates the full forecasting workflow by managing feature engineering,
    model training/prediction, and result postprocessing. Automatically handles
    the differences between single-horizon and multi-horizon forecasters while
    ensuring data consistency and validation throughout the pipeline.

    Invariants:
        - fit() must be called before predict()
        - Forecaster and preprocessing horizons must match during initialization

    Important:
        The ``cutoff_history`` parameter is crucial when using lag-based features in
        preprocessing. For example, a lag-14 transformation creates NaN values for
        the first 14 days of data. Set ``cutoff_history`` to exclude these incomplete
        rows from training. You must configure this manually based on your preprocessing
        pipeline since lags cannot be automatically inferred from the transforms.

    Example:
        Basic forecasting workflow

        >>> from openstef_models.models.forecasting.constant_quantile_forecaster import (
        ...     ConstantQuantileForecaster,
        ... )
        >>> from openstef_core.types import LeadTime
        >>> from datetime import timedelta
        >>>
        >>> # Note: This is a conceptual example showing the API structure
        >>> # Real usage requires implemented forecaster classes
        >>> forecaster = ConstantQuantileForecaster(
        ...     horizons=[LeadTime.from_string("PT36H")]
        ... )
        >>> # Create and train model
        >>> model = ForecastingModel(
        ...     forecaster=forecaster,
        ...     cutoff_history=timedelta(days=14),  # Match your maximum lag in preprocessing
        ... )
        >>> model.fit(training_data)  # doctest: +SKIP
        >>>
        >>> # Generate forecasts
        >>> forecasts = model.predict(new_data)  # doctest: +SKIP
    """

    forecaster: Forecaster = Field(
        default=...,
        description="Underlying forecasting algorithm, either single-horizon or multi-horizon.",
        exclude=True,
    )

    @property
    @override
    def quantiles(self) -> list[Quantile]:
        return self.forecaster.quantiles

    @property
    @override
    def max_horizon(self) -> LeadTime:
        return self.forecaster.max_horizon

    @property
    @override
    def hyperparams(self) -> HyperParams:
        return self.forecaster.hparams

    @property
    @override
    def is_fitted(self) -> bool:
        return self.forecaster.is_fitted

    @override
    def get_explainable_components(self) -> dict[str, ExplainableForecaster]:
        if isinstance(self.forecaster, ExplainableForecaster):
            return {"": self.forecaster}
        return {}

    @override
    def fit(
        self,
        data: TimeSeriesDataset,
        data_val: TimeSeriesDataset | None = None,
        data_test: TimeSeriesDataset | None = None,
    ) -> ModelFitResult:
        """Train the forecasting model on the provided dataset.

        Fits the preprocessing pipeline and underlying forecaster. Handles both
        single-horizon and multi-horizon forecasters appropriately.

        The data splitting follows this sequence:

        1. Split test set from full data (using test_splitter)
        2. Split validation from remaining train+val data (using val_splitter)
        3. Train on the final training set

        Args:
            data: Historical time series data with features and target values.
            data_val: Optional validation data. If provided, splitters are ignored for validation.
            data_test: Optional test data. If provided, splitters are ignored for test.

        Returns:
            FitResult containing training details and metrics.

        Raises:
            InsufficientlyCompleteError: If no training data remains after dropping rows with NaN targets.
        """
        validate_horizons_present(data, self.forecaster.horizons)

        frame = into_narwhals(data.data)
        target_values = nw.col(self.target_column)
        valid_target = ~(target_values.is_null() | target_values.is_nan().fill_null(value=False))
        valid_target_count = collect_if_lazy(frame.filter(valid_target).select(nw.len().alias("valid_target_count")))
        if valid_target_count.get_column("valid_target_count").to_list()[0] == 0:
            msg = (
                f"No training data available after dropping NaN targets in column '{self.target_column}'. "
                "Cannot fit the forecasting model."
            )
            raise InsufficientlyCompleteError(msg)

        # Fit the feature engineering transforms
        self.preprocessing.fit(data=data)

        # Transform and split input data
        input_data_train = self.prepare_input(data=data)
        input_data_val = self.prepare_input(data=data_val) if data_val else None
        input_data_test = self.prepare_input(data=data_test) if data_test else None

        # Drop target column nan's from training data. One can not train on missing targets.
        input_data_train = _drop_missing_target(input_data_train, self.target_column)
        input_data_val = _drop_missing_target(input_data_val, self.target_column) if input_data_val else None
        input_data_test = _drop_missing_target(input_data_test, self.target_column) if input_data_test else None

        # Transform the input data to a valid forecast input and split into train/val/test
        input_data_train, input_data_val, input_data_test = self.data_splitter.split_dataset(
            data=input_data_train, data_val=input_data_val, data_test=input_data_test, target_column=self.target_column
        )

        # Fit the model
        self.forecaster.fit(data=input_data_train, data_val=input_data_val)
        prediction_raw = self._predict(input_data=input_data_train)

        # Fit the postprocessing transforms
        prediction = self.postprocessing.fit_transform(data=prediction_raw)

        # Calculate training, validation, test, and full metrics
        def _predict_and_score(input_data: ForecastInputDataset) -> SubsetMetric:
            prediction_raw = self._predict(input_data=input_data)
            prediction = self.postprocessing.transform(data=prediction_raw)
            return self._calculate_score(prediction=prediction)

        metrics_train = self._calculate_score(prediction=prediction)
        metrics_val = _predict_and_score(input_data=input_data_val) if input_data_val else None
        metrics_test = _predict_and_score(input_data=input_data_test) if input_data_test else None
        metrics_full = self.score(data=data)

        return ModelFitResult(
            input_dataset=data,
            input_data_train=input_data_train,
            input_data_val=input_data_val,
            input_data_test=input_data_test,
            metrics_train=metrics_train,
            metrics_val=metrics_val,
            metrics_test=metrics_test,
            metrics_full=metrics_full,
        )

    @override
    def _predict(self, input_data: ForecastInputDataset) -> ForecastDataset:
        prediction = self.forecaster.predict(data=input_data)
        return restore_target(dataset=prediction, original_dataset=input_data, target_column=self.target_column)

    @override
    def _predict_batch(self, input_data: list[ForecastInputDataset]) -> list[ForecastDataset]:
        raw = self.forecaster.predict_batch(data=input_data)
        forecasts: list[ForecastDataset] = []
        for item, forecast in zip(input_data, raw, strict=True):
            if isinstance(forecast, PredictError):
                raise forecast
            forecasts.append(
                restore_target(
                    dataset=forecast,
                    original_dataset=item,
                    target_column=self.target_column,
                )
            )
        return forecasts

    @override
    def predict_contributions(
        self,
        data: TimeSeriesDataset,
        forecast_start: datetime | None = None,
    ) -> TimeSeriesDataset:
        if not self.is_fitted:
            raise NotFittedError(type(self).__name__)
        if not isinstance(self.forecaster, ContributionsMixin):
            msg = f"Forecaster {type(self.forecaster).__name__} does not support predict_contributions"
            raise NotImplementedError(msg)
        input_data = self.prepare_input(data=data, forecast_start=forecast_start)
        return self.forecaster.predict_contributions(data=input_data)


def restore_target[T: TimeSeriesDataset](
    dataset: T,
    original_dataset: TimeSeriesDataset,
    target_column: str,
) -> T:
    """Restore the target column from the original dataset to the given dataset.

    Maps target values from the original dataset to the dataset using index alignment.
    Preserves NaN values that were introduced by the OutlierHandler (identified via
    sentinel columns) so that outlier rows can be excluded from training.

    Args:
        dataset: Dataset to modify by adding the target column.
        original_dataset: Source dataset containing the target values.
        target_column: Name of the target column to restore.

    Returns:
        Dataset with the target column restored from the original dataset,
        except where the OutlierHandler introduced NaN.
    """
    original_target = original_dataset.select_features([target_column]).select_version()
    frame, index_column = into_narwhals_timeseries(dataset.data)
    source_frame, source_index_column = into_narwhals_timeseries(original_target.data)
    if isinstance(frame, nw.LazyFrame):
        timestamp_dtype = frame.collect_schema()[index_column]
    else:
        timestamp_dtype = frame.schema[index_column]
    restored_column = "__restored_target__"
    while restored_column in frame_columns(frame):
        restored_column = f"_{restored_column}"
    source_target = source_frame.select(
        nw.col(source_index_column).cast(timestamp_dtype).alias(index_column),
        nw.col(target_column).alias(restored_column),
    )
    if source_target.implementation != frame.implementation:
        source_target = nw.from_dict(
            collect_if_lazy(source_target).to_dict(as_series=False),
            backend=frame.implementation,
        )
    frame = frame.join(source_target, on=index_column, how="left")

    sentinel_column = f"{OUTLIER_NAN_MASK_PREFIX}{target_column}__"
    columns = frame_columns(frame)
    restored_target = nw.col(restored_column)
    if sentinel_column in columns:
        outlier_mask = nw.col(sentinel_column).fill_null(value=False)
        summary = collect_if_lazy(
            frame.select(nw.when(outlier_mask).then(1).otherwise(0).sum().alias("preserved_outlier_count"))
        )
        preserved_outlier_count = summary.get_column("preserved_outlier_count").to_list()[0]
        if preserved_outlier_count:
            _logger.warning(
                "Preserving %d NaN values in target column '%s' introduced by outlier handling.",
                preserved_outlier_count,
                target_column,
            )
            restored_target = nw.when(outlier_mask).then(float("nan")).otherwise(restored_target)

    sentinel_columns = [column for column in columns if column.startswith(OUTLIER_NAN_MASK_PREFIX)]
    frame = frame.with_columns(restored_target.alias(target_column)).drop([restored_column, *sentinel_columns])
    if isinstance(frame, nw.DataFrame) and frame.implementation == nw.Implementation.PYARROW:
        frame = nw.from_native(frame.to_arrow().sort_by([(index_column, "ascending")]))
    else:
        frame = frame.sort(by=[index_column])
    restored_data = to_native_timeseries(dataset.data, frame, index_column)
    return cast(T, dataset.copy_with(data=restored_data, is_sorted=True))


def _drop_missing_target[T: TimeSeriesDataset](dataset: T, target_column: str) -> T:
    frame, index_column = into_narwhals_timeseries(dataset.data)
    target = nw.col(target_column)
    valid_target = ~(target.is_null() | target.is_nan().fill_null(value=False))
    filtered_data = to_native_timeseries(dataset.data, frame.filter(valid_target), index_column)
    return cast(T, dataset.copy_with(data=filtered_data, is_sorted=True))


__all__ = ["BaseForecastingModel", "ForecastingModel", "ModelFitResult", "restore_target"]
