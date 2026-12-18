# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Chronos-2 foundation-model forecaster.

:class:`Chronos2Forecaster` adapts the generic
:class:`~openstef_foundation_models.inference.backend.InferenceBackend` to the
OpenSTEF :class:`~openstef_models.models.forecasting.forecaster.Forecaster`
contract. It owns the Chronos-2 specific pre- and post-processing while the
backend stays model-agnostic:

- **Preprocessing** builds the ``context``, ``attention_mask``, ``group_ids``,
  ``future_covariates`` and ``future_covariates_mask`` tensors. Every non-target
  feature column is treated as a *known* covariate: its history feeds an extra
  context row and its horizon values feed ``future_covariates``. Chronos-2
  shares attention within a group, so the target series and its covariates share
  one ``group_id``. Chronos-2 normalises each series internally, so raw values
  are fed unscaled.
- **Postprocessing** picks each series' target row out of the batched output,
  slices the model's frozen horizon to the requested length and resamples the
  model-native quantile grid onto the requested quantiles.

The model is zero-shot: there is nothing to train, so :meth:`fit` is a no-op and
:attr:`is_fitted` is always ``True`` once a backend is attached.
"""

import logging
from datetime import timedelta
from typing import ClassVar, Self, override

import numpy as np
import pandas as pd
from pydantic import Field, PrivateAttr, model_validator

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.mixins.predictor import BatchResult, HyperParams
from openstef_core.utils.numpy import interpolate_quantiles, zero_fill_with_mask
from openstef_foundation_models.inference.backend import InferenceBackend
from openstef_models.models.forecasting.forecaster import Forecaster

logger = logging.getLogger(__name__)


class Chronos2HyperParams(HyperParams):
    """Hyperparameters for :class:`Chronos2Forecaster`.

    The checkpoint is pretrained and zero-shot, so the only setting is the context window. The forecast
    window follows the lead times.
    """

    context_length: timedelta | None = Field(
        default=None,
        gt=timedelta(0),
        description="History length before the forecast start. Defaults to the checkpoint context. "
        "Must be a whole number of output patches at the checkpoint resolution.",
    )


class Chronos2Forecaster(Forecaster):
    """Zero-shot probabilistic forecaster backed by a Chronos-2 checkpoint.

    The forecaster composes an :class:`InferenceBackend` (built once and reused
    across an entire backtest) and translates between OpenSTEF datasets and the
    model's tensor interface. Prediction is batch-first: :meth:`predict_batch`
    runs the backend once over a stack of series and :meth:`predict` is a
    batch-of-one wrapper. The exception is a static-shape checkpoint, whose
    frozen graph takes exactly one window per call: there :meth:`predict_batch`
    runs one backend call per input.
    """

    HyperParams: ClassVar[type[Chronos2HyperParams]] = Chronos2HyperParams

    backend: InferenceBackend = Field(
        description="Execution backend wrapping the resolved Chronos-2 checkpoint.",
    )
    hyperparams: Chronos2HyperParams = Field(
        default_factory=Chronos2HyperParams,
        description="Inference hyperparameters: optional context window override.",
    )
    supports_batching: bool = Field(
        default=True,
        description="Chronos-2 runs a whole batch of series in a single backend call. Static-shape "
        "checkpoints freeze the batch axis and run one window per call instead.",
    )

    _warned_static_shapes: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _check_checkpoint_compatibility(self) -> Self:
        """Reject context overrides and lead times that the checkpoint cannot serve.

        Static-shape checkpoints freeze both windows, so the context must match the checkpoint and every lead
        time must be shorter than the frozen horizon. Dynamic checkpoints derive the horizon from the lead times
        and reject any lead time whose horizon exceeds the checkpoint maximum.

        Raises:
            ValueError: If the context is not a whole number of samples, differs from the frozen size of a
                static checkpoint, or exceeds the checkpoint maximum; if the context is not a whole number of
                output patches; if a lead time is not a whole number of samples; if a lead time is not strictly
                shorter than a static checkpoint horizon; or if a lead time needs a horizon above the checkpoint
                maximum.
        """
        metadata = self.backend.metadata
        resolution = timedelta(minutes=metadata.resolution_minutes)
        context = self.hyperparams.context_length
        if context is not None and context % resolution:
            msg = (
                f"context_length must be a whole number of {metadata.resolution_minutes}-minute samples; got {context}."
            )
            raise ValueError(msg)

        context_steps = self.context_steps
        if metadata.static_shapes and context_steps != metadata.context_length:
            msg = (
                f"context_length is frozen to {metadata.context_length} samples by this static-shape checkpoint; "
                f"got {context_steps} samples."
            )
            raise ValueError(msg)
        if not 0 < context_steps <= metadata.context_length:
            msg = f"context_length must be positive and at most {metadata.context_length} samples; got {context_steps}."
            raise ValueError(msg)
        if context_steps % self._patch_size:
            msg = f"context_length must be a whole number of {self._patch_size}-sample patches; got {context_steps}."
            raise ValueError(msg)

        lead = self.max_horizon.value
        if lead % resolution:
            msg = f"Lead time {lead} must be a whole number of {metadata.resolution_minutes}-minute samples."
            raise ValueError(msg)
        horizon = resolution * self.horizon_steps
        if metadata.static_shapes and lead >= horizon:
            msg = f"Lead time {lead} must be shorter than the {horizon} horizon of this static-shape checkpoint."
            raise ValueError(msg)
        if self.horizon_steps > metadata.max_horizon_length:
            msg = (
                f"Lead time {lead} needs a {self.horizon_steps}-sample horizon, above the checkpoint maximum of "
                f"{metadata.max_horizon_length} samples."
            )
            raise ValueError(msg)
        return self

    @property
    def _patch_size(self) -> int:
        return self.backend.metadata.output_patch_size

    @property
    def context_steps(self) -> int:
        """Context window in samples at the checkpoint resolution."""
        if self.hyperparams.context_length is None:
            return self.backend.metadata.context_length
        return self.hyperparams.context_length // timedelta(minutes=self.backend.metadata.resolution_minutes)

    @property
    def horizon_steps(self) -> int:
        """Forecast window in samples at the checkpoint resolution.

        Static checkpoints always emit their frozen horizon. Dynamic checkpoints emit the smallest whole
        number of output patches that is strictly longer than the lead time, so the lead time stays strictly
        inside the window (the forecast range is inclusive of the lead time).
        """
        metadata = self.backend.metadata
        if metadata.static_shapes:
            return metadata.horizon_length
        lead_steps = self.max_horizon.value // timedelta(minutes=metadata.resolution_minutes)
        return (lead_steps // self._patch_size + 1) * self._patch_size

    @property
    @override
    def hparams(self) -> Chronos2HyperParams:
        return self.hyperparams

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: ForecastInputDataset, data_val: ForecastInputDataset | None = None) -> None:
        """Fit the forecaster.

        Chronos-2 is pretrained and zero-shot, so there is nothing to fit. The
        method exists only to satisfy the forecaster contract.

        Args:
            data: Unused training data.
            data_val: Unused validation data.
        """

    @override
    def predict(self, data: ForecastInputDataset) -> ForecastDataset:
        """Forecast a single series.

        Args:
            data: Input dataset whose target history provides the model context.

        Returns:
            Probabilistic forecast for the requested quantiles and horizon.
        """
        return self._forecast([data])[0]

    @override
    def predict_batch(self, data: list[ForecastInputDataset]) -> BatchResult[ForecastDataset]:
        """Forecast a batch of series, in a single backend call where the checkpoint allows.

        A static-shape checkpoint has every graph axis frozen, so one backend call
        takes exactly one window (a target row plus ``max_covariates`` covariate
        rows). For such a checkpoint a batch of more than one input is forecast one
        window per backend call, and a warning is logged the first time this
        happens on this forecaster. A dynamic-shape checkpoint forecasts the whole
        batch in a single backend call.

        Args:
            data: Input datasets to forecast. Each provides its own target
                history and forecast start.

        Returns:
            One forecast per input dataset, in the same order.
        """
        results: BatchResult[ForecastDataset] = []
        if self.backend.metadata.static_shapes and len(data) > 1:
            if not self._warned_static_shapes:
                self._warned_static_shapes = True
                logger.warning(
                    "Checkpoint has static shapes, so predict_batch runs one window per backend call. "
                    "A DYNAMIC checkpoint can batch windows, but on macOS it cannot use the CoreML provider."
                )
            for item in data:
                results.extend(self._forecast([item]))
            return results
        results.extend(self._forecast(data))
        return results

    def _forecast(self, batch: list[ForecastInputDataset]) -> list[ForecastDataset]:
        """Run the backend once over *batch* and post-process each forecast.

        Each series contributes a target row plus one row per covariate, all
        sharing a ``group_id``. After inference, each series' target row is
        sliced back out of the batched output.

        Args:
            batch: Input datasets to forecast.

        Returns:
            One forecast dataset per input, in the same order.
        """
        inputs, target_indices = self._build_inputs(batch)
        outputs = self.backend.run(inputs)
        predictions = np.asarray(outputs[self.backend.metadata.output_name])
        return [
            self._build_forecast(data, predictions[target_index])
            for data, target_index in zip(batch, target_indices, strict=True)
        ]

    def _build_inputs(self, batch: list[ForecastInputDataset]) -> tuple[dict[str, np.ndarray], list[int]]:
        """Assemble the batched model input tensors for a batch of series.

        Each series becomes a matrix of ``target + covariate`` rows over one
        ``context + horizon`` grid; the matrices are concatenated along the row
        (batch) axis and split once into the context and future blocks. Rows of a
        series share a ``group_id`` so Chronos-2 attends across the group. The
        target row's future is exactly what the model predicts, so it is blanked
        out.

        Args:
            batch: Input datasets to forecast.

        Returns:
            A tuple of the input mapping (``context``, ``attention_mask``,
            ``group_ids``, ``future_covariates``, ``future_covariates_mask``)
            and the output-row index of each series' target row.
        """
        context_length = self.context_steps
        horizon_length = self.horizon_steps
        max_covariates = self.backend.metadata.max_covariates

        matrices: list[np.ndarray] = []
        group_ids: list[int] = []
        target_indices: list[int] = []
        for group_id, data in enumerate(batch):
            target_indices.append(len(group_ids))
            matrix = self._build_group_matrix(data, context_length, horizon_length, max_covariates)
            matrices.append(matrix)
            group_ids.extend([group_id] * matrix.shape[0])

        values, mask = zero_fill_with_mask(np.concatenate(matrices))

        # The target row's future is exactly what the model predicts: blank it out.
        values[target_indices, context_length:] = np.float32(0.0)
        mask[target_indices, context_length:] = np.float32(0.0)

        inputs = {
            "context": values[:, :context_length],
            "attention_mask": mask[:, :context_length],
            "group_ids": np.asarray(group_ids, dtype=np.int64),
            "future_covariates": values[:, context_length:],
            "future_covariates_mask": mask[:, context_length:],
        }
        return inputs, target_indices

    @staticmethod
    def _build_group_matrix(
        data: ForecastInputDataset,
        context_length: int,
        horizon_length: int,
        max_covariates: int | None,
    ) -> np.ndarray:
        """Build the ``target + covariate`` matrix for a single series group.

        The target and every covariate column are reindexed onto one grid that
        spans the context window and the forecast horizon. Row 0 is the target;
        each remaining row is a covariate. Missing timestamps stay ``NaN`` here -
        the caller turns them into zeros plus a mask.

        When ``max_covariates`` is set the checkpoint froze its covariate axis, so
        the row count must be exactly ``1 + max_covariates``: a series with fewer
        covariates is padded with all-``NaN`` rows (masked out downstream, so they
        do not affect the forecast) and one with more is rejected, turning what
        would be an opaque ONNX Runtime shape error into a clear message.

        Args:
            data: Input dataset providing the target and covariate columns.
            context_length: Number of context steps the model consumes.
            horizon_length: Frozen forecast horizon the model emits.
            max_covariates: Frozen covariate-row count, or ``None`` when the
                covariate axis is dynamic and no padding is needed.

        Returns:
            Matrix of shape ``(n_rows, context_length + horizon_length)``, target
            row first, where ``n_rows`` is ``1 + max_covariates`` when the axis is
            frozen.

        Raises:
            ValueError: If the series has more covariates than the frozen
                ``max_covariates`` axis can hold.
        """
        columns = [data.target_column, *(name for name in data.feature_names if name != data.target_column)]
        forecast_start = pd.Timestamp(data.forecast_start)
        index = pd.date_range(
            start=forecast_start - context_length * data.sample_interval,
            periods=context_length + horizon_length,
            freq=data.sample_interval,
        )
        matrix = data.data[columns].reindex(index).to_numpy(dtype=np.float32).T
        if max_covariates is None:
            return matrix

        n_covariates = matrix.shape[0] - 1
        if n_covariates > max_covariates:
            msg = (
                f"Series has {n_covariates} covariates but the checkpoint's covariate axis is frozen at "
                f"{max_covariates}; drop covariates or use a dynamic-shape checkpoint."
            )
            raise ValueError(msg)
        if n_covariates < max_covariates:
            padding = np.full((max_covariates - n_covariates, matrix.shape[1]), np.nan, dtype=np.float32)
            matrix = np.concatenate([matrix, padding])
        return matrix

    def _build_forecast(self, data: ForecastInputDataset, predictions: np.ndarray) -> ForecastDataset:
        """Post-process one series' raw quantile predictions into a dataset.

        Args:
            data: Input dataset the prediction was produced for.
            predictions: Raw model output of shape ``(n_native_quantiles, horizon)``.

        Returns:
            Forecast dataset sliced to the requested horizon and resampled onto
            the requested quantiles.
        """
        native = predictions.T  # (horizon, n_native_quantiles)

        forecast_index = data.create_forecast_range(self.max_horizon)
        steps = min(len(forecast_index), native.shape[0])
        forecast_index = forecast_index[:steps]

        resampled = interpolate_quantiles(
            native[:steps],
            self.backend.metadata.native_quantiles,
            self.quantiles,
        )
        return ForecastDataset.from_quantile_predictions(
            predictions=resampled,
            index=forecast_index,
            quantiles=self.quantiles,
            sample_interval=data.sample_interval,
            target_column=data.target_column,
        )


__all__ = [
    "Chronos2Forecaster",
    "Chronos2HyperParams",
]
