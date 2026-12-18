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

from typing import ClassVar, Self, override

import numpy as np
from pydantic import Field, PrivateAttr, model_validator

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.mixins.predictor import BatchResult
from openstef_foundation_models.inference.backend import InferenceBackend
from openstef_foundation_models.models.forecasting.chronos.common import ChronosEngine, ChronosHyperParams
from openstef_models.models.forecasting.forecaster import Forecaster


class Chronos2HyperParams(ChronosHyperParams):
    """Hyperparameters for :class:`Chronos2Forecaster`."""


class Chronos2Forecaster(Forecaster):
    """Zero-shot probabilistic forecaster backed by a Chronos-2 checkpoint.

    The forecaster composes an :class:`InferenceBackend` (built once and reused
    across an entire backtest) and translates between OpenSTEF datasets and the
    model's tensor interface. Prediction is batch-first: :meth:`predict_batch`
    runs the backend once over a stack of series and :meth:`predict` is a
    batch-of-one wrapper.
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
        description="Chronos-2 runs a whole batch of series in a single backend call.",
    )

    _engine: ChronosEngine = PrivateAttr()

    @override
    def model_post_init(self, _context: object, /) -> None:
        # Pydantic runs this before the after-validators below, so the engine exists when they check the checkpoint.
        self._engine = ChronosEngine(self.backend)

    @model_validator(mode="after")
    def check_checkpoint_compatibility(self) -> Self:
        """Reject context overrides and lead times that the checkpoint cannot serve.

        Static-shape checkpoints freeze both windows, so the context must match the checkpoint and every lead
        time must be shorter than the frozen horizon. Dynamic checkpoints derive the horizon from the lead times
        and reject any lead time whose horizon exceeds the checkpoint maximum.

        Raises:
            ValueError: If the checkpoint is not a Chronos-2 checkpoint, or fails the window checks.
        """
        self._engine.check_family("chronos2")
        self._engine.check_window(self.hyperparams.context_length, self.max_horizon.value)
        return self

    @property
    def context_steps(self) -> int:
        """Context window in samples at the checkpoint resolution."""
        return self._engine.context_steps(self.hyperparams.context_length)

    @property
    def horizon_steps(self) -> int:
        """Forecast window in samples at the checkpoint resolution."""
        return self._engine.horizon_steps(self.max_horizon.value)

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
        return self.forecast([data])[0]

    @override
    def predict_batch(self, data: list[ForecastInputDataset]) -> BatchResult[ForecastDataset]:
        """Forecast a batch of series in a single backend call.

        Args:
            data: Input datasets to forecast. Each provides its own target
                history and forecast start.

        Returns:
            One forecast per input dataset, in the same order.
        """
        results: BatchResult[ForecastDataset] = []
        results.extend(self.forecast(data))
        return results

    def forecast(self, batch: list[ForecastInputDataset]) -> list[ForecastDataset]:
        """Run the backend once over *batch* and post-process each forecast.

        Each series contributes a target row plus one row per covariate, all
        sharing a ``group_id``. After inference, each series' target row is
        sliced back out of the batched output.

        Args:
            batch: Input datasets to forecast.

        Returns:
            One forecast dataset per input, in the same order.
        """
        inputs, target_indices = self.build_inputs(batch)
        return self._engine.predict_targets(
            batch,
            inputs,
            target_indices,
            quantiles=self.quantiles,
            max_horizon=self.max_horizon,
        )

    def build_inputs(self, batch: list[ForecastInputDataset]) -> tuple[dict[str, np.ndarray], list[int]]:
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
        return self._engine.build_inputs(batch, self.context_steps, self.horizon_steps)


__all__ = [
    "Chronos2Forecaster",
    "Chronos2HyperParams",
]
