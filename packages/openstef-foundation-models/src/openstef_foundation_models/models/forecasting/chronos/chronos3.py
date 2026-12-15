# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Chronos-3 foundation-model forecaster.

:class:`Chronos3Forecaster` follows the same contract as
:class:`~openstef_foundation_models.models.forecasting.chronos.chronos2.Chronos2Forecaster`
and shares its preprocessing and postprocessing through
:mod:`~openstef_foundation_models.models.forecasting.chronos.common`. The Chronos-3 specifics are:

- The family guard, which requires a Chronos-3 checkpoint that declares a text embedding width.
- Two extra model inputs, ``text_embeds`` and ``text_mask``. Text steering is not wired up yet, so every
  text slot is empty: the mask is zero and the embeddings are zeros. The exported graph treats masked slots as
  absent, so the forecast equals the no-text forecast.
"""

from typing import ClassVar, Self, override

import numpy as np
from pydantic import Field, PrivateAttr, model_validator

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.mixins.predictor import BatchResult
from openstef_foundation_models.inference.backend import InferenceBackend
from openstef_foundation_models.models.forecasting.chronos.common import ChronosEngine, ChronosHyperParams
from openstef_models.models.forecasting.forecaster import Forecaster


class Chronos3HyperParams(ChronosHyperParams):
    """Hyperparameters for :class:`Chronos3Forecaster`."""


class Chronos3Forecaster(Forecaster):
    """Zero-shot probabilistic forecaster backed by a Chronos-3 checkpoint.

    Batching and the backend contract match :class:`Chronos2Forecaster`. The forecaster also feeds the empty
    text slots that the Chronos-3 graph requires.
    """

    HyperParams: ClassVar[type[Chronos3HyperParams]] = Chronos3HyperParams

    backend: InferenceBackend = Field(
        description="Execution backend wrapping the resolved Chronos-3 checkpoint.",
    )
    hyperparams: Chronos3HyperParams = Field(
        default_factory=Chronos3HyperParams,
        description="Inference hyperparameters: optional context window override.",
    )
    supports_batching: bool = Field(
        default=True,
        description="Chronos-3 runs a whole batch of series in a single backend call.",
    )

    _engine: ChronosEngine = PrivateAttr()

    @override
    def model_post_init(self, _context: object, /) -> None:
        # Pydantic runs this before the after-validators below, so the engine exists when they check the checkpoint.
        self._engine = ChronosEngine(self.backend)

    @model_validator(mode="after")
    def check_checkpoint_compatibility(self) -> Self:
        """Reject checkpoints that are not Chronos-3 or cannot serve the configured windows.

        Raises:
            ValueError: If the checkpoint is not a Chronos-3 checkpoint, declares no text embedding width, or
                fails the window checks shared with Chronos-2.
        """
        self._engine.check_family("chronos3")
        self._engine.text_embed_dim()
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
    def hparams(self) -> Chronos3HyperParams:
        return self.hyperparams

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: ForecastInputDataset, data_val: ForecastInputDataset | None = None) -> None:
        """Fit the forecaster.

        Chronos-3 is pretrained and zero-shot, so there is nothing to fit. The method exists only to satisfy the
        forecaster contract.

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
            data: Input datasets to forecast. Each provides its own target history and forecast start.

        Returns:
            One forecast per input dataset, in the same order.
        """
        results: BatchResult[ForecastDataset] = []
        results.extend(self.forecast(data))
        return results

    def forecast(self, batch: list[ForecastInputDataset]) -> list[ForecastDataset]:
        """Run the backend once over *batch* and post-process each forecast.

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
        """Assemble the batched model input tensors, including the empty text slots.

        The text batch dimension equals the number of context rows, because the exported graph
        takes text inputs per row. Each row gets one empty slot.

        Args:
            batch: Input datasets to forecast.

        Returns:
            A tuple of the input mapping (the shared grouped inputs plus ``text_embeds`` and ``text_mask``)
            and the output-row index of each series' target row.
        """
        inputs, target_indices = self._engine.build_inputs(batch, self.context_steps, self.horizon_steps)
        rows = inputs["context"].shape[0]
        inputs["text_embeds"] = np.zeros((rows, 1, self._engine.text_embed_dim()), dtype=np.float32)
        inputs["text_mask"] = np.zeros((rows, 1), dtype=np.float32)
        return inputs, target_indices


__all__ = [
    "Chronos3Forecaster",
    "Chronos3HyperParams",
]
