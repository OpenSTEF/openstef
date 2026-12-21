# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Shared building blocks for the Chronos forecasters.

Chronos-2 and Chronos-3 pack the same ``target + covariate`` rows onto one ``context + horizon`` grid, derive the
same window lengths from checkpoint metadata and resample the same native quantile grid. :class:`ChronosEngine`
holds that shared logic. Each forecaster creates its own engine for its backend and adds only what differs: its
extra model inputs and its family guard. Users who need different behaviour subclass a forecaster and override its
public methods.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
from pydantic import Field

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.mixins.predictor import HyperParams
from openstef_core.types import LeadTime, Quantile
from openstef_core.utils.numpy import interpolate_quantiles, zero_fill_with_mask
from openstef_foundation_models.inference.backend import InferenceBackend


class ChronosHyperParams(HyperParams):
    """Hyperparameters shared by the Chronos forecasters.

    The checkpoints are pretrained and zero-shot, so the only setting is the context window. The forecast window
    follows the lead times.
    """

    context_length: timedelta | None = Field(
        default=None,
        gt=timedelta(0),
        description="History length before the forecast start. Defaults to the checkpoint context. "
        "Must be a whole number of output patches at the checkpoint resolution.",
    )


class ChronosEngine:
    """Model-agnostic Chronos pre- and post-processing bound to one inference backend.

    Each Chronos forecaster creates an engine for its backend and delegates window checks, input assembly and
    output postprocessing to it. The engine holds no family-specific behaviour; the forecasters decide which of
    these steps to call and what to add on top.
    """

    def __init__(self, backend: InferenceBackend) -> None:
        """Bind the engine to the backend whose checkpoint it prepares inputs for.

        Args:
            backend: Backend wrapping the resolved Chronos checkpoint.
        """
        self.backend = backend

    def check_family(self, expected: str) -> None:
        """Reject a checkpoint whose inputs this forecaster family does not build.

        Args:
            expected: Model family the forecaster was written for.

        Raises:
            ValueError: If the checkpoint's ``model_family`` differs from ``expected``.
        """
        metadata = self.backend.metadata
        if metadata.model_family != expected:
            msg = f"Checkpoint model family {metadata.model_family!r} does not match the {expected!r} forecaster."
            raise ValueError(msg)

    def text_embed_dim(self) -> int:
        """Return the text-slot width of a checkpoint that accepts text inputs.

        Returns:
            Width of each text-embedding slot.

        Raises:
            ValueError: If the checkpoint declares no text inputs.
        """
        metadata = self.backend.metadata
        if metadata.text_embed_dim is None:
            msg = f"Checkpoint {metadata.model_family!r} declares no text inputs; text_embed_dim is unset."
            raise ValueError(msg)
        return metadata.text_embed_dim

    def context_steps(self, context_length: timedelta | None) -> int:
        """Context window in samples at the checkpoint resolution.

        Args:
            context_length: Optional context override; ``None`` uses the checkpoint context.

        Returns:
            Number of context samples.
        """
        metadata = self.backend.metadata
        if context_length is None:
            return metadata.context_length
        return context_length // timedelta(minutes=metadata.resolution_minutes)

    def horizon_steps(self, max_horizon: timedelta) -> int:
        """Forecast window in samples at the checkpoint resolution.

        Static checkpoints always emit their frozen horizon. Dynamic checkpoints emit the smallest whole number of
        output patches that is strictly longer than the lead time, so the lead time stays strictly inside the window
        (the forecast range is inclusive of the lead time).

        Args:
            max_horizon: Longest lead time the forecaster must cover.

        Returns:
            Number of horizon samples.
        """
        metadata = self.backend.metadata
        if metadata.static_shapes:
            return metadata.horizon_length
        lead_steps = max_horizon // timedelta(minutes=metadata.resolution_minutes)
        patch = metadata.output_patch_size
        return (lead_steps // patch + 1) * patch

    def check_window(self, context_length: timedelta | None, max_horizon: timedelta) -> None:
        """Reject context overrides and lead times that the checkpoint cannot serve.

        Static-shape checkpoints freeze both windows, so the context must match the checkpoint and every lead time
        must be shorter than the frozen horizon. Dynamic checkpoints derive the horizon from the lead times and reject
        any lead time whose horizon exceeds the checkpoint maximum.

        Args:
            context_length: Optional context override; ``None`` uses the checkpoint context.
            max_horizon: Longest lead time the forecaster must cover.

        Raises:
            ValueError: If the context is not a whole number of samples, differs from the frozen size of a static
                checkpoint, or exceeds the checkpoint maximum; if the context is not a whole number of output
                patches; if a lead time is not a whole number of samples; if a lead time is not strictly shorter than
                a static checkpoint horizon; or if a lead time needs a horizon above the checkpoint maximum.
        """
        metadata = self.backend.metadata
        resolution = timedelta(minutes=metadata.resolution_minutes)
        if context_length is not None and context_length % resolution:
            msg = (
                f"context_length must be a whole number of {metadata.resolution_minutes}-minute samples; "
                f"got {context_length}."
            )
            raise ValueError(msg)

        context = self.context_steps(context_length)
        if metadata.static_shapes and context != metadata.context_length:
            msg = (
                f"context_length is frozen to {metadata.context_length} samples by this static-shape checkpoint; "
                f"got {context} samples."
            )
            raise ValueError(msg)
        if not 0 < context <= metadata.context_length:
            msg = f"context_length must be positive and at most {metadata.context_length} samples; got {context}."
            raise ValueError(msg)
        if context % metadata.output_patch_size:
            msg = (
                f"context_length must be a whole number of {metadata.output_patch_size}-sample patches; got {context}."
            )
            raise ValueError(msg)

        if max_horizon % resolution:
            msg = f"Lead time {max_horizon} must be a whole number of {metadata.resolution_minutes}-minute samples."
            raise ValueError(msg)
        horizon = self.horizon_steps(max_horizon)
        if metadata.static_shapes and max_horizon >= resolution * horizon:
            msg = (
                f"Lead time {max_horizon} must be shorter than the {resolution * horizon} horizon of this "
                "static-shape checkpoint."
            )
            raise ValueError(msg)
        if horizon > metadata.max_horizon_length:
            msg = (
                f"Lead time {max_horizon} needs a {horizon}-sample horizon, above the checkpoint maximum of "
                f"{metadata.max_horizon_length} samples."
            )
            raise ValueError(msg)

    def group_matrix(self, data: ForecastInputDataset, context_length: int, horizon_length: int) -> np.ndarray:
        """Build the ``target + covariate`` matrix for a single series group.

        The target and every covariate column are reindexed onto one grid that spans the context window and the
        forecast horizon. Row 0 is the target; each remaining row is a covariate. Missing timestamps stay ``NaN``
        here; :meth:`build_inputs` turns them into zeros plus a mask.

        When the checkpoint froze its covariate axis (``max_covariates``), the row count must be exactly
        ``1 + max_covariates``: a series with fewer covariates is padded with all-``NaN`` rows (masked out downstream,
        so they do not affect the forecast) and one with more is rejected, turning what would be an opaque ONNX Runtime
        shape error into a clear message.

        Args:
            data: Input dataset providing the target and covariate columns.
            context_length: Number of context steps the model consumes.
            horizon_length: Frozen forecast horizon the model emits.

        Returns:
            Matrix of shape ``(n_rows, context_length + horizon_length)``, target row first, where ``n_rows`` is
            ``1 + max_covariates`` when the axis is frozen.

        Raises:
            ValueError: If the series has more covariates than the frozen ``max_covariates`` axis can hold.
        """
        max_covariates = self.backend.metadata.max_covariates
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

    def build_inputs(
        self, batch: list[ForecastInputDataset], context_length: int, horizon_length: int
    ) -> tuple[dict[str, np.ndarray], list[int]]:
        """Assemble the Chronos input tensors shared by every family for a batch of series.

        Each series becomes a matrix of ``target + covariate`` rows over one ``context + horizon`` grid; the matrices
        are concatenated along the row axis and split once into the context and future blocks. Rows of a series share
        a ``group_id`` so the model attends across the group. The target row's future is what the model predicts, so
        it is blanked out.

        Args:
            batch: Input datasets to forecast.
            context_length: Number of context steps the model consumes.
            horizon_length: Number of horizon steps the model emits.

        Returns:
            The input mapping (``context``, ``attention_mask``, ``group_ids``, ``future_covariates``,
            ``future_covariates_mask``) and the output-row index of each series' target row.
        """
        matrices: list[np.ndarray] = []
        group_ids: list[int] = []
        target_indices: list[int] = []
        for group_id, data in enumerate(batch):
            target_indices.append(len(group_ids))
            matrix = self.group_matrix(data, context_length, horizon_length)
            matrices.append(matrix)
            group_ids.extend([group_id] * matrix.shape[0])

        values, mask = zero_fill_with_mask(np.concatenate(matrices))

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

    def build_forecast(
        self,
        data: ForecastInputDataset,
        predictions: np.ndarray,
        *,
        quantiles: list[Quantile],
        max_horizon: LeadTime,
    ) -> ForecastDataset:
        """Post-process one series' raw quantile predictions into a dataset.

        Args:
            data: Input dataset the prediction was produced for.
            predictions: Raw model output of shape ``(n_native_quantiles, horizon)``.
            quantiles: Quantiles requested by the forecaster.
            max_horizon: Longest lead time the forecaster must cover.

        Returns:
            Forecast dataset sliced to the requested horizon and resampled onto the requested quantiles.
        """
        metadata = self.backend.metadata
        native = predictions.T  # (horizon, n_native_quantiles)

        forecast_index = data.create_forecast_range(max_horizon)
        steps = min(len(forecast_index), native.shape[0])
        forecast_index = forecast_index[:steps]

        resampled = interpolate_quantiles(native[:steps], metadata.native_quantiles, quantiles)
        return ForecastDataset.from_quantile_predictions(
            predictions=resampled,
            index=forecast_index,
            quantiles=quantiles,
            sample_interval=data.sample_interval,
            target_column=data.target_column,
        )

    def predict_targets(
        self,
        batch: list[ForecastInputDataset],
        inputs: dict[str, np.ndarray],
        target_indices: list[int],
        *,
        quantiles: list[Quantile],
        max_horizon: LeadTime,
    ) -> list[ForecastDataset]:
        """Run the backend once over a batch and post-process each series' target row.

        Args:
            batch: Input datasets the inputs were built from, in order.
            inputs: Model input tensors, keyed by the checkpoint's input names.
            target_indices: Output-row index of each series' target row.
            quantiles: Quantiles requested by the forecaster.
            max_horizon: Longest lead time the forecaster must cover.

        Returns:
            One forecast dataset per input dataset, in the same order.
        """
        outputs = self.backend.run(inputs)
        predictions = np.asarray(outputs[self.backend.metadata.output_name])
        return [
            self.build_forecast(data, predictions[target_index], quantiles=quantiles, max_horizon=max_horizon)
            for data, target_index in zip(batch, target_indices, strict=True)
        ]


__all__ = [
    "ChronosEngine",
    "ChronosHyperParams",
]
