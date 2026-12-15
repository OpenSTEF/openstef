# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for :class:`Chronos3Forecaster`.

The backend is the recording stub from the Chronos-2 tests, so these tests cover the Chronos-3 specifics: the
family guard, the required text embedding width, and the empty text slots fed to the graph.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from openstef_core.types import LeadTime, Quantile
from openstef_foundation_models.models.checkpoint import CheckpointMetadata
from openstef_foundation_models.models.forecasting import Chronos3Forecaster
from tests.unit.models.forecasting.test_chronos2_forecaster import (
    CONTEXT_LENGTH,
    HORIZON_PATCHES,
    NATIVE_QUANTILES,
    OUTPUT_PATCH_SIZE,
    RecordingBackend,
    _make_input,
)

TEXT_EMBED_DIM = 1024
CHRONOS3_INPUT_NAMES = [
    "context",
    "group_ids",
    "attention_mask",
    "future_covariates",
    "future_covariates_mask",
    "text_embeds",
    "text_mask",
]


def _metadata(**overrides: object) -> CheckpointMetadata:
    fields: dict[str, object] = {
        "model_family": "chronos3",
        "input_names": CHRONOS3_INPUT_NAMES,
        "output_name": "quantile_preds",
        "native_quantiles": NATIVE_QUANTILES,
        "context_length": CONTEXT_LENGTH,
        "output_patch_size": OUTPUT_PATCH_SIZE,
        "horizon_patches": HORIZON_PATCHES,
        "resolution_minutes": 15,
        "text_embed_dim": TEXT_EMBED_DIM,
    }
    fields.update(overrides)
    return CheckpointMetadata.model_validate(fields)


def _forecaster(backend: RecordingBackend) -> Chronos3Forecaster:
    return Chronos3Forecaster(
        backend=backend,
        quantiles=[Quantile(0.1), Quantile(0.5), Quantile(0.9)],
        horizons=[LeadTime.from_string("PT2H")],
    )


def test_chronos3_forecaster_rejects_chronos2_checkpoint() -> None:
    """A Chronos-2 checkpoint must not be served by the Chronos-3 forecaster."""
    # Arrange
    backend = RecordingBackend(_metadata(model_family="chronos2"))

    # Act & Assert
    with pytest.raises(ValidationError, match="does not match the 'chronos3' forecaster"):
        _forecaster(backend)


def test_chronos3_forecaster_rejects_checkpoint_without_text_embed_dim() -> None:
    """A Chronos-3 checkpoint without a declared text embedding width cannot build the text slots."""
    # Arrange
    backend = RecordingBackend(_metadata(text_embed_dim=None))

    # Act & Assert
    with pytest.raises(ValidationError, match="text_embed_dim"):
        _forecaster(backend)


def test_chronos3_forecaster_feeds_empty_text_slot_with_declared_width() -> None:
    """Every row gets one masked text slot of the checkpoint's embedding width, so the forecast has no text."""
    # Arrange
    backend = RecordingBackend(_metadata())
    forecaster = _forecaster(backend)
    data = _make_input()

    # Act
    forecaster.predict(data)

    # Assert
    assert backend.last_inputs is not None
    rows = backend.last_inputs["context"].shape[0]
    text_embeds = backend.last_inputs["text_embeds"]
    text_mask = backend.last_inputs["text_mask"]
    # Shape check: one text slot per row, embedded at the checkpoint width.
    assert text_embeds.shape == (rows, 1, TEXT_EMBED_DIM)
    assert text_mask.shape == (rows, 1)
    assert text_embeds.dtype == np.float32
    assert text_mask.dtype == np.float32
    # Masked slots mean the graph ignores the text, so both inputs must be all zero.
    assert not text_embeds.any()
    assert not text_mask.any()


def test_chronos3_forecaster_returns_forecast_through_shared_pipeline() -> None:
    """Chronos-3 predictions use the shared Chronos postprocessing: quantile columns and the requested horizon."""
    # Arrange
    backend = RecordingBackend(_metadata())
    forecaster = _forecaster(backend)
    data = _make_input()

    # Act
    result = forecaster.predict(data)

    # Assert
    assert {"quantile_P10", "quantile_P50", "quantile_P90"}.issubset(result.data.columns)
    # The stub ramp maps native levels 0.1 / 0.5 / 0.9 to 20 / 100 / 180, so these hold only if the
    # forecast went through the shared quantile mapping.
    assert (result.data["quantile_P10"] == 20.0).all()
    assert (result.data["quantile_P50"] == 100.0).all()
    assert (result.data["quantile_P90"] == 180.0).all()
