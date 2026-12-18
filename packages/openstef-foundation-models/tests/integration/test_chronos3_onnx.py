# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Integration tests running an exported Chronos-3 ONNX checkpoint.

These run the real ONNX graph through the backend and the Chronos-3 forecaster. The artifact is large and built
outside the repository, so the tests are marked ``slow`` + ``integration`` and skip unless the environment variable
``OPENSTEF_CHRONOS3_ONNX`` points at the ``.onnx`` file. Its ``.metadata.json`` sits next to it.
"""

import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.types import LeadTime, Quantile
from openstef_foundation_models.inference.onnx_backend import OnnxBackend
from openstef_foundation_models.models.checkpoint import CheckpointMetadata, LocalCheckpoint
from openstef_foundation_models.models.forecasting import Chronos3Forecaster

pytestmark = [pytest.mark.slow, pytest.mark.integration]

SAMPLE_INTERVAL = timedelta(minutes=15)
QUANTILES = [Quantile(0.1), Quantile(0.5), Quantile(0.9)]
HORIZON = LeadTime.from_string("PT24H")


@pytest.fixture(scope="module")
def chronos3_artifact() -> Path:
    """Resolve the Chronos-3 ONNX weights from the environment, skipping when unset."""
    value = os.environ.get("OPENSTEF_CHRONOS3_ONNX")
    if not value:
        pytest.skip("Set OPENSTEF_CHRONOS3_ONNX to an exported Chronos-3 .onnx file to run these tests.")
    path = Path(value)
    if not path.is_file():
        pytest.skip(f"Chronos-3 ONNX artifact not found at {path}.")
    return path


@pytest.fixture(scope="module")
def chronos3_metadata(chronos3_artifact: Path) -> CheckpointMetadata:
    """Metadata written next to the weights by the exporter."""
    return CheckpointMetadata.model_validate_json(
        chronos3_artifact.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def onnx_backend(chronos3_artifact: Path) -> OnnxBackend:
    """One ONNX backend shared by the module (loading the graph is slow)."""
    return OnnxBackend.from_checkpoint(LocalCheckpoint(path=chronos3_artifact).resolve())


def _make_input(periods: int, *, start: str = "2025-01-01") -> ForecastInputDataset:
    """Build a daily-seasonal load history whose forecast starts right after the last sample."""
    index = pd.date_range(start, periods=periods, freq=SAMPLE_INTERVAL)
    steps_per_day = int(timedelta(days=1) / SAMPLE_INTERVAL)
    load = 100.0 + 30.0 * np.sin(2 * np.pi * np.arange(periods) / steps_per_day)
    frame = pd.DataFrame({"load": load}, index=index)
    return ForecastInputDataset(
        data=frame,
        sample_interval=SAMPLE_INTERVAL,
        target_column="load",
        forecast_start=index[-1].to_pydatetime() + SAMPLE_INTERVAL,
    )


def test_onnx_backend_declares_chronos3_text_inputs(
    onnx_backend: OnnxBackend, chronos3_metadata: CheckpointMetadata
) -> None:
    """The exported graph is a Chronos-3 graph with the masked text slot inputs the forecaster feeds."""
    # Assert
    assert onnx_backend.metadata.model_family == "chronos3"
    assert onnx_backend.metadata.text_embed_dim == chronos3_metadata.text_embed_dim
    assert {"text_embeds", "text_mask"}.issubset(onnx_backend.metadata.input_names)


def test_chronos3_forecaster_produces_ordered_quantiles(onnx_backend: OnnxBackend) -> None:
    """A single-series forecast from the real graph is finite and its quantiles are ordered."""
    # Arrange
    context = onnx_backend.metadata.context_length
    forecaster = Chronos3Forecaster(backend=onnx_backend, quantiles=QUANTILES, horizons=[HORIZON])
    data = _make_input(periods=context + 96)

    # Act
    result = forecaster.predict(data)

    # Assert
    values = result.data[["quantile_P10", "quantile_P50", "quantile_P90"]].to_numpy()
    assert np.isfinite(values).all()
    # Quantiles must not cross: the 10th percentile never exceeds the median or the 90th.
    assert (values[:, 0] <= values[:, 1]).all()
    assert (values[:, 1] <= values[:, 2]).all()


def test_chronos3_predict_batch_matches_individual_predicts(onnx_backend: OnnxBackend) -> None:
    """Batching several series returns the same forecasts as predicting each one alone."""
    # Arrange
    context = onnx_backend.metadata.context_length
    forecaster = Chronos3Forecaster(backend=onnx_backend, quantiles=QUANTILES, horizons=[HORIZON])
    inputs = [
        _make_input(periods=context + 96, start="2025-01-01"),
        _make_input(periods=context + 96, start="2025-03-01"),
    ]

    # Act
    batched = forecaster.predict_batch(inputs)
    individual = [forecaster.predict(data) for data in inputs]

    # Assert
    for batch_result, single_result in zip(batched, individual, strict=True):
        # A PredictError in the batch would otherwise surface as an unreadable attribute error.
        assert isinstance(batch_result, ForecastDataset), f"batch prediction failed: {batch_result}"
        np.testing.assert_allclose(
            batch_result.data[["quantile_P10", "quantile_P50", "quantile_P90"]].to_numpy(),
            single_result.data[["quantile_P10", "quantile_P50", "quantile_P90"]].to_numpy(),
            rtol=1e-4,
            atol=1e-3,
        )
