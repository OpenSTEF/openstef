# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for :class:`Chronos2Forecaster`.

The inference backend is replaced with a small recording stub so the tests
exercise the forecaster's pre- and post-processing without ONNX Runtime or any
checkpoint artifact.
"""

import logging
from collections.abc import Mapping
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from openstef_core.datasets.validated_datasets import ForecastDataset, ForecastInputDataset
from openstef_core.types import LeadTime, Quantile
from openstef_foundation_models.models.checkpoint import CheckpointMetadata
from openstef_foundation_models.models.forecasting import Chronos2Forecaster, Chronos2HyperParams

# Chronos-2's native quantile grid (21 levels).
NATIVE_QUANTILES = [
    Quantile(0.01), Quantile(0.05), Quantile(0.1), Quantile(0.15), Quantile(0.2),
    Quantile(0.25), Quantile(0.3), Quantile(0.35), Quantile(0.4), Quantile(0.45),
    Quantile(0.5), Quantile(0.55), Quantile(0.6), Quantile(0.65), Quantile(0.7),
    Quantile(0.75), Quantile(0.8), Quantile(0.85), Quantile(0.9), Quantile(0.95),
    Quantile(0.99),
]  # fmt: skip

CONTEXT_LENGTH = 64
OUTPUT_PATCH_SIZE = 16
HORIZON_PATCHES = 2  # horizon_length = 32 steps
SAMPLE_INTERVAL = timedelta(minutes=15)


class RecordingBackend:
    """A stub :class:`InferenceBackend` that records inputs and returns a ramp.

    The output for each series is a quantile ramp: native level ``i`` maps to a
    constant value of ``i * 10`` across the whole horizon. This makes the
    post-processed quantiles easy to predict by hand.
    """

    def __init__(self, metadata: CheckpointMetadata) -> None:
        self._metadata = metadata
        self.last_inputs: Mapping[str, np.ndarray] | None = None

    @property
    def metadata(self) -> CheckpointMetadata:
        return self._metadata

    def run(self, inputs: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
        self.last_inputs = {key: np.array(value) for key, value in inputs.items()}
        batch_size = inputs["context"].shape[0]
        horizon = self._metadata.horizon_length
        ramp = np.arange(len(NATIVE_QUANTILES), dtype=np.float32) * 10.0
        per_series = np.broadcast_to(ramp[:, None], (len(NATIVE_QUANTILES), horizon))
        return {self._metadata.output_name: np.broadcast_to(per_series, (batch_size, *per_series.shape)).copy()}

    def close(self) -> None:
        pass


@pytest.fixture
def metadata() -> CheckpointMetadata:
    return CheckpointMetadata(
        model_family="chronos2",
        input_names=["context", "group_ids", "attention_mask", "future_covariates", "future_covariates_mask"],
        output_name="quantile_preds",
        native_quantiles=NATIVE_QUANTILES,
        context_length=CONTEXT_LENGTH,
        output_patch_size=OUTPUT_PATCH_SIZE,
        horizon_patches=HORIZON_PATCHES,
        resolution_minutes=15,
    )


@pytest.fixture
def backend(metadata: CheckpointMetadata) -> RecordingBackend:
    return RecordingBackend(metadata)


@pytest.fixture
def forecaster(backend: RecordingBackend) -> Chronos2Forecaster:
    return Chronos2Forecaster(
        backend=backend,
        quantiles=[Quantile(0.1), Quantile(0.5), Quantile(0.9)],
        horizons=[LeadTime.from_string("PT2H")],
    )


def _make_input(periods: int = 100, forecast_offset: int = 80) -> ForecastInputDataset:
    """Build a forecast input with a simple ramp target series.

    Args:
        periods: Total number of timesteps in the series.
        forecast_offset: Index of the forecast start within the series.
    """
    index = pd.date_range("2025-01-01", periods=periods, freq=SAMPLE_INTERVAL)
    frame = pd.DataFrame({"load": np.arange(periods, dtype=float)}, index=index)
    return ForecastInputDataset(
        data=frame,
        sample_interval=SAMPLE_INTERVAL,
        target_column="load",
        forecast_start=index[forecast_offset].to_pydatetime(),
    )


def _make_input_with_covariates(
    covariates: list[str],
    periods: int = 100,
    forecast_offset: int = 80,
) -> ForecastInputDataset:
    """Build a forecast input with a ramp target plus known covariate columns.

    Each covariate spans the full index (history and horizon). Covariate ``c``
    at step ``t`` holds ``t + 1000 * (c_index + 1)`` so values are distinct per
    covariate and easy to verify.

    Args:
        covariates: Names of the covariate columns to add.
        periods: Total number of timesteps in the series.
        forecast_offset: Index of the forecast start within the series.
    """
    index = pd.date_range("2025-01-01", periods=periods, freq=SAMPLE_INTERVAL)
    frame = pd.DataFrame({"load": np.arange(periods, dtype=float)}, index=index)
    for offset, name in enumerate(covariates, start=1):
        frame[name] = np.arange(periods, dtype=float) + 1000.0 * offset
    return ForecastInputDataset(
        data=frame,
        sample_interval=SAMPLE_INTERVAL,
        target_column="load",
        forecast_start=index[forecast_offset].to_pydatetime(),
    )


def test_chronos2_forecaster_is_always_fitted(forecaster: Chronos2Forecaster) -> None:
    """The zero-shot model needs no training, so it is fitted on construction."""
    # Assert
    assert forecaster.is_fitted is True


def test_chronos2_forecaster_fit_is_a_noop(forecaster: Chronos2Forecaster) -> None:
    """Calling fit does not raise and leaves the model fitted."""
    # Act
    forecaster.fit(_make_input())

    # Assert
    assert forecaster.is_fitted is True


def test_predict_returns_requested_quantile_columns(forecaster: Chronos2Forecaster) -> None:
    """The forecast carries exactly the requested quantile columns."""
    # Act
    result = forecaster.predict(_make_input())

    # Assert
    expected = [Quantile(0.1).format(), Quantile(0.5).format(), Quantile(0.9).format()]
    assert list(result.data.columns) == expected


def test_predict_index_starts_at_forecast_start(forecaster: Chronos2Forecaster) -> None:
    """The forecast index begins at the input's forecast start."""
    # Arrange
    data = _make_input()

    # Act
    result = forecaster.predict(data)

    # Assert
    assert result.data.index[0].to_pydatetime() == data.forecast_start


def test_predict_horizon_is_capped_to_requested_lead_time(forecaster: Chronos2Forecaster) -> None:
    """A PT2H horizon at 15-minute resolution yields 9 inclusive steps."""
    # Act
    result = forecaster.predict(_make_input())

    # Assert: range [start, start + 2h] inclusive at 15 min => 9 points
    assert len(result.data) == 9


def test_predict_rejects_lead_time_beyond_model_horizon_length(backend: RecordingBackend) -> None:
    """A lead time longer than the model's horizon window fails at construction instead of being clipped."""
    # Arrange: model horizon is 32 steps (8 h); the lead time PT24H is 96 steps
    # Act / Assert
    with pytest.raises(ValueError, match="above the checkpoint maximum"):
        Chronos2Forecaster(
            backend=backend,
            quantiles=[Quantile(0.5)],
            horizons=[LeadTime.from_string("PT24H")],
        )


def test_predict_resamples_native_quantiles_onto_requested_grid(forecaster: Chronos2Forecaster) -> None:
    """Requested quantiles are interpolated from the native ramp output."""
    # Act
    result = forecaster.predict(_make_input())

    # Assert: native level i -> value i*10. P10 is index 2 (0.1) -> 20,
    # P50 is index 10 (0.5) -> 100, P90 is index 18 (0.9) -> 180.
    np.testing.assert_array_almost_equal(result.data[Quantile(0.1).format()], np.full(9, 20.0))
    np.testing.assert_array_almost_equal(result.data[Quantile(0.5).format()], np.full(9, 100.0))
    np.testing.assert_array_almost_equal(result.data[Quantile(0.9).format()], np.full(9, 180.0))


def test_build_inputs_uses_recent_context_with_full_mask(forecaster: Chronos2Forecaster) -> None:
    """The context is the most recent values before forecast start, fully observed."""
    # Arrange
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)

    # Act
    forecaster.predict(_make_input(periods=100, forecast_offset=80))

    # Assert
    assert backend.last_inputs is not None
    context = backend.last_inputs["context"]
    mask = backend.last_inputs["attention_mask"]
    assert context.shape == (1, CONTEXT_LENGTH)
    # Forecast start is index 80; the last context value is the target at index 79.
    assert context[0, -1] == pytest.approx(79.0)
    # All context values are observed.
    np.testing.assert_array_equal(mask, np.ones((1, CONTEXT_LENGTH), dtype=np.float32))


def test_build_inputs_left_pads_and_masks_short_history(forecaster: Chronos2Forecaster) -> None:
    """A history shorter than the context window is left-padded and masked out."""
    # Arrange: only 10 values before the forecast start
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    data = _make_input(periods=20, forecast_offset=10)

    # Act
    forecaster.predict(data)

    # Assert
    assert backend.last_inputs is not None
    mask = backend.last_inputs["attention_mask"][0]
    context = backend.last_inputs["context"][0]
    # 10 observed values at the end, the rest padded.
    assert mask.sum() == pytest.approx(10.0)
    np.testing.assert_array_equal(mask[-10:], np.ones(10, dtype=np.float32))
    np.testing.assert_array_equal(mask[:-10], np.zeros(CONTEXT_LENGTH - 10, dtype=np.float32))
    # Padded positions are zero-filled.
    np.testing.assert_array_equal(context[:-10], np.zeros(CONTEXT_LENGTH - 10, dtype=np.float32))


def test_predict_batch_runs_backend_once_for_all_series(forecaster: Chronos2Forecaster) -> None:
    """A batch is forecast in a single backend call with sequential group ids."""
    # Arrange
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    batch = [_make_input(), _make_input(forecast_offset=70)]

    # Act
    results = forecaster.predict_batch(batch)

    # Assert
    assert len(results) == 2
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (2, CONTEXT_LENGTH)
    np.testing.assert_array_equal(backend.last_inputs["group_ids"], np.array([0, 1], dtype=np.int64))


def test_predict_batch_preserves_per_series_forecast_start(forecaster: Chronos2Forecaster) -> None:
    """Each batched forecast keeps its own input's forecast start."""
    # Arrange
    first = _make_input(forecast_offset=80)
    second = _make_input(forecast_offset=70)

    # Act
    results = forecaster.predict_batch([first, second])

    # Assert
    first_result, second_result = results
    assert isinstance(first_result, ForecastDataset)
    assert isinstance(second_result, ForecastDataset)
    assert first_result.data.index[0].to_pydatetime() == first.forecast_start
    assert second_result.data.index[0].to_pydatetime() == second.forecast_start


def test_supports_batching_is_enabled(forecaster: Chronos2Forecaster) -> None:
    """Chronos-2 advertises batch support."""
    # Assert
    assert forecaster.supports_batching is True


def test_build_inputs_adds_a_covariate_row_per_feature_sharing_group_id(forecaster: Chronos2Forecaster) -> None:
    """A series with K covariates produces 1 + K rows that share one group id."""
    # Arrange
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    data = _make_input_with_covariates(["temperature", "radiation"])

    # Act
    forecaster.predict(data)

    # Assert: target row + 2 covariate rows, all in group 0
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (3, CONTEXT_LENGTH)
    np.testing.assert_array_equal(backend.last_inputs["group_ids"], np.array([0, 0, 0], dtype=np.int64))


def test_build_inputs_covariate_context_holds_covariate_history(forecaster: Chronos2Forecaster) -> None:
    """Each covariate row's context carries that covariate's own history."""
    # Arrange
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    data = _make_input_with_covariates(["temperature"], periods=100, forecast_offset=80)

    # Act
    forecaster.predict(data)

    # Assert: covariate row (index 1) context ends at the value just before
    # forecast start. Covariate at step t = t + 1000; step 79 -> 1079.
    assert backend.last_inputs is not None
    covariate_context = backend.last_inputs["context"][1]
    assert covariate_context[-1] == pytest.approx(1079.0)


def test_build_inputs_future_covariates_carry_known_horizon_values(forecaster: Chronos2Forecaster) -> None:
    """Covariate rows carry known horizon values; the target row is masked out."""
    # Arrange: 120 steps so the full 32-step horizon after index 80 is covered.
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    data = _make_input_with_covariates(["temperature"], periods=120, forecast_offset=80)

    # Act
    forecaster.predict(data)

    # Assert
    assert backend.last_inputs is not None
    future = backend.last_inputs["future_covariates"]
    future_mask = backend.last_inputs["future_covariates_mask"]
    horizon = forecaster.horizon_steps

    # Target row (0): future fully masked out.
    np.testing.assert_array_equal(future_mask[0], np.zeros(horizon, dtype=np.float32))
    np.testing.assert_array_equal(future[0], np.zeros(horizon, dtype=np.float32))

    # Covariate row (1): forecast start is index 80, covariate step t = t + 1000.
    # The horizon spans steps 80..80+horizon-1, all known.
    np.testing.assert_array_equal(future_mask[1], np.ones(horizon, dtype=np.float32))
    expected = np.arange(80, 80 + horizon, dtype=np.float32) + 1000.0
    np.testing.assert_array_almost_equal(future[1], expected)


def test_build_inputs_future_covariates_masked_beyond_available_horizon(forecaster: Chronos2Forecaster) -> None:
    """Horizon steps with no covariate value are zero-filled and masked out."""
    # Arrange: only 4 steps of covariate exist past the forecast start, but the
    # model horizon is 32 steps.
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    data = _make_input_with_covariates(["temperature"], periods=84, forecast_offset=80)

    # Act
    forecaster.predict(data)

    # Assert
    assert backend.last_inputs is not None
    future_mask = backend.last_inputs["future_covariates_mask"][1]
    horizon = forecaster.horizon_steps
    # Steps 80..83 (4 values) known, the remaining horizon masked out.
    assert future_mask[:4].sum() == pytest.approx(4.0)
    np.testing.assert_array_equal(future_mask[4:], np.zeros(horizon - 4, dtype=np.float32))


def test_predict_batch_assigns_one_group_per_series_with_covariates(forecaster: Chronos2Forecaster) -> None:
    """Batched series with covariates get contiguous, per-series group ids."""
    # Arrange
    backend = forecaster.backend
    assert isinstance(backend, RecordingBackend)
    batch = [
        _make_input_with_covariates(["temperature", "radiation"]),
        _make_input_with_covariates(["temperature"]),
    ]

    # Act
    forecaster.predict_batch(batch)

    # Assert: series 0 -> 3 rows (group 0), series 1 -> 2 rows (group 1)
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (5, CONTEXT_LENGTH)
    np.testing.assert_array_equal(backend.last_inputs["group_ids"], np.array([0, 0, 0, 1, 1], dtype=np.int64))


def test_predict_slices_the_target_row_from_grouped_output() -> None:
    """With covariates present, post-processing reads each series' target row."""
    # Arrange: a backend whose output encodes each row's global index as the
    # constant median, so we can verify which row is read back.
    metadata = CheckpointMetadata(
        model_family="chronos2",
        input_names=["context", "group_ids", "attention_mask", "future_covariates", "future_covariates_mask"],
        output_name="quantile_preds",
        native_quantiles=NATIVE_QUANTILES,
        context_length=CONTEXT_LENGTH,
        output_patch_size=OUTPUT_PATCH_SIZE,
        horizon_patches=HORIZON_PATCHES,
        resolution_minutes=15,
    )
    backend = RowIndexBackend(metadata)
    forecaster = Chronos2Forecaster(
        backend=backend,
        quantiles=[Quantile(0.5)],
        horizons=[LeadTime.from_string("PT2H")],
    )
    batch = [
        _make_input_with_covariates(["temperature", "radiation"]),  # rows 0,1,2 -> target row 0
        _make_input_with_covariates(["temperature"]),  # rows 3,4 -> target row 3
    ]

    # Act
    results = forecaster.predict_batch(batch)

    # Assert: each forecast median equals its target row's global index.
    first_result, second_result = results
    assert isinstance(first_result, ForecastDataset)
    assert isinstance(second_result, ForecastDataset)
    median = Quantile(0.5).format()
    assert first_result.data[median].iloc[0] == pytest.approx(0.0)
    assert second_result.data[median].iloc[0] == pytest.approx(3.0)


class RowIndexBackend:
    """A stub backend whose output encodes each row's global index.

    Every native quantile of row ``r`` is the constant value ``r``. Slicing a
    target row therefore yields a forecast whose value is that row's index,
    which makes target-row selection observable.
    """

    def __init__(self, metadata: CheckpointMetadata) -> None:
        self._metadata = metadata

    @property
    def metadata(self) -> CheckpointMetadata:
        return self._metadata

    def run(self, inputs: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
        batch_size = inputs["context"].shape[0]
        horizon = self._metadata.horizon_length
        n_quantiles = len(NATIVE_QUANTILES)
        row_index = np.arange(batch_size, dtype=np.float32)
        output = np.broadcast_to(row_index[:, None, None], (batch_size, n_quantiles, horizon))
        return {self._metadata.output_name: output.copy()}

    def close(self) -> None:
        pass


def _frozen_covariate_forecaster(max_covariates: int) -> tuple[Chronos2Forecaster, RecordingBackend]:
    """Build a forecaster whose checkpoint froze its covariate axis at *max_covariates*."""
    metadata = CheckpointMetadata(
        model_family="chronos2",
        input_names=["context", "group_ids", "attention_mask", "future_covariates", "future_covariates_mask"],
        output_name="quantile_preds",
        native_quantiles=NATIVE_QUANTILES,
        context_length=CONTEXT_LENGTH,
        output_patch_size=OUTPUT_PATCH_SIZE,
        horizon_patches=HORIZON_PATCHES,
        resolution_minutes=15,
        max_covariates=max_covariates,
    )
    backend = RecordingBackend(metadata)
    forecaster = Chronos2Forecaster(
        backend=backend,
        quantiles=[Quantile(0.5)],
        horizons=[LeadTime.from_string("PT2H")],
    )
    return forecaster, backend


def test_build_inputs_pads_short_series_to_frozen_covariate_axis() -> None:
    """A frozen covariate axis pads a short series up to a fixed row count with masked rows."""
    # Arrange: axis frozen at 3 covariates, but the series carries only 1.
    forecaster, backend = _frozen_covariate_forecaster(max_covariates=3)
    data = _make_input_with_covariates(["temperature"], periods=120, forecast_offset=80)

    # Act
    forecaster.predict(data)

    # Assert: target + 3 covariate rows (1 real, 2 padded), all in group 0.
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (4, CONTEXT_LENGTH)
    np.testing.assert_array_equal(backend.last_inputs["group_ids"], np.zeros(4, dtype=np.int64))
    # The 2 padded rows (indices 2,3) are fully masked and zero-filled, so the
    # model ignores them across both context and horizon.
    horizon = forecaster.horizon_steps
    np.testing.assert_array_equal(backend.last_inputs["attention_mask"][2:], np.zeros((2, CONTEXT_LENGTH), np.float32))
    np.testing.assert_array_equal(backend.last_inputs["context"][2:], np.zeros((2, CONTEXT_LENGTH), np.float32))
    np.testing.assert_array_equal(backend.last_inputs["future_covariates_mask"][2:], np.zeros((2, horizon), np.float32))


def test_build_inputs_accepts_covariates_matching_frozen_axis() -> None:
    """A series whose covariate count matches the frozen axis is passed through unpadded."""
    # Arrange
    forecaster, backend = _frozen_covariate_forecaster(max_covariates=2)
    data = _make_input_with_covariates(["temperature", "radiation"])

    # Act
    forecaster.predict(data)

    # Assert: target + exactly 2 covariate rows, no padding.
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (3, CONTEXT_LENGTH)


def test_build_inputs_rejects_more_covariates_than_frozen_axis() -> None:
    """A series with more covariates than the frozen axis fails with a clear message, not an ORT error."""
    # Arrange: axis frozen at 1 covariate, series carries 2.
    forecaster, _ = _frozen_covariate_forecaster(max_covariates=1)
    data = _make_input_with_covariates(["temperature", "radiation"])

    # Act / Assert
    with pytest.raises(ValueError, match="covariate axis is frozen at 1"):
        forecaster.predict(data)


def _forecaster_with_window(backend: RecordingBackend, **window: timedelta) -> Chronos2Forecaster:
    """Build a forecaster with a context override and a 2 h lead time."""
    return Chronos2Forecaster(
        backend=backend,
        hyperparams=Chronos2HyperParams(**window),
        quantiles=[Quantile(0.1), Quantile(0.5), Quantile(0.9)],
        horizons=[LeadTime.from_string("PT2H")],
    )


STATIC_MAX_COVARIATES = 2


class StaticShapeBackend:
    """A stub backend for a static-shape checkpoint, strict about its frozen row count.

    Like ONNX Runtime on a graph with every axis frozen, :meth:`run` rejects any call whose
    row count is not ``1 + max_covariates`` (exactly one window). The output of each row
    depends on that row's last context value, so different windows give different forecasts.
    """

    def __init__(self, metadata: CheckpointMetadata) -> None:
        self._metadata = metadata
        self.row_counts: list[int] = []

    @property
    def metadata(self) -> CheckpointMetadata:
        return self._metadata

    def run(self, inputs: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
        rows = inputs["context"].shape[0]
        expected = 1 + (self._metadata.max_covariates or 0)
        if rows != expected:
            msg = f"Got invalid dimensions for input: group_ids Got: {rows} Expected: {expected}"
            raise ValueError(msg)
        self.row_counts.append(rows)
        horizon = self._metadata.horizon_length
        ramp = np.arange(len(NATIVE_QUANTILES), dtype=np.float32) * 10.0
        last_context = inputs["context"][:, -1].astype(np.float32)
        output = last_context[:, None, None] + ramp[None, :, None] + np.zeros((1, 1, horizon), dtype=np.float32)
        return {self._metadata.output_name: output}

    def close(self) -> None:
        pass


@pytest.fixture
def static_backend(metadata: CheckpointMetadata) -> StaticShapeBackend:
    return StaticShapeBackend(
        metadata.model_copy(update={"static_shapes": True, "max_covariates": STATIC_MAX_COVARIATES})
    )


@pytest.fixture
def static_forecaster(static_backend: StaticShapeBackend) -> Chronos2Forecaster:
    return Chronos2Forecaster(
        backend=static_backend,
        quantiles=[Quantile(0.1), Quantile(0.5), Quantile(0.9)],
        horizons=[LeadTime.from_string("PT2H")],
    )


def test_window_steps_default_to_checkpoint_context_and_lead_derived_horizon(forecaster: Chronos2Forecaster) -> None:
    """Without a context override the context is the checkpoint context; a 2 h lead needs one 16-sample patch."""
    # Act / Assert
    assert forecaster.context_steps == CONTEXT_LENGTH
    assert forecaster.horizon_steps == OUTPUT_PATCH_SIZE


def test_context_override_sets_context_steps_and_model_context_width(backend: RecordingBackend) -> None:
    """An 8-hour context override becomes 32 steps and sets the model's context width."""
    # Arrange
    forecaster = _forecaster_with_window(backend, context_length=timedelta(hours=8))

    # Act
    forecaster.predict(_make_input())

    # Assert
    assert forecaster.context_steps == 32
    assert backend.last_inputs is not None
    assert backend.last_inputs["context"].shape == (1, 32)
    assert backend.last_inputs["attention_mask"].shape == (1, 32)


def test_dynamic_future_width_follows_lead_time(backend: RecordingBackend) -> None:
    """A dynamic checkpoint receives a future axis sized to the lead time, so short leads save compute."""
    # Arrange
    forecaster = _forecaster_with_window(backend)

    # Act
    forecaster.predict(_make_input())

    # Assert: a 2 h lead (8 samples) fits one 16-sample patch
    assert backend.last_inputs is not None
    assert backend.last_inputs["future_covariates"].shape == (1, 16)
    assert backend.last_inputs["future_covariates_mask"].shape == (1, 16)


@pytest.mark.parametrize(
    ("lead", "expected_steps"),
    [
        pytest.param("PT15M", 16, id="one_sample_lead_needs_one_patch"),
        pytest.param("PT3H45M", 16, id="lead_one_sample_below_patch_boundary"),
        pytest.param("PT4H", 32, id="lead_on_patch_boundary_needs_next_patch"),
        pytest.param("PT7H45M", 32, id="lead_one_sample_below_checkpoint_maximum"),
    ],
)
def test_dynamic_horizon_is_smallest_patch_multiple_strictly_above_lead(
    backend: RecordingBackend, lead: str, expected_steps: int
) -> None:
    """The horizon is the smallest whole number of output patches strictly longer than the lead time."""
    # Act
    forecaster = Chronos2Forecaster(backend=backend, quantiles=[Quantile(0.5)], horizons=[LeadTime.from_string(lead)])

    # Assert
    assert forecaster.horizon_steps == expected_steps


@pytest.mark.parametrize(
    ("window", "message"),
    [
        pytest.param({"context_length": timedelta(hours=1)}, "context_length must be", id="context_not_whole_patches"),
        pytest.param({"context_length": timedelta(hours=20)}, "context_length must be", id="context_above_max"),
        pytest.param(
            {"context_length": timedelta(minutes=20)}, "context_length must be", id="context_not_whole_samples"
        ),
    ],
)
def test_forecaster_rejects_window_overrides_outside_checkpoint_limits(
    backend: RecordingBackend, window: dict[str, timedelta], message: str
) -> None:
    """Windows that are not positive whole patches or exceed the checkpoint maximum fail at construction."""
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        _forecaster_with_window(backend, **window)


@pytest.mark.parametrize(
    ("lead", "message"),
    [
        pytest.param("PT20M", "must be a whole number of 15-minute samples", id="lead_not_whole_samples"),
        pytest.param("PT8H", "above the checkpoint maximum", id="lead_needs_horizon_above_maximum"),
    ],
)
def test_forecaster_rejects_lead_times_the_dynamic_checkpoint_cannot_serve(
    backend: RecordingBackend, lead: str, message: str
) -> None:
    """A lead time that is not whole samples, or whose horizon exceeds the checkpoint maximum, fails at construction."""
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        Chronos2Forecaster(backend=backend, quantiles=[Quantile(0.5)], horizons=[LeadTime.from_string(lead)])


@pytest.mark.parametrize(
    ("lead", "expected_steps"),
    [
        pytest.param("P7D", 688, id="week_lead_beyond_export_horizon"),
        pytest.param("P13DT23H45M", 1344, id="lead_one_sample_below_max_horizon"),
    ],
)
def test_dynamic_checkpoint_serves_leads_up_to_max_horizon_patches(
    metadata: CheckpointMetadata, lead: str, expected_steps: int
) -> None:
    """Leads longer than the export horizon are accepted up to max_horizon_patches."""
    # Arrange: exported at 42 patches, runtime accepts up to 84
    dynamic_backend = RecordingBackend(metadata.model_copy(update={"horizon_patches": 42, "max_horizon_patches": 84}))

    # Act
    forecaster = Chronos2Forecaster(
        backend=dynamic_backend, quantiles=[Quantile(0.5)], horizons=[LeadTime.from_string(lead)]
    )

    # Assert
    assert forecaster.horizon_steps == expected_steps


def test_dynamic_checkpoint_rejects_lead_time_beyond_max_horizon_patches(metadata: CheckpointMetadata) -> None:
    """A lead time whose horizon exceeds max_horizon_patches fails, even though it is beyond the export horizon."""
    # Arrange
    dynamic_backend = RecordingBackend(metadata.model_copy(update={"horizon_patches": 42, "max_horizon_patches": 84}))

    # Act / Assert: PT14D needs 1360 samples, above the 1344-sample maximum
    with pytest.raises(ValueError, match="above the checkpoint maximum of 1344 samples"):
        Chronos2Forecaster(backend=dynamic_backend, quantiles=[Quantile(0.5)], horizons=[LeadTime.from_string("P14D")])


def test_static_checkpoint_rejects_window_overrides_that_differ_from_frozen_shapes(
    metadata: CheckpointMetadata,
) -> None:
    """A static-shape checkpoint freezes both windows, so any other override fails at construction."""
    # Arrange
    static_backend = RecordingBackend(metadata.model_copy(update={"static_shapes": True}))

    # Act / Assert
    with pytest.raises(ValueError, match="frozen to"):
        _forecaster_with_window(static_backend, context_length=timedelta(hours=8))


def test_static_checkpoint_accepts_context_override_equal_to_frozen_shape(metadata: CheckpointMetadata) -> None:
    """A context override equal to the frozen size is accepted, and the horizon stays at the frozen size."""
    # Arrange
    static_backend = RecordingBackend(metadata.model_copy(update={"static_shapes": True}))

    # Act
    forecaster = _forecaster_with_window(
        static_backend,
        context_length=timedelta(minutes=15 * metadata.context_length),
    )

    # Assert
    assert forecaster.context_steps == metadata.context_length
    assert forecaster.horizon_steps == metadata.horizon_length


def test_static_checkpoint_rejects_lead_time_at_or_above_frozen_horizon(metadata: CheckpointMetadata) -> None:
    """A static-shape checkpoint emits a frozen horizon, so a lead time equal to it fails at construction."""
    # Arrange: the fixture's 32-step horizon is 8 h, so PT8H is exactly the frozen horizon
    static_backend = RecordingBackend(metadata.model_copy(update={"static_shapes": True}))

    # Act / Assert
    with pytest.raises(ValueError, match="must be shorter than the"):
        Chronos2Forecaster(
            backend=static_backend,
            quantiles=[Quantile(0.5)],
            horizons=[LeadTime.from_string("PT8H")],
        )


def test_hyperparams_reject_non_positive_context() -> None:
    """A zero-length context is rejected by the hyperparameter field constraint."""
    # Act / Assert
    with pytest.raises(ValidationError):
        Chronos2HyperParams(context_length=timedelta(0))


def _static_batch() -> list[ForecastInputDataset]:
    """Three windows with distinct forecast starts, each with fewer covariates than the frozen axis."""
    return [
        _make_input_with_covariates(["temperature"], forecast_offset=80),
        _make_input_with_covariates(["temperature"], forecast_offset=70),
        _make_input_with_covariates(["temperature"], forecast_offset=60),
    ]


def test_predict_batch_on_static_checkpoint_runs_one_window_per_backend_call(
    static_forecaster: Chronos2Forecaster, static_backend: StaticShapeBackend
) -> None:
    """A static-shape checkpoint takes one window per call, so a batch becomes one call per input."""
    # Arrange
    batch = _static_batch()

    # Act
    results = static_forecaster.predict_batch(batch)

    # Assert: three calls of exactly 1 + max_covariates rows, three forecasts in input order.
    assert static_backend.row_counts == [1 + STATIC_MAX_COVARIATES] * 3
    assert len(results) == 3
    for item, result in zip(batch, results, strict=True):
        assert isinstance(result, ForecastDataset)
        assert result.data.index[0].to_pydatetime() == item.forecast_start


def test_predict_batch_on_static_checkpoint_matches_per_window_predict(
    static_forecaster: Chronos2Forecaster,
) -> None:
    """Batched forecasts on a static checkpoint equal predicting each window separately."""
    # Arrange
    batch = _static_batch()

    # Act
    batched = static_forecaster.predict_batch(batch)
    single = [static_forecaster.predict(item) for item in batch]

    # Assert
    for batched_result, single_result in zip(batched, single, strict=True):
        assert isinstance(batched_result, ForecastDataset)
        pd.testing.assert_frame_equal(batched_result.data, single_result.data)


FORECASTER_LOGGER = "openstef_foundation_models.models.forecasting.chronos2_forecaster"


def _is_forecaster_warning(record: logging.LogRecord) -> bool:
    return record.name == FORECASTER_LOGGER and record.levelno == logging.WARNING


def test_predict_batch_on_static_checkpoint_warns_once(
    static_forecaster: Chronos2Forecaster, caplog: pytest.LogCaptureFixture
) -> None:
    """The one-window-per-call fallback is announced once per forecaster, and only for real batches."""
    # Act: a single-input batch does not trigger the fallback, so it must not warn.
    with caplog.at_level(logging.WARNING):
        static_forecaster.predict_batch([_make_input()])
    single_input_warnings = [record for record in caplog.records if _is_forecaster_warning(record)]

    # Act: two multi-input batches warn only on the first.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        static_forecaster.predict_batch(_static_batch())
        static_forecaster.predict_batch(_static_batch())
    warnings = [record for record in caplog.records if _is_forecaster_warning(record)]

    # Assert
    assert single_input_warnings == []
    assert len(warnings) == 1
    assert "static shapes" in warnings[0].getMessage()
