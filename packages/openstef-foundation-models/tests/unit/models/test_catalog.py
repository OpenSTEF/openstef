# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the published-checkpoint catalog."""

from pathlib import Path

import huggingface_hub
import pytest

from openstef_foundation_models.models.catalog import CheckpointVariant, Chronos2, Chronos3
from openstef_foundation_models.models.checkpoint import CheckpointMetadata


def test_dynamic_variant_targets_the_base_repo_and_unsuffixed_file() -> None:
    """The dynamic variant maps to `OpenSTEF/<slug>-onnx` and `<slug>.onnx`."""
    checkpoint = Chronos2.BASE.checkpoint()
    assert checkpoint.repo_id == "OpenSTEF/chronos-2-onnx"
    assert checkpoint.filename == "chronos-2.onnx"


def test_static_variant_adds_the_static_filename_suffix() -> None:
    """The static variant keeps the repo but appends `_static` to the filename."""
    checkpoint = Chronos2.SMALL.checkpoint(CheckpointVariant.STATIC)
    assert checkpoint.repo_id == "OpenSTEF/chronos-2-small-onnx"
    assert checkpoint.filename == "chronos-2-small_static.onnx"


def test_metadata_filename_defaults_alongside_the_weights() -> None:
    """The metadata filename is derived from the weights stem on resolve."""
    checkpoint = Chronos2.BASE.checkpoint(CheckpointVariant.STATIC)
    # metadata_filename defaults to None; HubCheckpoint derives it from the weights stem.
    assert checkpoint.metadata_filename is None


def test_chronos3_variants_share_one_repo_and_live_in_a_size_folder() -> None:
    """Every Chronos-3 size maps to `OpenSTEF/chronos-3-onnx` under its own folder."""
    checkpoint = Chronos3.TINY.checkpoint(CheckpointVariant.STATIC)
    assert checkpoint.repo_id == "OpenSTEF/chronos-3-onnx"
    assert checkpoint.filename == "chronos-3-tiny/chronos-3-tiny_static.onnx"


@pytest.mark.parametrize("size", [Chronos3.SMALL, Chronos3.BASE], ids=["small", "base"])
def test_chronos3_dynamic_only_sizes_reject_the_static_variant(size: Chronos3) -> None:
    """Small and base publish no static file on the Hub, so asking for one fails before any download."""
    # Act / Assert: the error names the dynamic variant as the fallback
    with pytest.raises(ValueError, match="dynamic variant"):
        size.checkpoint(CheckpointVariant.STATIC)
    assert size.checkpoint().filename == f"{size.value}/{size.value}.onnx"


def test_chronos3_resolve_fetches_sidecar_from_the_size_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Resolving a Chronos-3 checkpoint downloads the metadata sidecar from the same size folder."""
    # Arrange: a fake Hub that writes each requested file under tmp_path and records its name.
    requested: list[str] = []
    metadata = CheckpointMetadata(
        model_family="chronos3",
        input_names=["context"],
        output_name="quantile_preds",
        native_quantiles=[0.1, 0.5, 0.9],
        context_length=64,
        output_patch_size=16,
        horizon_patches=2,
        resolution_minutes=15,
    )

    def fake_download(*, filename: str, **_kwargs: object) -> str:
        requested.append(filename)
        target = tmp_path / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(metadata.model_dump_json() if filename.endswith(".json") else "", encoding="utf-8")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    # Act
    Chronos3.TINY.checkpoint(CheckpointVariant.STATIC).resolve()

    # Assert: weights first, then the sidecar; both stay inside `chronos-3-tiny/`.
    assert requested == [
        "chronos-3-tiny/chronos-3-tiny_static.onnx",
        "chronos-3-tiny/chronos-3-tiny_static.metadata.json",
    ]


def test_recommended_variant_is_dynamic() -> None:
    """DYNAMIC is the default on every platform; STATIC is an explicit opt-in."""
    assert CheckpointVariant.recommended() is CheckpointVariant.DYNAMIC
