# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Catalog of the foundation-model checkpoints OpenSTEF publishes.

OpenSTEF publishes the ONNX *variants* of each model size. Chronos-2 sizes each get
their own HuggingFace repo, ``OpenSTEF/<slug>-onnx``. Chronos-3 sizes share one repo,
``OpenSTEF/chronos-3-onnx``, with each size in its own folder, so a user downloads only
the size they select. This module mirrors that layout so a user selects a checkpoint by size and
variant instead of hand-typing repo ids and filenames. The strings here are the
wire contract with the publisher (``openstef-checkpoints``); keeping them in one
place is what lets the two repos stay in step.

Two variants matter when selecting:

* :attr:`CheckpointVariant.DYNAMIC` — symbolic shapes; accepts any horizon up to the
  traced maximum and runs on every execution provider. This is the default.
* :attr:`CheckpointVariant.STATIC` — frozen shapes; accepts only the frozen window
  size. On macOS it lets the CoreML provider run the model on the GPU, so opt in
  there when the window matches and speed matters more than flexibility.

The module is import-light (pure pydantic config, no inference runtime), so a
checkpoint can be selected and a config built without ONNX Runtime installed.

Example::

    from openstef_foundation_models.models.catalog import Chronos2, CheckpointVariant

    checkpoint = Chronos2.BASE.checkpoint()  # dynamic, the default
    static = Chronos2.BASE.checkpoint(CheckpointVariant.STATIC)  # macOS CoreML, fixed window
"""

from __future__ import annotations

from enum import StrEnum

from openstef_foundation_models.models.checkpoint import HubCheckpoint

#: HuggingFace namespace the checkpoints are published under. Shared by every
#: published size, so it has no single model to live on.
HF_NAMESPACE = "OpenSTEF"

#: The one repo that holds every published Chronos-3 size, one folder each.
CHRONOS3_REPO = "chronos-3-onnx"


class CheckpointVariant(StrEnum):
    """A published ONNX variant of a model's weights."""

    DYNAMIC = "dynamic"
    STATIC = "static"

    @property
    def filename_suffix(self) -> str:
        """The suffix this variant adds to the model slug in the weights filename.

        Returns:
            ``'_static'`` for the static-shape variant, ``''`` for the dynamic one.
        """
        return "_static" if self is CheckpointVariant.STATIC else ""

    @classmethod
    def recommended(cls) -> CheckpointVariant:
        """The variant to use unless the caller asks for another.

        Always :attr:`DYNAMIC`, so a checkpoint accepts any horizon up to its traced
        maximum on every host. :attr:`STATIC` is an explicit opt-in for macOS CoreML
        acceleration; it only accepts the frozen window size.

        Returns:
            The default variant.
        """
        return cls.DYNAMIC


class Chronos2(StrEnum):
    """The published Chronos-2 model sizes, each selectable as a Hub checkpoint.

    The member value is the model slug, which is also the HuggingFace repo stem
    (``OpenSTEF/<slug>-onnx``) and the weights-filename stem.
    """

    BASE = "chronos-2"
    SMALL = "chronos-2-small"

    def checkpoint(
        self,
        variant: CheckpointVariant = CheckpointVariant.DYNAMIC,
        revision: str | None = None,
    ) -> HubCheckpoint:
        """Build the Hub checkpoint reference for this size and *variant*.

        Args:
            variant: Which published ONNX variant to load. Defaults to the
                portable dynamic-shape build; pass :attr:`CheckpointVariant.STATIC`
                on macOS to run on CoreML when the window matches the frozen size.
            revision: Git revision (branch, tag, or commit) to download. Defaults
                to ``None``, which follows the latest revision. Pin this to a
                trusted immutable commit when checkpoint integrity matters.

        Returns:
            A :class:`~openstef_foundation_models.models.checkpoint.HubCheckpoint`
            pointing at the published weights and their metadata.
        """
        return _published_checkpoint(self.value, variant, revision)


class Chronos3(StrEnum):
    """The published Chronos-3 model sizes, each selectable as a Hub checkpoint.

    All sizes live in ``OpenSTEF/chronos-3-onnx``, one folder per size. The checkpoint points at the
    size's own folder, so only that size's files are downloaded.

    TINY is the default. The other sizes are available for users who accept the extra compute; they are not in
    the default CI export matrix until validated.
    """

    TINY = "chronos-3-tiny"
    MINI = "chronos-3-mini"
    SMALL = "chronos-3-small"
    BASE = "chronos-3-base"

    @property
    def publishes_static(self) -> bool:
        """Whether this size has a static-shape variant on the Hub.

        BASE ships dynamic only: its static graph needs about 12 GB to load in ONNX Runtime, against about 2 GB
        for the dynamic graph, and the static variant only buys speed.

        Returns:
            ``False`` for BASE, ``True`` for the other sizes.
        """
        return self is not Chronos3.BASE

    def checkpoint(
        self,
        variant: CheckpointVariant = CheckpointVariant.DYNAMIC,
        revision: str | None = None,
    ) -> HubCheckpoint:
        """Build the Hub checkpoint reference for this size and *variant*.

        Args:
            variant: Which published ONNX variant to load. Defaults to the portable dynamic-shape build; pass
                :attr:`CheckpointVariant.STATIC` on macOS to run on CoreML when the window matches the frozen size.
            revision: Git revision (branch, tag, or commit) to download. Defaults to ``None``, which follows the
                latest revision. Pin this to a trusted immutable commit when checkpoint integrity matters.

        Returns:
            A :class:`~openstef_foundation_models.models.checkpoint.HubCheckpoint` pointing at the published
            weights and their metadata.

        Raises:
            ValueError: If *variant* is STATIC for a size that does not publish one (see :attr:`publishes_static`).
        """
        if variant is CheckpointVariant.STATIC and not self.publishes_static:
            msg = f"{self.value} publishes only the dynamic variant; use CheckpointVariant.DYNAMIC"
            raise ValueError(msg)
        return HubCheckpoint(
            repo_id=f"{HF_NAMESPACE}/{CHRONOS3_REPO}",
            filename=f"{self.value}/{self.value}{variant.filename_suffix}.onnx",
            revision=revision,
        )


def _published_checkpoint(slug: str, variant: CheckpointVariant, revision: str | None) -> HubCheckpoint:
    """Build the Hub reference for a published model slug.

    Args:
        slug: Model slug, which is also the HuggingFace repo stem and the weights-filename stem.
        variant: Published ONNX variant to load.
        revision: Git revision to download, or ``None`` for the latest.

    Returns:
        A :class:`~openstef_foundation_models.models.checkpoint.HubCheckpoint` for the slug and variant.
    """
    return HubCheckpoint(
        repo_id=f"{HF_NAMESPACE}/{slug}-onnx",
        filename=f"{slug}{variant.filename_suffix}.onnx",
        revision=revision,
    )


__all__ = [
    "CheckpointVariant",
    "Chronos2",
    "Chronos3",
]
