# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from pathlib import Path
from typing import Any

import pytest

from openstef_beam.benchmarking.benchmarks import liander2024
from openstef_beam.benchmarking.benchmarks.liander2024 import Liander2024TargetProvider


def test_dataset_is_downloaded_as_regular_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without `local_dir`, HuggingFace returns symlinks into its cache, which the target provider cannot read."""
    # Arrange
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(kwargs.get("local_dir", "huggingface-cache"))

    monkeypatch.setattr(liander2024, "snapshot_download", fake_download)

    # Act
    runner = liander2024.create_liander2024_benchmark_runner()

    # Assert
    assert len(calls) == 1
    assert calls[0].get("local_dir") == Path("./liander_dataset")
    assert isinstance(runner.target_provider, Liander2024TargetProvider)
    assert runner.target_provider.data_dir == Path("./liander_dataset")


def test_given_data_dir_is_used_without_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    def fail_download(**_: Any) -> str:
        pytest.fail("The dataset should not be downloaded when data_dir is given.")

    monkeypatch.setattr(liander2024, "snapshot_download", fail_download)

    # Act
    runner = liander2024.create_liander2024_benchmark_runner(data_dir=tmp_path)

    # Assert
    assert isinstance(runner.target_provider, Liander2024TargetProvider)
    assert runner.target_provider.data_dir == tmp_path
