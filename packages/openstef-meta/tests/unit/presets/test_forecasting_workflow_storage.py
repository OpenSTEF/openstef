# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from pathlib import Path

import pytest

from openstef_meta.presets.forecasting_workflow import (
    EnsembleForecastingWorkflowConfig,
    create_ensemble_forecasting_workflow,
)
from openstef_models.integrations.mlflow import MLFlowStorage, MLFlowStorageCallback


def test_models_are_not_stored_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    config = EnsembleForecastingWorkflowConfig(model_id="test")
    workflow = create_ensemble_forecasting_workflow(config)

    assert config.mlflow_storage is None
    assert not any(isinstance(callback, MLFlowStorageCallback) for callback in workflow.callbacks)
    assert list(tmp_path.iterdir()) == []


def test_configured_storage_is_used(tmp_path: Path) -> None:
    storage = MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", local_artifacts_path=tmp_path / "artifacts"
    )

    config = EnsembleForecastingWorkflowConfig(model_id="test", mlflow_storage=storage)
    workflow = create_ensemble_forecasting_workflow(config)

    assert any(isinstance(callback, MLFlowStorageCallback) for callback in workflow.callbacks)
