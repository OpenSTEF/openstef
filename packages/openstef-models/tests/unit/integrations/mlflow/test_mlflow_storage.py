# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mlflow import MlflowClient
from packaging.version import Version

from openstef_core.exceptions import MissingExtraError, OpenSTEFVersionCompatibilityError
from openstef_core.mixins import HyperParams, Stateful
from openstef_core.versioning import OPENSTEF_VERSION_TAG, get_runtime_openstef_version
from openstef_models.integrations.mlflow import MLFlowStorage
from openstef_models.integrations.mlflow.mlflow_storage import normalize_tracking_uri

if TYPE_CHECKING:
    from pathlib import Path

    from mlflow.entities import Run


class SimpleHyperParams(HyperParams):
    """Simple hyperparameters for testing."""

    learning_rate: float = 0.01
    max_depth: int = 5


class SimpleStatefulModel(Stateful):
    """Simple model for testing serialization."""

    def __init__(self) -> None:
        self.param_a: str = "initial"
        self.param_b: int = 42


@pytest.fixture
def storage(tmp_path: Path) -> MLFlowStorage:
    """Create MLflow storage instance with temporary directories."""
    artifacts_path = tmp_path / "mlflow_artifacts"

    return MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        local_artifacts_path=artifacts_path,
        artifact_location=(tmp_path / "mlruns").as_uri(),
    )


@pytest.fixture
def model_id() -> str:
    """Return consistent model identifier for tests."""
    return "test_model_123"


def test_construct_from_mlflow(tmp_path: Path, model_id: str):
    """Test that experiment_name_prefix is prepended to experiment names."""
    # Arrange
    mlflow_client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")

    # Act
    storage = MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        client=mlflow_client,
    )

    # Assert
    assert storage._client is mlflow_client


def test_create_run(storage: MLFlowStorage, model_id: str):
    """Test that create_run converts HyperParams to MLflow parameters."""
    # Arrange
    hyperparams = SimpleHyperParams(learning_rate=0.05, max_depth=10)

    # Act
    run = storage.create_run(model_id=model_id, hyperparams=hyperparams)
    run_id = run.info.run_id

    # Assert
    fetched_run = storage._client.get_run(run_id)
    assert fetched_run.data.params["learning_rate"] == "0.05"
    assert fetched_run.data.params["max_depth"] == "10"


def test_create_run__sets_authoritative_openstef_version_tag(storage: MLFlowStorage, model_id: str):
    # Arrange
    tags = {OPENSTEF_VERSION_TAG: "0.0.0", "custom_tag": "custom_value"}

    # Act
    run = storage.create_run(model_id=model_id, tags=tags)
    stored_run = storage._client.get_run(run.info.run_id)

    # Assert
    assert stored_run.data.tags[OPENSTEF_VERSION_TAG] == get_runtime_openstef_version()
    assert stored_run.data.tags["custom_tag"] == "custom_value"


def test_create_run__experiment_prefix(tmp_path: Path, model_id: str):
    """Test that experiment_name_prefix is prepended to experiment names."""
    # Arrange
    storage = MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        local_artifacts_path=tmp_path / "artifacts",
        artifact_location=(tmp_path / "mlruns").as_uri(),
        experiment_name_prefix="prod_",
    )

    # Act
    run = storage.create_run(model_id=model_id)
    experiment_id = run.info.experiment_id

    # Assert
    experiment = storage._client.get_experiment(experiment_id)
    assert experiment.name == f"prod_{model_id}"


def test_create_run__artifact_location(tmp_path: Path, model_id: str):
    """Test that artifact_location is applied to newly created experiments."""
    # Arrange
    artifact_uri = (tmp_path / "store").as_uri()
    storage = MLFlowStorage(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        local_artifacts_path=tmp_path / "artifacts",
        artifact_location=artifact_uri,
    )

    # Act
    run = storage.create_run(model_id=model_id)
    experiment_id = run.info.experiment_id

    # Assert
    experiment = storage._client.get_experiment(experiment_id)
    assert experiment.artifact_location.startswith(artifact_uri)


def test_create_run__reuses_experiment(storage: MLFlowStorage, model_id: str):
    """Test that multiple runs for same model_id share the same experiment."""
    # Arrange
    first_run = storage.create_run(model_id=model_id)
    first_exp_id = first_run.info.experiment_id

    # Act
    second_run = storage.create_run(model_id=model_id)
    second_exp_id = second_run.info.experiment_id

    # Assert
    assert first_exp_id == second_exp_id


def test_model_roundtrip(storage: MLFlowStorage, model_id: str):
    """Test save and load roundtrip preserves model state."""
    # Arrange
    run = storage.create_run(model_id=model_id)
    run_id = run.info.run_id
    original_model = SimpleStatefulModel()
    original_model.param_a = "trained_value"
    original_model.param_b = 99

    # Act
    storage.save_run_model(model_id=model_id, run_id=run_id, model=original_model)
    storage.finalize_run(model_id=model_id, run_id=run_id)
    loaded_model = storage.load_run_model(model_id=model_id, run_id=run_id)

    # Assert
    assert isinstance(loaded_model, SimpleStatefulModel)
    assert loaded_model.param_a == "trained_value"
    assert loaded_model.param_b == 99


@pytest.mark.parametrize(
    ("model_version", "remove_tag"),
    [
        pytest.param("9999.0.0", False, id="incompatible-version"),
        pytest.param(None, True, id="missing-version"),
    ],
)
def test_load_run_model__rejects_incompatible_or_missing_openstef_version(
    storage: MLFlowStorage,
    model_id: str,
    model_version: str | None,
    remove_tag: bool,
) -> None:
    # Arrange
    storage.enforce_version_compatibility = True
    run = storage.create_run(model_id=model_id)
    if remove_tag:
        storage._client.delete_tag(run.info.run_id, OPENSTEF_VERSION_TAG)
    else:
        current_version = Version(get_runtime_openstef_version())
        incompatible_version = f"{current_version.major + 1}.{current_version.minor}.0"
        storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)

    # Act / Assert
    with pytest.raises(OpenSTEFVersionCompatibilityError, match="incompatible or missing OpenSTEF version tag"):
        storage.load_run_model(run_id=run.info.run_id, model_id=model_id)


def test_load_run_model__allows_incompatible_version_when_enforcement_is_disabled(
    storage: MLFlowStorage,
    model_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    assert storage.enforce_version_compatibility is False
    run = storage.create_run(model_id=model_id)
    incompatible_version = "9999.0.0"
    storage._client.set_tag(run.info.run_id, OPENSTEF_VERSION_TAG, incompatible_version)
    original_model = SimpleStatefulModel()
    original_model.param_a = "trained_value"
    storage.save_run_model(model_id=model_id, run_id=run.info.run_id, model=original_model)
    storage.finalize_run(model_id=model_id, run_id=run.info.run_id)

    def unexpected_get_run(run_id: str) -> Run:
        message = f"Unexpected metadata lookup for run {run_id}."
        raise AssertionError(message)

    monkeypatch.setattr(storage._client, "get_run", unexpected_get_run)

    # Act
    loaded_model = storage.load_run_model(run_id=run.info.run_id, model_id=model_id)

    # Assert
    assert isinstance(loaded_model, SimpleStatefulModel)
    assert loaded_model.param_a == "trained_value"


def test_load_run_model__uses_provided_run_for_version_check(
    storage: MLFlowStorage,
    model_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    storage.enforce_version_compatibility = True
    run = storage.create_run(model_id=model_id)
    model = SimpleStatefulModel()
    storage.save_run_model(model_id=model_id, run_id=run.info.run_id, model=model)
    storage.finalize_run(model_id=model_id, run_id=run.info.run_id)

    def unexpected_get_run(run_id: str) -> Run:
        message = f"Unexpected metadata lookup for run {run_id}."
        raise AssertionError(message)

    monkeypatch.setattr(storage._client, "get_run", unexpected_get_run)

    # Act
    loaded_model = storage.load_run_model(run_id=run.info.run_id, model_id=model_id, run=run)

    # Assert
    assert isinstance(loaded_model, SimpleStatefulModel)


def test_load_run_model__rejects_mismatched_provided_run_when_compatibility_is_disabled(
    storage: MLFlowStorage,
    model_id: str,
) -> None:
    # Arrange
    storage.enforce_version_compatibility = False
    requested_run = storage.create_run(model_id=model_id)
    provided_run = storage.create_run(model_id=model_id)

    # Act / Assert
    with pytest.raises(ValueError, match="does not match"):
        storage.load_run_model(run_id=requested_run.info.run_id, model_id=model_id, run=provided_run)


def test_search_latest_runs(storage: MLFlowStorage, model_id: str):
    """Test that search_latest_runs returns only the most recent run."""
    # Arrange - Create multiple runs
    first_run = storage.create_run(model_id=model_id)
    storage.finalize_run(model_id=model_id, run_id=first_run.info.run_id)

    second_run = storage.create_run(model_id=model_id)
    storage.finalize_run(model_id=model_id, run_id=second_run.info.run_id)

    third_run = storage.create_run(model_id=model_id)
    third_run_id = third_run.info.run_id
    storage.finalize_run(model_id=model_id, run_id=third_run_id)

    # Act
    latest_runs = storage.search_latest_runs(model_id=model_id, limit=1)

    # Assert - Should return only the most recent run
    assert len(latest_runs) == 1
    assert latest_runs[0].info.run_id == third_run_id


def test_search_latest_runs__no_experiment(storage: MLFlowStorage):
    """Test that search_latest_runs handles non-existent experiments."""
    # Arrange - No runs created for this model_id

    # Act
    latest_runs = storage.search_latest_runs(model_id="nonexistent_model", limit=10)

    # Assert
    assert latest_runs == []


def test_search_run__returns_matching_run(storage: MLFlowStorage, model_id: str):
    """Test that search_run finds a run by its name."""
    # Arrange
    run_name = "my_training_run"
    created_run = storage.create_run(model_id=model_id, run_name=run_name)
    created_run_id = created_run.info.run_id

    # Act
    found_run = storage.search_run(model_id=model_id, run_name=run_name)

    # Assert
    assert found_run is not None
    assert found_run.info.run_id == created_run_id


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        pytest.param("./mlflow", "file:///", id="relative-dot"),
        pytest.param("relative/path/to/mlflow", "file:///", id="relative-bare"),
        pytest.param("/absolute/posix/path", "file:///absolute/posix/path", id="absolute-posix"),
        pytest.param("D:\\mlflow", "file:///", id="windows-drive"),
        pytest.param("https://mlflow.example.com", "https://mlflow.example.com", id="https"),
        pytest.param("https://mlflow.example.com:5000", "https://mlflow.example.com:5000", id="https-port"),
        pytest.param("sqlite:///mlflow.db", "sqlite:///mlflow.db", id="sqlite"),
        pytest.param("postgresql://user:pass@host/db", "postgresql://user:pass@host/db", id="postgresql"),
        pytest.param("databricks", "databricks", id="databricks"),
    ],
)
def test_normalize_tracking_uri(uri: str, expected: str):
    """Local paths become file:/// URIs; remote/database URIs pass through unchanged."""
    # Act
    result = normalize_tracking_uri(
        uri, exceptions=["databricks"]
    )  # databricks is a special case that should not be normalized

    # Assert
    if expected == "file:///":
        # Relative and Windows-drive paths resolve against CWD on the current OS.
        # On macOS "D:\mlflow" resolves as a relative path containing "D:" —
        # the important thing is the normalization branch is entered (file:/// scheme).
        assert result.startswith("file:///"), f"Expected file:/// URI, got: {result}"
        assert "mlflow" in result
    else:
        assert result == expected


def test_default_storage_uses_sqlite_in_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The default storage works with the installed MLflow version and writes a SQLite database."""
    # Arrange
    monkeypatch.chdir(tmp_path)

    # Act
    storage = MLFlowStorage()
    storage.create_run(model_id="test")

    # Assert
    assert storage.tracking_uri == "sqlite:///mlflow.db"
    assert (tmp_path / "mlflow.db").is_file()


@pytest.mark.parametrize("missing", ["sqlalchemy", "alembic"])
def test_sqlite_without_extra_names_the_extra(missing: str, monkeypatch: pytest.MonkeyPatch):
    """Without the packages for SQLite, the error says which extra to install."""
    # Arrange
    monkeypatch.setattr(
        "openstef_models.integrations.mlflow.mlflow_storage.find_spec",
        lambda name: None if name == missing else object(),
    )

    # Act & Assert
    with pytest.raises(MissingExtraError, match=r"openstef-models\[mlflow\]"):
        MLFlowStorage()
