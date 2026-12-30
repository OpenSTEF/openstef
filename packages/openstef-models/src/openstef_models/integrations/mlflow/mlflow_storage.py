# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""MLflow integration for model tracking and artifact storage.

Provides storage backend for managing MLflow experiments, runs, and artifacts.
Handles serialization of trained models, logging of metrics and hyperparameters,
and organization of local artifacts before uploading to MLflow tracking server.
"""

import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.util import find_spec
from itertools import starmap
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast, override
from urllib.parse import urlparse

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, Run
from mlflow.exceptions import MlflowException
from pydantic import ConfigDict, Field, PrivateAttr

from openstef_core.base_model import BaseConfig
from openstef_core.exceptions import MissingExtraError, ModelNotFoundError, OpenSTEFVersionCompatibilityError
from openstef_core.mixins import HyperParams
from openstef_core.utils.path import safe_path_join
from openstef_core.versioning import (
    OPENSTEF_VERSION_TAG,
    get_runtime_openstef_version,
    is_openstef_compatible,
)
from openstef_models.integrations.joblib import JoblibModelSerializer
from openstef_models.mixins import ModelIdentifier, ModelSerializer


def normalize_tracking_uri(uri: str, exceptions: Sequence[str] = []) -> str:
    r"""Normalize a tracking URI to a file:/// URI when it refers to a local path.

    MLflow's model registry rejects bare Windows paths (e.g. ``D:\mlflow``) because
    the drive letter is not a recognized URI scheme. This function detects local file
    paths — including relative ones like ``./mlflow`` — and converts them to proper
    ``file:///`` URIs via ``Path.resolve().as_uri()``.

    URIs with recognized multi-character schemes (http, https, sqlite, …) pass through
    unchanged.

    Args:
        uri: Raw tracking URI string, may be a path or a proper URI.
        exceptions: List of URI to treat as urls even if they have no scheme

    Returns:
        A ``file:///`` URI for local paths, or the original URI for remote schemes.
    """
    if uri in exceptions:
        return uri
    scheme = urlparse(uri).scheme
    # Empty scheme → relative/absolute POSIX path.
    # Single-letter scheme → Windows drive letter (e.g. "D" from "D:\\...").
    # "file" scheme → already file URI but may need resolution.
    if scheme in {"", "file"} or (len(scheme) == 1 and scheme.isalpha()):
        return Path(uri).resolve().as_uri()
    return uri


def _check_sqlite_dependencies(uri: str | None) -> None:
    """Raise a clear error when a SQLite URI is used without the packages that MLflow needs for it.

    Args:
        uri: Tracking or registry URI. Other URIs than SQLite are ignored.

    Raises:
        MissingExtraError: If SQLAlchemy or Alembic is not installed.
    """
    if uri is None or not uri.startswith("sqlite:"):
        return
    for package in ("sqlalchemy", "alembic"):
        if find_spec(package) is None:
            raise MissingExtraError(package, "openstef-models", install_extra="mlflow")


class MLFlowStorage(BaseConfig):
    """MLflow storage backend for managing training runs and model artifacts.

    Handles creation, storage, and retrieval of MLflow runs including models,
    training data, metrics, and hyperparameters. Organizes artifacts locally
    before uploading to MLflow tracking server.

    ``tracking_uri`` configures the Tracking backend that stores experiments and
    runs. ``registry_uri`` optionally configures a separate Model Registry
    backend; if it is omitted, MLflow uses the registry associated with the
    tracking backend. ``artifact_location`` configures the artifact root for
    experiments created by this instance.

    Typical configurations:

    tracking_uri="sqlite:///mlflow.db", # Local SQLite tracking backend with separate local artifacts
    tracking_uri="https://mlflow.example.com", # Remote MLflow Tracking Server with S3 artifacts
    tracking_uri="databricks", # Databricks MLflow Tracking Server with DBFS artifacts

    A caller may provide ``client`` to use an already configured
    :class:`mlflow.MlflowClient`. When supplied, it takes precedence over
    ``tracking_uri`` and ``registry_uri`` and is excluded from serialized model
    configuration.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tracking_uri: str = Field(
        default="sqlite:///mlflow.db",
        description="MLflow tracking server URI. The default is a SQLite database in the working directory, "
        "which needs the ``openstef-models[mlflow]`` extra.",
    )
    registry_uri: str | None = Field(default=None, description="MLflow tracking server URI.")

    # Excluded from model_dump(), JSON serialization, and config persistence.
    client: MlflowClient | None = Field(default=None, exclude=True, repr=False)

    local_artifacts_path: Path = Field(
        default=Path("./mlflow_artifacts_local"), description="Local path for storing MLflow artifacts before upload."
    )
    artifact_location: str | None = Field(
        default=None,
        description="Artifact storage location for newly created experiments. Defaults to MLflow's "
        "own default (a ``./mlruns`` directory relative to the working directory). Set this to an "
        "absolute URI (e.g. ``file:///abs/path`` or ``s3://bucket/prefix``) to keep artifacts "
        "self-contained — useful with a database tracking backend such as ``sqlite:///...``.",
    )
    experiment_name_prefix: str = Field(default="", description="Prefix for MLflow experiment names.")
    enforce_version_compatibility: bool = Field(
        default=False,
        description="Opt in to rejecting MLflow models trained with an incompatible OpenSTEF major or minor version.",
    )
    # Artifact subdirectories
    data_path: str = Field(default="data", description="Subdirectory for storing training data artifacts.")
    model_path: str = Field(default="model", description="Subdirectory for storing model artifacts.")
    enable_mlflow_stdout: bool = Field(
        default=False, description="Keep MLflow stdout messages which circumvent standard logging."
    )

    model_serializer: ModelSerializer = Field(default_factory=JoblibModelSerializer)

    uri_exceptions: Sequence[str] = Field(
        default=["databricks"],
        description="List of URI treat as urls even if they have no scheme",
    )

    _client: MlflowClient = PrivateAttr()
    _logger: logging.Logger = PrivateAttr(default=logging.getLogger(__name__))

    @override
    def model_post_init(self, context: Any) -> None:
        if not self.enable_mlflow_stdout:
            # Suppress MLflow's stdout messages (emoji URLs)
            os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
            os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

        if self.client is not None:
            self._client = self.client
            return

        self.tracking_uri = normalize_tracking_uri(self.tracking_uri)
        self.registry_uri = normalize_tracking_uri(self.registry_uri) if self.registry_uri else None
        for uri in (self.tracking_uri, self.registry_uri):
            _check_sqlite_dependencies(uri)
        self._client = MlflowClient(
            tracking_uri=self.tracking_uri,
            registry_uri=self.registry_uri,
        )

    def create_run(
        self,
        model_id: ModelIdentifier,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        experiment_tags: dict[str, str] | None = None,
        hyperparams: HyperParams | None = None,
    ) -> Run:
        """Create a new MLflow run for tracking a model training session.

        Creates or reuses an MLflow experiment named after the model ID, then
        starts a new run within that experiment. Logs hyperparameters if provided.

        Args:
            model_id: Unique identifier for the model, used as experiment name.
            run_name: Optional display name for this specific run.
            tags: Key-value pairs to attach to the run for filtering/organization.
            experiment_tags: Key-value pairs to attach to the experiment if created.
            hyperparams: Model hyperparameters to log with the run.

        Returns:
            Created MLflow Run object with run_id and metadata.
        """
        # Create experiment if not exists
        experiment = self._client.get_experiment_by_name(name=f"{self.experiment_name_prefix}{model_id}")
        if experiment is None:
            experiment_id = self._client.create_experiment(
                name=f"{self.experiment_name_prefix}{model_id}",
                artifact_location=self.artifact_location,
                tags=experiment_tags,
            )
        else:
            experiment_id = experiment.experiment_id

        # Create run
        run_tags = {**(tags or {}), OPENSTEF_VERSION_TAG: get_runtime_openstef_version()}
        run = self._client.create_run(
            experiment_id=experiment_id,
            tags=run_tags,
            run_name=run_name,
        )
        run_id: str = run.info.run_id

        # Log hyperparameters
        if hyperparams is not None:
            self._client.log_batch(
                run_id=run_id,
                params=[
                    Param(param_name, str(param_value)) for param_name, param_value in hyperparams.model_dump().items()
                ],
            )

        return run

    def log_hyperparams(self, run_id: str, params: dict[str, str]) -> None:
        """Log additional hyperparameters to an existing MLflow run.

        Useful for logging hyperparameters from multiple components (e.g.,
        ensemble base forecasters and combiner) with prefixed names.

        Args:
            run_id: MLflow run ID to log parameters to.
            params: Key-value pairs of hyperparameter names and string values.
        """
        if not params:
            return
        self._client.log_batch(
            run_id=run_id,
            params=list(starmap(Param, params.items())),
        )

    def finalize_run(
        self, model_id: ModelIdentifier, run_id: str, metrics: dict[str, float] | None = None, status: str = "FINISHED"
    ) -> None:
        """Complete an MLflow run by uploading artifacts and logging final metrics.

        Uploads all locally stored artifacts to MLflow, logs performance metrics,
        and marks the run as finished with the specified status.

        Args:
            model_id: Model identifier used to locate artifact path.
            run_id: MLflow run ID to finalize.
            metrics: Training/validation metrics to log (e.g., MAE, RMSE).
            status: Final run status, either "FINISHED", "FAILED", or "KILLED".
        """
        artifacts_path = self.get_artifacts_path(model_id=model_id, run_id=run_id)

        if artifacts_path.exists():
            self._client.log_artifacts(run_id=run_id, local_dir=str(artifacts_path.resolve()))
            self._logger.info("Uploaded artifacts from %s to MLflow for run %s", artifacts_path, run_id)

        # Log training metrics
        if metrics is not None:
            timestamp_now = int(datetime.now(tz=UTC).timestamp() * 1000)
            self._client.log_batch(
                run_id=run_id,
                metrics=[
                    Metric(key=metric_name, value=metric_value, timestamp=timestamp_now, step=0)
                    for metric_name, metric_value in metrics.items()
                ],
            )

        # Mark the run as finished
        self._client.set_terminated(run_id=run_id, status=status)
        self._logger.info("Finalized MLflow run %s for model %s", run_id, model_id)

    def search_latest_runs(
        self,
        model_id: ModelIdentifier,
        limit: int = 1,
        filter_string: str = "attribute.status = 'FINISHED'",
        order_by: Sequence[str] = ["start_time DESC"],
    ) -> list[Run]:
        """Search for recent runs of a specific model in MLflow.

        Queries MLflow for runs matching the filter criteria, ordered by most recent.
        Returns empty list if no experiment exists for the model.

        Args:
            model_id: Model identifier to search runs for.
            limit: Maximum number of runs to return.
            filter_string: MLflow filter query (e.g., status, metrics, tags).
            order_by: Sort order for results (e.g., ["start_time DESC"]).

        Returns:
            List of matching Run objects, newest first, up to limit count.
        """
        # Get related experiment
        experiment = self._client.get_experiment_by_name(name=f"{self.experiment_name_prefix}{model_id}")
        if experiment is None:
            return []

        # Find the latest successful run for this model
        return self._client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_string,
            order_by=list(order_by),
            max_results=limit,
        )

    def search_run(
        self,
        model_id: ModelIdentifier,
        run_name: str,
    ) -> Run | None:
        """Search for a specific run of a model by its name in MLflow.

        Queries MLflow for a run matching the provided run name.
        Returns None if no experiment or run exists for the model.

        Args:
            model_id: Model identifier to search runs for.
            run_name: Name of the run to search for.

        Returns:
            The matching Run object if found, otherwise None.
        """
        # Get related experiment
        experiment = self._client.get_experiment_by_name(name=f"{self.experiment_name_prefix}{model_id}")
        if experiment is None:
            return None

        # Search for the run by name
        runs = self._client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"attribute.run_name = '{run_name}'",
            order_by=["start_time DESC"],
            max_results=1,
        )

        if runs:
            return runs[0]
        return None

    def save_run_model(self, model_id: ModelIdentifier, run_id: str, model: object) -> None:
        """Save a trained model to local artifacts directory for the run.

        Serializes the model using the configured serializer and stores it in
        the run's artifact directory. Model will be uploaded to MLflow when
        finalize_run is called.

        Args:
            model_id: Model identifier for organizing artifact paths.
            run_id: MLflow run ID to associate artifacts with.
            model: Trained model instance with state to serialize.
        """
        artifacts_path = self.get_artifacts_path(model_id=model_id, run_id=run_id)

        # Store the trained model
        model_path = artifacts_path / self.model_path
        model_path.mkdir(parents=True, exist_ok=True)
        with Path(model_path / f"model.{self.model_serializer.extension}").open("wb") as f:
            self.model_serializer.serialize(model, file=f)

    def load_run_model(self, run_id: str, model_id: ModelIdentifier, run: Run | None = None) -> object:
        """Load a trained model from MLflow artifacts.

        Downloads model artifacts from MLflow and deserializes them into the
        provided model instance, restoring its trained state.

        Args:
            run_id: MLflow run ID containing the model artifacts.
            model_id: Model identifier for locating artifact paths.
            run: Already-fetched MLflow run, if available.

        Returns:
            Model instance with restored state from the run.

        Raises:
            ModelNotFoundError: If the model artifacts cannot be found in MLflow.
            ValueError: If the provided run does not match ``run_id``.
            OpenSTEFVersionCompatibilityError: If version compatibility enforcement is enabled and the run's
                OpenSTEF version is missing or incompatible.
        """
        if run is not None and run.info.run_id != run_id:
            message = f"Provided MLflow run ID {run.info.run_id!r} does not match {run_id!r}."
            raise ValueError(message)

        if self.enforce_version_compatibility:
            if run is None:
                try:
                    run = self._client.get_run(run_id)
                except MlflowException as e:
                    raise ModelNotFoundError(model_id=model_id) from e

            model_version = run.data.tags.get(OPENSTEF_VERSION_TAG)
            runtime_version = get_runtime_openstef_version()
            if not is_openstef_compatible(model_version=model_version, runtime_version=runtime_version):
                raise OpenSTEFVersionCompatibilityError(
                    run_id=run_id,
                    model_version=model_version,
                    runtime_version=runtime_version,
                )

        try:
            with TemporaryDirectory() as tmpdir:
                self._client.download_artifacts(run_id=run_id, path=self.model_path, dst_path=tmpdir)
                with (Path(tmpdir) / self.model_path / f"model.{self.model_serializer.extension}").open("rb") as f:
                    model = cast(Any, self.model_serializer.deserialize(file=f))
        except (MlflowException, FileNotFoundError) as e:
            raise ModelNotFoundError(model_id=model_id) from e

        return model

    def get_artifacts_path(self, model_id: ModelIdentifier, run_id: str | None = None) -> Path:
        """Get the local file system path for storing run artifacts.

        Constructs the directory path where artifacts are staged before uploading
        to MLflow. Path structure: local_artifacts_path/model_id/run_id.

        Args:
            model_id: Model identifier for organizing artifacts.
            run_id: Optional run ID to include in path. If None, returns model directory.

        Returns:
            Absolute path to the artifacts directory.
        """
        path_components = [str(model_id)]
        if run_id is not None:
            path_components.append(run_id)

        return safe_path_join(self.local_artifacts_path, *path_components)


__all__ = ["MLFlowStorage", "normalize_tracking_uri"]
