# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Run Liander 2024 Benchmark (GBLinear)
#
# Entry point: test your custom forecaster on the built-in
# [Liander 2024 dataset](https://huggingface.co/datasets/OpenSTEF/liander2024-stef-benchmark)
# (auto-downloaded from HuggingFace).
#
# Uses [`create_liander2024_benchmark_runner()`](https://openstef.github.io/openstef/api/generated/openstef_beam.benchmarking.benchmarks.liander2024.html)
# which pre-configures backtest settings, evaluation windows, metrics, and target definitions.
#
# **See also:** [Custom Forecaster template](./custom_forecaster.ipynb) — define your model here.

# %% tags=["remove-cell"]
"""Run GBLinear once for each Liander 2024 dataframe mode.

The runner parallelizes targets; inner numerical-library threads are capped to
avoid oversubscription. Per-mode elapsed time and sampled process-tree RSS are
written to ``benchmark_results/run_metrics.json``.
"""

# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"

# %% [markdown]
# ## Setup

# %%

import cProfile
import io
import json
import logging
import multiprocessing
import platform
import pstats
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from typing import Any, override

import psutil
from huggingface_hub import snapshot_download

from openstef_beam.benchmarking import (
    BenchmarkCallback,
    BenchmarkContext,
    BenchmarkPipeline,
    LocalBenchmarkStorage,
    StrictExecutionCallback,
)
from openstef_beam.benchmarking.baselines.openstef4 import create_openstef4_preset_backtest_forecaster
from openstef_beam.benchmarking.benchmarks.liander2024 import (
    Liander2024Category,
    Liander2024TargetProvider,
    create_liander2024_benchmark_runner,
)
from openstef_beam.benchmarking.models import BenchmarkTarget
from openstef_beam.benchmarking.target_provider import DataFrameMode
from openstef_beam.evaluation import EvaluationReport
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.types import LeadTime, Q
from openstef_models.presets import ForecastingWorkflowConfig

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_fresh_output_directory(path: Path) -> None:
    """Refuse to reuse benchmark outputs that could be mistaken for a fresh run."""
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        msg = f"Benchmark output path must be a new or empty directory: {path}"
        raise FileExistsError(msg)
    path.mkdir(parents=True, exist_ok=True)


def _validate_targets(targets: Sequence[BenchmarkTarget]) -> list[dict[str, str]]:
    """Require the expected target in the provider selection and return its identities."""
    target_identities = [{"group_name": target.group_name, "name": target.name} for target in targets]
    expected_target = {"group_name": EXPECTED_TARGET_GROUP, "name": EXPECTED_TARGET_NAME}
    if expected_target not in target_identities:
        msg = f"Expected target {expected_target!r} was not selected; provider returned {target_identities!r}."
        raise ValueError(msg)
    if TARGET_LIMIT == 1 and target_identities != [expected_target]:
        msg = f"target_limit=1 must select exactly {expected_target!r}; provider returned {target_identities!r}."
        raise ValueError(msg)
    return target_identities


def _parse_benchmark_window_bound(environment_variable: str) -> datetime | None:
    value = os.environ.get(environment_variable)
    if value is None:
        return None

    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"{environment_variable} must include a timezone offset.")
    return parsed


def _apply_benchmark_window(
    targets: list[BenchmarkTarget],
    start: datetime | None,
    end: datetime | None,
) -> list[BenchmarkTarget]:
    if start is None and end is None:
        return targets

    bounded_targets = []
    for target in targets:
        benchmark_start = max(target.benchmark_start, start) if start is not None else target.benchmark_start
        benchmark_end = min(target.benchmark_end, end) if end is not None else target.benchmark_end
        if benchmark_end <= benchmark_start:
            raise ValueError(f"Benchmark window does not overlap target {target.name!r}.")
        bounded_targets.append(
            target.model_copy(update={"benchmark_start": benchmark_start, "benchmark_end": benchmark_end})
        )
    return bounded_targets


class WindowedLiander2024TargetProvider(Liander2024TargetProvider):
    @override
    def get_targets(self, filter_args: list[Liander2024Category] | None = None) -> list[BenchmarkTarget]:
        targets = super().get_targets(filter_args)
        return _apply_benchmark_window(targets, BENCHMARK_WINDOW_START, BENCHMARK_WINDOW_END)


def _git_output(*arguments: str) -> str:
    git_executable = shutil.which("git")
    if git_executable is None:
        raise FileNotFoundError("Git is required to record benchmark source metadata.")
    return subprocess.run(  # noqa: S603 - Arguments are fixed internal Git queries.
        [git_executable, *arguments],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _installed_package_versions() -> dict[str, str | None]:
    package_names = (
        "openstef-core",
        "openstef-models",
        "openstef-beam",
        "narwhals",
        "pandas",
        "polars",
        "numpy",
        "xgboost",
        "huggingface-hub",
    )
    versions: dict[str, str | None] = {}
    for package_name in package_names:
        try:
            versions[package_name] = version(package_name)
        except PackageNotFoundError:
            versions[package_name] = None
    return versions


def _untracked_source_hashes() -> dict[str, str]:
    source_suffixes = {".py", ".pyi", ".toml", ".yaml", ".yml"}
    paths = _git_output("ls-files", "--others", "--exclude-standard").splitlines()
    return {
        path: sha256((REPO_ROOT / path).read_bytes()).hexdigest()
        for path in paths
        if Path(path).suffix in source_suffixes
    }


def _build_run_metadata(dataframe_modes: Sequence[DataFrameMode]) -> dict[str, object]:
    """Capture source, runtime, and configuration details needed to interpret a run."""
    return {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "source": {
            "commit": _git_output("rev-parse", "HEAD"),
            "branch": _git_output("branch", "--show-current"),
            "working_tree_dirty": bool(_git_output("status", "--porcelain")),
            "tracked_diff_sha256": sha256(_git_output("diff", "HEAD").encode()).hexdigest(),
            "untracked_source_sha256": _untracked_source_hashes(),
            "uv_lock_sha256": sha256((REPO_ROOT / "uv.lock").read_bytes()).hexdigest(),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "packages": _installed_package_versions(),
            "thread_limits": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS")
            },
        },
        "benchmark": {
            "dataset_revision": DATASET_REVISION,
            "dataframe_modes": list(dataframe_modes),
            "n_processes": N_PROCESSES,
            "target_limit": TARGET_LIMIT,
            "expected_target": {"group_name": EXPECTED_TARGET_GROUP, "name": EXPECTED_TARGET_NAME},
            "date_window": {
                "start": BENCHMARK_WINDOW_START.isoformat() if BENCHMARK_WINDOW_START is not None else None,
                "end": BENCHMARK_WINDOW_END.isoformat() if BENCHMARK_WINDOW_END is not None else None,
            },
            "workflow_config": gblinear_config.model_dump(mode="json"),
            "profile_stages": PROFILE_STAGES,
            "output_path": str(OUTPUT_PATH.resolve()),
        },
    }


def _write_run_metrics(metadata: dict[str, object], run_records: list[dict[str, object]]) -> None:
    RUN_METRICS_PATH.write_text(json.dumps({"metadata": metadata, "runs": run_records}, indent=2), encoding="utf-8")


class ProcessTreeMemorySampler:
    """Track peak aggregate RSS for this process and its descendants."""

    def __init__(self) -> None:
        """Initialize a sampler for this process tree."""
        self.peak_rss_bytes = 0
        self._root_process = psutil.Process()
        self._stop_event = Event()
        self._thread = Thread(target=self._sample_until_stopped, daemon=True)

    def start(self) -> None:
        """Start periodic process-tree RSS sampling."""
        self._thread.start()

    def stop(self) -> int:
        """Stop sampling and return the peak aggregate RSS."""
        self._stop_event.set()
        self._thread.join()
        return self.peak_rss_bytes

    def _sample_until_stopped(self) -> None:
        while not self._stop_event.wait(0.1):
            self._sample_process_tree()
        self._sample_process_tree()

    def _sample_process_tree(self) -> None:
        processes = [self._root_process]
        try:
            processes.extend(self._root_process.children(recursive=True))
        except psutil.Error:
            return

        total_rss = 0
        for process in processes:
            try:
                total_rss += process.memory_info().rss
            except psutil.Error:
                continue
        self.peak_rss_bytes = max(self.peak_rss_bytes, total_rss)


class StageTimingCallback(BenchmarkCallback):
    """Persist worker-side backtest and evaluation durations."""

    def __init__(self, mode: DataFrameMode, output_path: Path, cpu_profile_path: Path | None = None) -> None:
        """Set up timing output for one dataframe mode."""
        self.mode = mode
        self.output_path = output_path
        self.cpu_profile_path = cpu_profile_path
        self._started_at: dict[str, float] = {}
        self._stage_seconds: dict[str, float] = {}
        self._cpu_profiler: cProfile.Profile | None = None

    @override
    def on_backtest_start(self, runner: BenchmarkPipeline[Any, Any], target: BenchmarkTarget) -> bool:
        self._started_at["backtest"] = perf_counter()
        if self.cpu_profile_path is not None:
            self._cpu_profiler = cProfile.Profile()
            self._cpu_profiler.enable()
        return True

    @override
    def on_backtest_complete(
        self, runner: BenchmarkPipeline[Any, Any], target: BenchmarkTarget, predictions: TimeSeriesDataset
    ) -> None:
        self._stage_seconds["backtest"] = perf_counter() - self._started_at.pop("backtest")
        if self._cpu_profiler is not None and self.cpu_profile_path is not None:
            self._cpu_profiler.disable()
            self.cpu_profile_path.parent.mkdir(parents=True, exist_ok=True)
            self._cpu_profiler.dump_stats(str(self.cpu_profile_path))
            profile_output = io.StringIO()
            pstats.Stats(self._cpu_profiler, stream=profile_output).strip_dirs().sort_stats("cumulative").print_stats(
                40
            )
            self.cpu_profile_path.with_suffix(".txt").write_text(profile_output.getvalue(), encoding="utf-8")

    @override
    def on_evaluation_start(self, runner: BenchmarkPipeline[Any, Any], target: BenchmarkTarget) -> bool:
        self._started_at["evaluation"] = perf_counter()
        return True

    @override
    def on_evaluation_complete(
        self, runner: BenchmarkPipeline[Any, Any], target: BenchmarkTarget, report: EvaluationReport
    ) -> None:
        self._stage_seconds["evaluation"] = perf_counter() - self._started_at.pop("evaluation")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(
                {"mode": self.mode, "target": target.name, "stage_seconds": self._stage_seconds},
                indent=2,
            ),
            encoding="utf-8",
        )


# %% [markdown]
# ## Configuration
#
# Define output paths, quantiles, and the GBLinear model config.

# %%
OUTPUT_PATH = Path(os.environ.get("OPENSTEF_BENCHMARK_OUTPUT", "./benchmark_results_smoke"))
N_PROCESSES = int(os.environ.get("OPENSTEF_N_PROCESSES", str(multiprocessing.cpu_count())))

# Optional: filter to specific target categories (None = run all)
BENCHMARK_FILTER: list[Liander2024Category] | None = None
requested_dataframe_mode = os.environ.get("OPENSTEF_BENCHMARK_DATAFRAME_MODE")
if requested_dataframe_mode is None:
    DATAFRAME_MODES: tuple[DataFrameMode, ...] = ("pandas", "polars")
elif requested_dataframe_mode == "pandas":
    DATAFRAME_MODES = ("pandas",)
elif requested_dataframe_mode == "polars":
    DATAFRAME_MODES = ("polars",)
else:
    raise ValueError("OPENSTEF_BENCHMARK_DATAFRAME_MODE must be 'pandas' or 'polars'.")
PROFILE_STAGES = os.environ.get("OPENSTEF_BENCHMARK_PROFILE_STAGES") == "1"
PROFILE_DATAFRAME_MODES: tuple[DataFrameMode, ...] = (
    ("polars", "pandas") if os.environ.get("OPENSTEF_BENCHMARK_PROFILE_POLARS_FIRST") == "1" else ("pandas", "polars")
)
PROFILE_DATAFRAME_MODES = tuple(mode for mode in PROFILE_DATAFRAME_MODES if mode in DATAFRAME_MODES)
DATASET_REVISION = "dce7fe9bbae0d62288986fa97fa1ee7e9d3b7044"
TARGET_LIMIT = int(os.environ.get("OPENSTEF_BENCHMARK_TARGET_LIMIT", "1"))
EXPECTED_TARGET_GROUP = os.environ.get("OPENSTEF_BENCHMARK_EXPECTED_TARGET_GROUP", "wind_park")
EXPECTED_TARGET_NAME = os.environ.get(
    "OPENSTEF_BENCHMARK_EXPECTED_TARGET_NAME", "Within Stadsregio Arnhem Nijmegen_normalized"
)
BENCHMARK_WINDOW_START = _parse_benchmark_window_bound("OPENSTEF_BENCHMARK_WINDOW_START")
BENCHMARK_WINDOW_END = _parse_benchmark_window_bound("OPENSTEF_BENCHMARK_WINDOW_END")
if (BENCHMARK_WINDOW_START is None) != (BENCHMARK_WINDOW_END is None):
    raise ValueError("Set both OPENSTEF_BENCHMARK_WINDOW_START and OPENSTEF_BENCHMARK_WINDOW_END.")
if (
    BENCHMARK_WINDOW_START is not None
    and BENCHMARK_WINDOW_END is not None
    and BENCHMARK_WINDOW_END <= BENCHMARK_WINDOW_START
):
    raise ValueError("OPENSTEF_BENCHMARK_WINDOW_END must be after OPENSTEF_BENCHMARK_WINDOW_START.")
RUN_METRICS_PATH = OUTPUT_PATH / "run_metrics.json"

# Quantiles define the probabilistic forecast bands
# Q(0.05) = 5th percentile, Q(0.5) = median, Q(0.95) = 95th percentile
PREDICTION_QUANTILES = [Q(0.05), Q(0.1), Q(0.3), Q(0.5), Q(0.7), Q(0.9), Q(0.95)]

# --- GBLinear model config ---
# Map column names in your data to what OpenSTEF expects
gblinear_config = ForecastingWorkflowConfig(
    model_id="liander_benchmark_",
    run_name=None,
    model="gblinear",
    horizons=[LeadTime.from_string("P3D")],
    quantiles=PREDICTION_QUANTILES,
    model_reuse_enable=False,
    model_selection_enable=False,
    radiation_column="shortwave_radiation",
    wind_speed_column="wind_speed_80m",
    pressure_column="surface_pressure",
    temperature_column="temperature_2m",
    relative_humidity_column="relative_humidity_2m",
    energy_price_column="EPEX_NL",
    rolling_aggregate_features=["mean", "median", "max", "min"],
)


# %% [markdown]
#
# %% [markdown]
# ## Run benchmark
#
# Run GBLinear once for every configured dataframe mode.
# Results are saved under `OPENSTEF_BENCHMARK_OUTPUT/<mode>/gblinear/`.
# The output directory must be new or empty; the default is `./benchmark_results_smoke`.

# %%
if __name__ == "__main__":
    _ensure_fresh_output_directory(OUTPUT_PATH)
    dataframe_modes = PROFILE_DATAFRAME_MODES if PROFILE_STAGES else DATAFRAME_MODES
    run_metadata = _build_run_metadata(dataframe_modes)
    with TemporaryDirectory(prefix="openstef-liander2024-") as temporary_data_dir:
        data_dir = Path(
            snapshot_download(
                repo_id="OpenSTEF/liander2024-stef-benchmark",
                repo_type="dataset",
                revision=DATASET_REVISION,
                local_dir=temporary_data_dir,
            )
        )
        run_records: list[dict[str, object]] = []
        for dataframe_mode in dataframe_modes:
            stage_profile_path = OUTPUT_PATH / "stage_profile" / f"{dataframe_mode}.json"
            callbacks: list[BenchmarkCallback] = [StrictExecutionCallback()]
            if PROFILE_STAGES:
                cpu_profile_path = (
                    OUTPUT_PATH / "cpu_profile" / f"{dataframe_mode}.prof"
                    if os.environ.get("OPENSTEF_BENCHMARK_PROFILE_CPU") == "1"
                    else None
                )
                callbacks.append(
                    StageTimingCallback(
                        mode=dataframe_mode,
                        output_path=stage_profile_path,
                        cpu_profile_path=cpu_profile_path,
                    )
                )

            target_provider = WindowedLiander2024TargetProvider(
                data_dir=data_dir,
                dataframe_mode=dataframe_mode,
                target_limit=TARGET_LIMIT or None,
            )
            targets = target_provider.get_targets(BENCHMARK_FILTER)
            target_identities = _validate_targets(targets)
            run_metadata["selected_targets"] = target_identities

            runner = create_liander2024_benchmark_runner(
                data_dir=data_dir,
                storage=LocalBenchmarkStorage(
                    base_path=OUTPUT_PATH / dataframe_mode / "gblinear",
                    dataframe_backend="pandas" if dataframe_mode == "pandas" else "polars",
                ),
                callbacks=callbacks,
                target_provider=target_provider,
            )
            forecaster_factory = create_openstef4_preset_backtest_forecaster(
                workflow_config=gblinear_config,
                cache_dir=OUTPUT_PATH / dataframe_mode / "cache",
            )

            logger.info("Starting Liander 2024 run: mode=%s model=gblinear", dataframe_mode)
            run_name = f"gblinear_{dataframe_mode}"
            started_at = perf_counter()
            memory_sampler = ProcessTreeMemorySampler()
            memory_sampler.start()
            try:
                runner.run(
                    forecaster_factory=forecaster_factory,
                    run_name=run_name,
                    n_processes=N_PROCESSES,
                    filter_args=BENCHMARK_FILTER,
                    skip_analysis=PROFILE_STAGES,
                )

                stage_seconds: dict[str, float] | None = None
                if PROFILE_STAGES:
                    profile = json.loads(stage_profile_path.read_text(encoding="utf-8"))
                    stage_seconds = profile["stage_seconds"]
                    context = BenchmarkContext(run_name=run_name)

                    target_analysis_started_at = perf_counter()
                    for target in targets:
                        report = runner.storage.load_evaluation_output(target)
                        runner.run_analysis_for_target(context=context, target=target, report=report)
                    stage_seconds["target_analysis"] = perf_counter() - target_analysis_started_at

                    aggregate_analysis_started_at = perf_counter()
                    runner.run_benchmark_analysis(context=context, targets=targets)
                    stage_seconds["aggregate_analysis"] = perf_counter() - aggregate_analysis_started_at
            except KeyboardInterrupt:
                peak_rss_bytes = memory_sampler.stop()
                run_records.append(
                    {
                        "mode": dataframe_mode,
                        "model": "gblinear",
                        "targets": target_identities,
                        "status": "incomplete",
                        "elapsed_seconds": perf_counter() - started_at,
                        "peak_process_tree_rss_bytes": peak_rss_bytes,
                    }
                )
                _write_run_metrics(run_metadata, run_records)
                raise
            except Exception as error:
                peak_rss_bytes = memory_sampler.stop()
                run_records.append(
                    {
                        "mode": dataframe_mode,
                        "model": "gblinear",
                        "targets": target_identities,
                        "status": "failed",
                        "elapsed_seconds": perf_counter() - started_at,
                        "peak_process_tree_rss_bytes": peak_rss_bytes,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                _write_run_metrics(run_metadata, run_records)
                raise

            peak_rss_bytes = memory_sampler.stop()
            run_record: dict[str, object] = {
                "mode": dataframe_mode,
                "model": "gblinear",
                "targets": target_identities,
                "status": "completed",
                "elapsed_seconds": perf_counter() - started_at,
                "peak_process_tree_rss_bytes": peak_rss_bytes,
            }
            if stage_seconds is not None:
                run_record["stage_seconds"] = stage_seconds
            run_records.append(run_record)
            _write_run_metrics(run_metadata, run_records)
            logger.info(
                "Finished Liander 2024 run: mode=%s model=gblinear elapsed_seconds=%.1f peak_aggregate_rss_gb=%.2f",
                dataframe_mode,
                perf_counter() - started_at,
                peak_rss_bytes / 1024**3,
            )
