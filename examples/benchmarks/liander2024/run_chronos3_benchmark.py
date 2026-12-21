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
# # Chronos-3 Foundation-Model Benchmark
#
# Backtest the zero-shot [Chronos-3](https://huggingface.co/OpenSTEF/chronos-3-onnx) foundation models
# on the [Liander 2024 STEF benchmark](https://huggingface.co/datasets/OpenSTEF/liander2024-stef-benchmark),
# using the same backtesting harness as the Chronos-2 benchmark so the numbers are directly comparable.
#
# What this does:
#
# 1. Loads one Chronos-3 ONNX checkpoint per size, one size at a time
# 2. Runs day-by-day backtesting on the selected subset of the dataset
# 3. Produces probabilistic forecasts (7 quantiles) for a 3-day horizon, without any text input
# 4. Stacks consecutive forecast windows into batched backend calls (`BATCH_SIZE`)
# 5. Saves results per size for comparison (see the *Compare Results* notebook)
#
# **Note**:
#
# Chronos-3 is zero-shot, so each size's workflow and ONNX session are built once and shared across
# every target. This only holds when the benchmark runs sequentially (`N_PROCESSES = 1`): separate
# worker processes cannot share a live ONNX session and would load one copy of the model each.


# %% tags=["remove-cell"]
# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# %% [markdown]
# ## Setup
#
# Import the relevant components, and configure logging.

# %%
import logging
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import snapshot_download

from openstef_beam.benchmarking.benchmark_pipeline import BenchmarkContext
from openstef_beam.benchmarking.benchmarks.liander2024 import (
    Liander2024Category,
    Liander2024TargetProvider,
    create_liander2024_benchmark_runner,
)
from openstef_beam.benchmarking.callbacks.strict_execution_callback import StrictExecutionCallback
from openstef_beam.benchmarking.models.benchmark_target import BenchmarkTarget
from openstef_beam.benchmarking.storage.local_storage import LocalBenchmarkStorage
from openstef_core.types import LeadTime, Q
from openstef_foundation_models.integrations.beam import FoundationModelBacktestForecaster
from openstef_foundation_models.models import CheckpointVariant, Chronos3
from openstef_foundation_models.models.checkpoint import CheckpointRef, LocalCheckpoint
from openstef_foundation_models.presets.forecasting_workflow import (
    ForecastingWorkflowConfig,
    create_forecasting_workflow,
)
from openstef_models.utils.feature_selection import Include
from openstef_models.workflows.custom_forecasting_workflow import CustomForecastingWorkflow

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")

# %% [markdown]
# ## Configuration
#
# Pick which sizes to benchmark, which categories to include, the forecast horizon, and the quantiles.
# The defaults match the Chronos-2 benchmark: wind parks only, which keeps a first run short.

# %%
OUTPUT_PATH = Path("./benchmark_results")
# Real files, not HF-cache symlinks: safe_path_join rejects paths that resolve outside the dataset dir.
DATA_DIR = Path("./liander_dataset")

# Number of forecast windows Chronos-3 stacks into a single backend call. Results are written per
# run directory, so changing this only changes the batching, not the output location.
BATCH_SIZE = 16

# Run sequentially so the loaded model is reused across every target (see the note at the top).
N_PROCESSES = 1

# Which Liander2024 categories to benchmark. Set to None to run every category.
BENCHMARK_FILTER: list[Liander2024Category] | None = ["wind_park"]

# Sizes to run, smallest first. BASE is not published on the Hub yet, so it needs a local export
# (see CHRONOS3_ONNX_DIR below).
SIZES: list[Chronos3] = [Chronos3.TINY, Chronos3.MINI, Chronos3.SMALL]

# Forecast 3 days ahead, producing 7 quantile bands.
FORECAST_HORIZONS = [LeadTime.from_string("P3D")]
PREDICTION_QUANTILES = [Q(0.05), Q(0.1), Q(0.3), Q(0.5), Q(0.7), Q(0.9), Q(0.95)]

# %% [markdown]
# ## Select the checkpoints
#
# By default each size is pulled from the `OpenSTEF/chronos-3-onnx` Hub repository. Set
# `CHRONOS3_ONNX_DIR` to a local export directory instead. The directory must follow the layout written by
# `openstef-checkpoints export`: `<dir>/<slug>/<slug>.onnx` next to its `.metadata.json`. This is also how
# you benchmark `chronos-3-base`, which you export locally.

# %%
LOCAL_ONNX_DIR = os.environ.get("CHRONOS3_ONNX_DIR")


def checkpoint_for(size: Chronos3) -> CheckpointRef:
    """Return the checkpoint for one Chronos-3 size, from the local export directory when one is set.

    Args:
        size: The Chronos-3 size to load.

    Returns:
        A local checkpoint when `CHRONOS3_ONNX_DIR` is set, otherwise the dynamic Hub checkpoint.

    Raises:
        FileNotFoundError: If `CHRONOS3_ONNX_DIR` is set but the size's weights or metadata are missing.
    """
    if LOCAL_ONNX_DIR is None:
        return size.checkpoint(CheckpointVariant.DYNAMIC)
    return LocalCheckpoint(path=Path(LOCAL_ONNX_DIR) / size.value / f"{size.value}.onnx")


# %% [markdown]
# ## Build the workflow for a size
#
# `create_forecasting_workflow` resolves the checkpoint, builds the ONNX Runtime session once, and wraps a
# `Chronos3Forecaster` in a workflow that selects the target plus weather covariates and sorts quantiles.
# The Chronos-3 forecaster feeds the empty text inputs its graph requires, so no text is passed here.


# %%
def build_workflow(size: Chronos3) -> CustomForecastingWorkflow:
    """Build the zero-shot Chronos-3 workflow for one size, shared across every target.

    Args:
        size: The Chronos-3 size to build.

    Returns:
        The forecasting workflow wrapping the Chronos-3 forecaster for this size.
    """
    return create_forecasting_workflow(
        ForecastingWorkflowConfig(
            model="chronos3",
            checkpoint=checkpoint_for(size),
            quantiles=PREDICTION_QUANTILES,
            horizons=FORECAST_HORIZONS,
            target_column="load",
            # Same covariates as the Chronos-2 benchmark, so the two models are compared on equal inputs.
            selected_features=Include(
                "load",
                "shortwave_radiation",
                "wind_speed_80m",
                "temperature_2m",
            ),
        )
    )


# %% [markdown]
# ## Forecaster factory
#
# The benchmark calls the factory once per target. It wraps the shared workflow in a backtest adapter without
# rebuilding it, so the loaded ONNX session is reused for every location. Passing `batch_size` lets the
# pipeline forecast several windows in a single backend call instead of one at a time.


# %%
def make_forecaster_factory(
    workflow: CustomForecastingWorkflow,
) -> Callable[[BenchmarkContext, BenchmarkTarget], FoundationModelBacktestForecaster]:
    """Return a per-target factory that wraps one shared workflow without rebuilding it.

    Args:
        workflow: The workflow built once for a Chronos-3 size.

    Returns:
        A factory the benchmark calls for each target.
    """

    def factory(_context: BenchmarkContext, _target: BenchmarkTarget) -> FoundationModelBacktestForecaster:
        return FoundationModelBacktestForecaster.from_workflow(workflow, batch_size=BATCH_SIZE)

    return factory


# %% [markdown]
# ## Run the benchmark
#
# Downloads the dataset (cached after the first run), then backtests each selected size in turn.
# Each size gets its own results directory, `benchmark_results/Chronos3/<slug>`.
# `StrictExecutionCallback` raises on any target failure (remove it to skip failing targets silently).

# %%
if __name__ == "__main__":
    data_dir = Path(
        snapshot_download(repo_id="OpenSTEF/liander2024-stef-benchmark", repo_type="dataset", local_dir=DATA_DIR)
    )

    for size in SIZES:
        chronos3_factory = make_forecaster_factory(build_workflow(size))

        create_liander2024_benchmark_runner(
            data_dir=data_dir,
            storage=LocalBenchmarkStorage(base_path=OUTPUT_PATH / "Chronos3" / size.value),
            target_provider=Liander2024TargetProvider(data_dir=data_dir),
            callbacks=[StrictExecutionCallback()],
        ).run(
            forecaster_factory=chronos3_factory,
            run_name=size.value,
            n_processes=N_PROCESSES,
            filter_args=BENCHMARK_FILTER,
        )
