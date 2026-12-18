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
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% tags=["remove-cell"]
# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0
"""Compare pandas, eager Polars, scan-then-eager Polars, and lazy Polars."""

# %% [markdown]
# # Narwhals DataFrame Backend Benchmark
#
# This experiment compares the complete feature-engineering tutorial pipeline
# and the forecasting quickstart workflow on pandas, eager Polars, scan-then-eager
# Polars, and full-lazy Polars. It checks outputs before timing and makes no
# performance pass/fail assumption.
#
# Install the notebook dependencies with `uv sync --all-extras --all-groups --all-packages`.
# The Liander fixture is downloaded by OpenSTEF on first use and then cached.
#
# Each timed case runs in a fresh process. The parent samples peak resident set
# size with psutil; the worker reports warmup-excluded samples, median, and
# interquartile spread. Input materialization, internal lazy collections, and
# explicit final output collection are reported separately. Workflow fit and
# predict include estimator-boundary work.

# %%
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pandas as pd
import psutil
from IPython.display import display
from pandas.testing import assert_frame_equal

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "examples/benchmarks/narwhals_backend_benchmark.py").is_file():
    parent = PROJECT_ROOT.parent
    if parent == PROJECT_ROOT:
        raise RuntimeError("Could not locate the OpenSTEF checkout root from the notebook working directory.")
    PROJECT_ROOT = parent
sys.path.insert(0, str(PROJECT_ROOT))

from examples.benchmarks.narwhals_backend_benchmark import (
    Backend,
    Workload,
    build_preprocessing_pipeline,
    build_workflow,
    load_source_dataset,
    materialize_dataset,
    preprocessing_input,
    to_pandas,
    workflow_inputs,
)

BACKENDS: tuple[Backend, ...] = ("pandas", "polars", "polars_scan_collect", "polars_lazy")
WARMUPS = 1
REPEATS = 3
PREPROCESSING_SCALE_FACTORS = (1, 2)
WORKFLOW_SCALE_FACTORS = (1,)
BASELINE_ROOT = (
    Path(os.environ["OPENSTEF_BENCHMARK_BASELINE_ROOT"]) if os.getenv("OPENSTEF_BENCHMARK_BASELINE_ROOT") else None
)
BASELINE_PYTHON = (
    Path(os.environ["OPENSTEF_BENCHMARK_BASELINE_PYTHON"]) if os.getenv("OPENSTEF_BENCHMARK_BASELINE_PYTHON") else None
)

if (BASELINE_ROOT is None) != (BASELINE_PYTHON is None):
    raise ValueError("Set both OPENSTEF_BENCHMARK_BASELINE_ROOT and OPENSTEF_BENCHMARK_BASELINE_PYTHON.")

# %% [markdown]
# ## Environment
#
# Record this table with the benchmark results. CPU count and platform details
# matter when comparing separate machines or baseline worktrees.

# %%
environment = {
    "python": sys.version.split()[0],
    "openstef-core": version("openstef-core"),
    "openstef-models": version("openstef-models"),
    "narwhals": version("narwhals"),
    "pandas": pd.__version__,
    "polars": version("polars"),
    "platform": platform.platform(),
    "processor": platform.processor() or "unknown",
    "logical CPUs": psutil.cpu_count(logical=True),
}
display(pd.DataFrame([environment]).T.rename(columns={0: "value"}))

# %% [markdown]
# ## Correctness
#
# Both workloads use the same fixed Liander data window. The scale factor
# repeats the fixture at contiguous timestamps, giving deterministic larger
# inputs without introducing a second data source. The fixture is loaded in
# Polars; pandas is only an explicit comparison backend. Values are aligned by
# timestamp before comparison. Preprocessing allows 1e-6 absolute error for
# float32 source columns; workflow predictions allow 1 load unit absolute error
# and 1e-5 relative error at the NumPy/XGBoost boundary.

# %%
source = load_source_dataset(scale_factor=1)
lazy_source = load_source_dataset(scale_factor=1, lazy=True)
preprocessing_outputs: dict[Backend, pd.DataFrame] = {}
preprocessing_features: dict[Backend, list[str]] = {}

for backend in BACKENDS:
    backend_source = lazy_source if backend in ("polars_lazy", "polars_scan_collect") else source
    dataset = preprocessing_input(backend_source, backend, scale_factor=1)
    if backend == "polars_scan_collect":
        dataset = materialize_dataset(dataset)
    transformed = build_preprocessing_pipeline().fit_transform(dataset)
    preprocessing_outputs[backend] = to_pandas(transformed)
    preprocessing_features[backend] = transformed.feature_names

reference_preprocessing = preprocessing_outputs["pandas"]
for backend in ("polars", "polars_scan_collect", "polars_lazy"):
    if preprocessing_features[backend] != preprocessing_features["pandas"]:
        message = f"{backend} preprocessing feature names differ from pandas."
        raise AssertionError(message)
    assert_frame_equal(
        preprocessing_outputs[backend],
        reference_preprocessing,
        check_dtype=False,
        check_exact=False,
        atol=1e-6,
        rtol=1e-6,
    )

workflow_outputs: dict[Backend, pd.DataFrame] = {}
workflow_metadata: dict[Backend, tuple[object, ...]] = {}
for backend in BACKENDS:
    if backend == "polars_scan_collect":
        backend_source = materialize_dataset(lazy_source)
        input_backend: Backend = "polars"
    else:
        backend_source = lazy_source if backend == "polars_lazy" else source
        input_backend = backend
    train_data, predict_data, forecast_start = workflow_inputs(backend_source, input_backend, scale_factor=1)
    workflow = build_workflow()
    fit_result = workflow.fit(train_data)
    if fit_result is None:
        message = f"{backend} workflow fit returned no fitted workflow."
        raise AssertionError(message)
    forecast = workflow.predict(predict_data, forecast_start=forecast_start)
    workflow_outputs[backend] = to_pandas(forecast)
    workflow_metadata[backend] = (
        forecast.forecast_start,
        forecast.sample_interval,
        forecast.target_column,
        forecast.quantiles,
    )

reference_workflow = workflow_outputs["pandas"]
for backend in ("polars", "polars_lazy"):
    if workflow_metadata[backend] != workflow_metadata["pandas"]:
        message = f"{backend} forecast metadata differs from pandas."
        raise AssertionError(message)
    assert_frame_equal(
        workflow_outputs[backend],
        reference_workflow,
        check_dtype=False,
        check_exact=False,
        atol=1.0,
        rtol=1e-5,
    )

print("Correctness checks passed: schemas, timestamps, feature values, forecast values, and forecast metadata.")

# %% [markdown]
# ## Isolated Measurements
#
# Inputs are loaded and filtered before the timer starts. Scan-then-eager workers
# report their single collection per repeat. A worker runs one
# workload/backend/scale case and reports its own timing samples. This notebook
# samples the worker's RSS until it exits; the peak includes fixture loading,
# input preparation, warmups, and measured repeats.


# %%
def run_isolated_case(
    workload: Workload,
    backend: Backend,
    *,
    scale_factor: int,
    python_executable: Path,
    working_directory: Path,
) -> dict[str, object]:
    """Run one benchmark case in a fresh worker and attach sampled peak RSS."""
    command = [
        str(python_executable),
        "-m",
        "examples.benchmarks.narwhals_backend_benchmark",
        "--workload",
        workload,
        "--backend",
        backend,
        "--scale-factor",
        str(scale_factor),
        "--warmups",
        str(WARMUPS),
        "--repeats",
        str(REPEATS),
    ]
    worker = subprocess.Popen(  # noqa: S603 - fixed argv, no shell interpretation
        command,
        cwd=working_directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child = psutil.Process(worker.pid)
    peak_rss_bytes = child.memory_info().rss
    while worker.poll() is None:
        try:
            peak_rss_bytes = max(peak_rss_bytes, child.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.01)
    stdout, stderr = worker.communicate()
    if worker.returncode:
        message = f"Benchmark worker failed ({worker.returncode}):\n{stderr[-4000:]}"
        raise RuntimeError(message)
    output_lines = stdout.strip().splitlines()
    if not output_lines:
        raise RuntimeError("Benchmark worker returned no JSON result.")
    result = cast(dict[str, object], json.loads(output_lines[-1]))
    result["peak_rss_mib"] = peak_rss_bytes / (1024 * 1024)
    return result


def summarize_milliseconds(result: dict[str, object], field: str) -> tuple[float | None, float | None]:
    """Return the median sample time and interquartile spread in milliseconds."""
    samples = cast(list[float], result[field])
    if not samples:
        return None, None
    if len(samples) == 1:
        return samples[0] * 1000, None
    lower, median, upper = statistics.quantiles(samples, n=4, method="inclusive")
    return median * 1000, (upper - lower) * 1000


def add_summary_row(
    rows: list[dict[str, object]],
    result: dict[str, object],
    *,
    implementation: str,
) -> None:
    """Append one worker result as a presentation-ready table row."""
    row: dict[str, object] = {
        "implementation": implementation,
        "workload": result["workload"],
        "backend": result["backend"],
        "scale": result["scale_factor"],
        "rows": result["row_count"],
        "columns": result["column_count"],
        "peak RSS MiB": round(cast(float, result["peak_rss_mib"]), 1),
    }
    for field in (
        "input_collect_seconds",
        "pipeline_call_seconds",
        "internal_collect_seconds",
        "collect_seconds",
        "fit_seconds",
        "predict_seconds",
        "total_seconds",
    ):
        median, spread = summarize_milliseconds(result, field)
        label = field.removesuffix("_seconds").replace("_", " ")
        row[f"{label} median ms"] = None if median is None else round(median, 1)
        row[f"{label} IQR ms"] = None if spread is None else round(spread, 1)
    internal_collect_counts = cast(list[int], result["internal_collect_calls"])
    row["internal collect calls"] = int(statistics.median(internal_collect_counts)) if internal_collect_counts else None
    input_collect_counts = cast(list[int], result["input_collect_calls"])
    row["input collect calls"] = int(statistics.median(input_collect_counts)) if input_collect_counts else None
    rows.append(row)


measurement_rows: list[dict[str, object]] = []
for workload, scale_factors in (
    ("preprocessing", PREPROCESSING_SCALE_FACTORS),
    ("workflow", WORKFLOW_SCALE_FACTORS),
):
    for scale_factor in scale_factors:
        for backend in BACKENDS:
            measured = run_isolated_case(
                cast(Workload, workload),
                backend,
                scale_factor=scale_factor,
                python_executable=Path(sys.executable),
                working_directory=PROJECT_ROOT,
            )
            add_summary_row(measurement_rows, measured, implementation="shared Narwhals")

if BASELINE_ROOT is not None and BASELINE_PYTHON is not None:
    for workload, scale_factors in (
        ("preprocessing", PREPROCESSING_SCALE_FACTORS),
        ("workflow", WORKFLOW_SCALE_FACTORS),
    ):
        for scale_factor in scale_factors:
            measured = run_isolated_case(
                cast(Workload, workload),
                "pandas",
                scale_factor=scale_factor,
                python_executable=BASELINE_PYTHON,
                working_directory=BASELINE_ROOT,
            )
            add_summary_row(measurement_rows, measured, implementation="direct pandas baseline")

measurements = pd.DataFrame(measurement_rows).sort_values(
    ["workload", "scale", "implementation", "backend"], ignore_index=True
)
display(measurements)

# %% [markdown]
# ## Direct-Pandas Baseline
#
# To include the pre-change implementation, choose the commit immediately
# before the Narwhals experiment and create a worktree. Copy this shared worker
# into that checkout, install its project dependencies, then set both
# environment variables before launching this notebook:
#
# ```bash
# git worktree add ../openstef-pandas-baseline <PRE_NARWHALS_REVISION>
# cp examples/benchmarks/narwhals_backend_benchmark.py \\
#   ../openstef-pandas-baseline/examples/benchmarks/narwhals_backend_benchmark.py
# uv sync --project ../openstef-pandas-baseline --all-extras --all-groups --all-packages
# export OPENSTEF_BENCHMARK_BASELINE_ROOT="$(cd ../openstef-pandas-baseline && pwd)"
# export OPENSTEF_BENCHMARK_BASELINE_PYTHON="$OPENSTEF_BENCHMARK_BASELINE_ROOT/.venv/bin/python"
# ```
#
# The notebook will run the same pandas workloads through that worker in
# isolated processes. Keep dependency versions aligned with the candidate
# environment and retain both environment tables with the measurements. The
# direct baseline is an additional reference row; it does not duplicate any
# OpenSTEF production transform implementation.
