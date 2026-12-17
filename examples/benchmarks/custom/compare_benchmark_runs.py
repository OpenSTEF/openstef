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
# # Compare Benchmark Runs
#
# Generate side-by-side comparison plots from multiple benchmark runs.
# Uses [`BenchmarkComparisonPipeline`](https://openstef.github.io/openstef/api/generated/openstef_beam.benchmarking.BenchmarkComparisonPipeline.html)
# to produce global, per-group, and per-target HTML visualizations.
#
# **Prerequisites:** Run at least two models first (e.g. via `run_liander2024_benchmark.py`).

# %% tags=["remove-cell"]
"""Compare benchmark results from different runs on the Liander 2024 dataset.

Usage:
    1. First run at least two models with run_liander2024_benchmark.py
       (e.g. ExampleBaseline and GBLinear).
    2. Then run this script to generate side-by-side comparison plots.

Output is saved to ./benchmark_results_comparison/liander2024/.
"""

# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

# %% [markdown]
# ## Setup
#
# Point at the result directories from your benchmark runs.

# %%

import json
import os
from pathlib import Path
from typing import cast

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from openstef_beam.analysis.models import RunName
from openstef_beam.benchmarking import BenchmarkComparisonPipeline, LocalBenchmarkStorage
from openstef_beam.benchmarking.benchmarks import create_liander2024_benchmark_runner
from openstef_beam.benchmarking.benchmarks.liander2024 import LIANDER2024_ANALYSIS_CONFIG
from openstef_beam.benchmarking.storage import BenchmarkStorage

# Override these paths and labels to compare other benchmark runs.
first_run_name = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_FIRST_NAME", "ExampleBaseline")
first_run_path = Path(
    os.environ.get("OPENSTEF_BENCHMARK_COMPARE_FIRST_PATH", "./benchmark_results/ExampleBaseline")
)
second_run_name = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_SECOND_NAME", "GBLinear")
second_run_path = Path(os.environ.get("OPENSTEF_BENCHMARK_COMPARE_SECOND_PATH", "./benchmark_results/GBLinear"))
third_run_name = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_THIRD_NAME")
third_run_path = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_THIRD_PATH")
first_metrics_path = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_FIRST_METRICS_PATH")
second_metrics_path = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_SECOND_METRICS_PATH")
third_metrics_path = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_THIRD_METRICS_PATH")

run_configurations: list[tuple[RunName, Path]] = [
    (first_run_name, first_run_path),
    (second_run_name, second_run_path),
]
if (third_run_name is None) != (third_run_path is None):
    msg = "Set both OPENSTEF_BENCHMARK_COMPARE_THIRD_NAME and OPENSTEF_BENCHMARK_COMPARE_THIRD_PATH."
    raise ValueError(msg)
if third_run_name is not None and third_run_path is not None:
    run_configurations.append((third_run_name, Path(third_run_path)))

run_storages: dict[RunName, BenchmarkStorage] = {
    name: LocalBenchmarkStorage(base_path=path) for name, path in run_configurations
}
if len(run_storages) != len(run_configurations):
    msg = "Run labels must be unique."
    raise ValueError(msg)

# Check that results exist.
for name, storage in run_storages.items():
    base_path = cast(LocalBenchmarkStorage, storage).base_path
    if not base_path.exists():
        msg = f"Benchmark directory not found for '{name}': {base_path}. Run the benchmarks first."
        raise FileNotFoundError(msg)


def write_runtime_memory_comparison(
    run_names: list[RunName], metrics_paths: list[Path], output_path: Path
) -> None:
    """Write an interactive comparison of completed run duration and peak memory."""
    if len(run_names) != len(metrics_paths):
        msg = "Provide exactly one metrics file for each run."
        raise ValueError(msg)

    run_records: list[dict[str, object]] = []
    for metrics_path in metrics_paths:
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(metrics_data, dict) or not isinstance(metrics_data.get("runs"), list):
            msg = f"Invalid benchmark metrics file: {metrics_path}"
            raise TypeError(msg)
        records = metrics_data["runs"]
        if len(records) != 1 or not isinstance(records[0], dict):
            msg = f"Expected one run record in: {metrics_path}"
            raise ValueError(msg)
        record = records[0]
        if record.get("status") != "completed":
            msg = f"Only completed runs can be compared: {metrics_path}"
            raise ValueError(msg)
        run_records.append(record)

    elapsed_seconds = [record.get("elapsed_seconds") for record in run_records]
    peak_rss_bytes = [record.get("peak_process_tree_rss_bytes") for record in run_records]
    if not all(isinstance(value, (int, float)) for value in elapsed_seconds + peak_rss_bytes):
        msg = "Run metrics must include numeric elapsed_seconds and peak_process_tree_rss_bytes values."
        raise ValueError(msg)

    elapsed_minutes = [float(value) / 60 for value in elapsed_seconds]
    peak_rss_gib = [float(value) / 1024**3 for value in peak_rss_bytes]
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Elapsed time", "Peak process-tree memory"))
    colors = ["#167D9A", "#D06B3C", "#4C956C"][: len(run_names)]
    figure.add_trace(
        go.Bar(
            x=list(run_names),
            y=elapsed_minutes,
            marker_color=colors,
            text=[f"{value:.1f} min" for value in elapsed_minutes],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f} min<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=list(run_names),
            y=peak_rss_gib,
            marker_color=colors,
            text=[f"{value:.2f} GiB" for value in peak_rss_gib],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.2f} GiB<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.update_yaxes(title_text="Minutes", rangemode="tozero", row=1, col=1)
    figure.update_yaxes(title_text="GiB", rangemode="tozero", row=1, col=2)
    figure.update_layout(
        title="Liander 2024 Benchmark Runtime and Memory",
        template="plotly_white",
        showlegend=False,
        height=460,
        margin={"t": 90, "b": 60, "l": 65, "r": 35},
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(output_path, include_plotlyjs="cdn")

# %% [markdown]
# ## Run comparison
#
# The pipeline loads predictions from each run, re-evaluates them, and produces
# comparison visualizations.

# %%
# Reuse the Liander 2024 target provider.
OUTPUT_PATH = Path(os.environ.get("OPENSTEF_BENCHMARK_COMPARE_OUTPUT", "./benchmark_results_comparison/liander2024"))
STRICT_COMPARISON = os.environ.get("OPENSTEF_BENCHMARK_COMPARE_STRICT", "1") != "0"
target_provider = create_liander2024_benchmark_runner(
    storage=LocalBenchmarkStorage(base_path=OUTPUT_PATH),
).target_provider

# Run the comparison — generates global, group, and per-target HTML plots.
comparison = BenchmarkComparisonPipeline(
    analysis_config=LIANDER2024_ANALYSIS_CONFIG,
    storage=LocalBenchmarkStorage(base_path=OUTPUT_PATH),
    target_provider=target_provider,
)
comparison.run(run_data=run_storages, strict=STRICT_COMPARISON)

metrics_paths = [first_metrics_path, second_metrics_path]
if third_run_name is not None:
    metrics_paths.append(third_metrics_path)

if any(metrics_paths):
    if not all(metrics_paths):
        msg = "Provide a metrics path for every run to generate the runtime/memory chart."
        raise ValueError(msg)
    write_runtime_memory_comparison(
        run_names=list(run_storages),
        metrics_paths=[Path(path) for path in metrics_paths if path is not None],
        output_path=OUTPUT_PATH / "runtime_memory_comparison.html",
    )
