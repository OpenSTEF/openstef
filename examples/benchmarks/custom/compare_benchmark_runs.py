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
    2. Then run this script to generate side-by-side comparison plots and an
       interactive forecast version explorer for one target.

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

from pathlib import Path
from typing import cast

from openstef_beam.analysis.models import RunName
from openstef_beam.benchmarking import BenchmarkComparisonPipeline, LocalBenchmarkStorage
from openstef_beam.benchmarking.benchmarks import create_liander2024_benchmark_runner
from openstef_beam.benchmarking.benchmarks.liander2024 import LIANDER2024_ANALYSIS_CONFIG
from openstef_beam.benchmarking.storage import BenchmarkStorage

# One storage per run — keys are human-readable labels shown in comparison plots.
run_storages: dict[RunName, BenchmarkStorage] = {
    "ExampleBaseline": LocalBenchmarkStorage(base_path=Path("./benchmark_results/ExampleBaseline")),
    "GBLinear": LocalBenchmarkStorage(base_path=Path("./benchmark_results/GBLinear")),
}

# Check that results exist.
for name, storage in run_storages.items():
    base_path = cast(LocalBenchmarkStorage, storage).base_path
    if not base_path.exists():
        msg = f"Benchmark directory not found for '{name}': {base_path}. Run the benchmarks first."
        raise FileNotFoundError(msg)

# %% [markdown]
# ## Run comparison
#
# The pipeline loads predictions from each run, re-evaluates them, and produces
# comparison visualizations.

# %%
# Reuse the Liander 2024 target provider.
OUTPUT_PATH = Path("./benchmark_results_comparison/liander2024")
target_provider = create_liander2024_benchmark_runner(
    storage=LocalBenchmarkStorage(base_path=OUTPUT_PATH),
).target_provider

# Run the comparison — generates global, group, and per-target HTML plots.
comparison = BenchmarkComparisonPipeline(
    analysis_config=LIANDER2024_ANALYSIS_CONFIG,
    storage=LocalBenchmarkStorage(base_path=OUTPUT_PATH),
    target_provider=target_provider,
)
comparison.run(run_data=run_storages)

# %% [markdown]
# ## Explore forecast versions
#
# Step through the forecasts of each run per issue time for a single target, using
# [`ForecastVersionPlotter`](https://openstef.github.io/openstef/api/generated/openstef_beam.analysis.plots.ForecastVersionPlotter.html).
# Use the slider to move between issue times and click the legend to toggle runs and quantile bands.
# Every slider step embeds its own data, so keep the period short.

# %%
from datetime import timedelta

from openstef_beam.analysis.plots import ForecastVersionPlotter

target = target_provider.get_targets()[0]
start = target.benchmark_start
end = start + timedelta(days=7)

plotter = ForecastVersionPlotter()
for name, storage in run_storages.items():
    predictions = storage.load_backtest_output(target).filter_by_range(start=start, end=end + plotter.lookahead)
    plotter.add_model(name, predictions)

measurements = target_provider.get_measurements_for_target(target).select_version().data[target_provider.target_column]
plotter.add_measurements(measurements.loc[start - plotter.lookback : end + plotter.lookahead])

if target.upper_limit is not None and target.lower_limit is not None:
    plotter.add_limit(target.upper_limit, "Upper Limit").add_limit(target.lower_limit, "Lower Limit")
elif target.limit is not None:
    plotter.add_limit(target.limit, "Upper Limit").add_limit(-target.limit, "Lower Limit")

fig = plotter.plot(title=target.description, start=start, end=end)
versions_path = OUTPUT_PATH / "forecast_versions" / f"{target.name}.html"
versions_path.parent.mkdir(parents=True, exist_ok=True)
fig.write_html(versions_path, include_plotlyjs="cdn", auto_play=False)
fig.show()
