"""Summarize GBLinear Liander 2024 backend runs and compare their outputs."""

# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import cast

from openstef_core.datasets import TimeSeriesDataset

OUTPUT_PATH = Path(os.environ.get("OPENSTEF_BENCHMARK_OUTPUT", "./benchmark_results"))
DATAFRAME_MODES = ("pandas", "polars", "polars_scan_collect", "polars_lazy")
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-8


@dataclass(frozen=True)
class EquivalenceCheck:
    mode: str
    artifact: str
    reference_count: int
    candidate_count: int
    matched_count: int
    mismatches: list[str]

    @property
    def passed(self) -> bool:
        return not self.mismatches and self.reference_count > 0


def _same_value(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, Real) and isinstance(right, Real):
        left_number = float(left)
        right_number = float(right)
        if math.isnan(left_number) and math.isnan(right_number):
            return True
        return math.isclose(
            left_number,
            right_number,
            rel_tol=RELATIVE_TOLERANCE,
            abs_tol=ABSOLUTE_TOLERANCE,
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same_value(left[key], right[key]) for key in left)
    if (
        isinstance(left, Sequence)
        and isinstance(right, Sequence)
        and not isinstance(left, (str, bytes))
        and not isinstance(right, (str, bytes))
    ):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _artifact_files(root: Path, filename: str) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    return {path.relative_to(root).parent.as_posix(): path for path in root.rglob(filename)}


def _prediction_payload(path: Path) -> dict[str, object]:
    dataset = TimeSeriesDataset.read_parquet(path, backend="polars")
    return {
        "sample_interval": dataset.sample_interval,
        "feature_names": dataset.feature_names,
        "data": dataset.data.to_dict(as_series=False),
    }


def _compare_artifacts(
    mode: str,
    artifact: str,
    reference_files: dict[str, Path],
    candidate_files: dict[str, Path],
) -> EquivalenceCheck:
    mismatches: list[str] = []
    reference_keys = set(reference_files)
    candidate_keys = set(candidate_files)
    missing = sorted(reference_keys - candidate_keys)
    extra = sorted(candidate_keys - reference_keys)
    if not reference_keys:
        mismatches.append("no pandas reference artifacts found")
    if missing:
        mismatches.append(f"missing {len(missing)} artifacts: {', '.join(missing[:5])}")
    if extra:
        mismatches.append(f"unexpected {len(extra)} artifacts: {', '.join(extra[:5])}")

    matched_count = 0
    for key in sorted(reference_keys & candidate_keys):
        try:
            if artifact == "predictions":
                reference = _prediction_payload(reference_files[key])
                candidate = _prediction_payload(candidate_files[key])
            else:
                reference = json.loads(reference_files[key].read_text(encoding="utf-8"))
                candidate = json.loads(candidate_files[key].read_text(encoding="utf-8"))
        except Exception as error:
            mismatches.append(f"{key}: could not read artifact ({type(error).__name__}: {error})")
            continue
        if not _same_value(reference, candidate):
            mismatches.append(f"{key}: values differ")
        else:
            matched_count += 1

    return EquivalenceCheck(
        mode=mode,
        artifact=artifact,
        reference_count=len(reference_keys),
        candidate_count=len(candidate_keys),
        matched_count=matched_count,
        mismatches=mismatches,
    )


def _read_run_records(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    payload = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
    raw_runs = payload.get("runs", [])
    if not isinstance(raw_runs, list):
        return {}
    records: dict[str, dict[str, object]] = {}
    for raw_run in raw_runs:
        if isinstance(raw_run, dict) and isinstance(raw_run.get("mode"), str):
            records[cast(str, raw_run["mode"])] = cast(dict[str, object], raw_run)
    return records


def _format_runtime(record: dict[str, object]) -> str:
    value = record.get("elapsed_seconds")
    return f"{value:.1f}s" if isinstance(value, Real) else "not recorded"


def _format_memory(record: dict[str, object]) -> str:
    value = record.get("peak_process_tree_rss_bytes")
    return f"{value / 1024**3:.2f} GiB" if isinstance(value, Real) else "not recorded"


def _render_overview(
    run_records: dict[str, dict[str, object]], checks: list[EquivalenceCheck]
) -> tuple[str, bool]:
    check_lookup = {(check.mode, check.artifact): check for check in checks}
    rows = [
        "# Liander 2024 GBLinear Backend Comparison",
        "",
        f"Numeric comparison tolerance: `rtol={RELATIVE_TOLERANCE}`, `atol={ABSOLUTE_TOLERANCE}`.",
        "Peak memory is sampled aggregate RSS for the runner and descendants at 100 ms intervals; shared pages may be counted more than once.",
        "",
        "| Mode | Status | Runtime | Peak RSS | Prediction targets | Evaluation sets | Equivalent to pandas |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    all_passed = True
    for mode in DATAFRAME_MODES:
        record = run_records.get(mode, {})
        prediction_check = check_lookup[(mode, "predictions")]
        metrics_check = check_lookup[(mode, "metrics")]
        status = str(record.get("status", "missing"))
        passed = status == "completed" and prediction_check.passed and metrics_check.passed
        all_passed = all_passed and passed
        rows.append(
            "| {mode} | {status} | {runtime} | {memory} | {prediction_count} | {metrics_count} | {equivalent} |".format(
                mode=mode,
                status=status,
                runtime=_format_runtime(record),
                memory=_format_memory(record),
                prediction_count=f"{prediction_check.matched_count}/{prediction_check.reference_count}",
                metrics_count=f"{metrics_check.matched_count}/{metrics_check.reference_count}",
                equivalent="PASS" if passed else "FAIL",
            )
        )
        for check in (prediction_check, metrics_check):
            for mismatch in check.mismatches:
                rows.append(f"\n- `{mode}` {check.artifact}: {mismatch}")
        if status == "failed" and "error" in record:
            rows.append(f"\n- `{mode}` run error: {record['error']}")

    rows.extend(
        [
            "",
            "Predictions are compared per target, including timestamps, feature names, sample interval, and numeric values. Evaluation metric JSON is compared per target and evaluation subset.",
            "",
        ]
    )
    return "\n".join(rows), all_passed


def main() -> None:
    """Write a Markdown overview and fail when runs or equivalence checks are incomplete."""
    run_records = _read_run_records(OUTPUT_PATH / "run_metrics.json")
    reference_root = OUTPUT_PATH / "pandas" / "gblinear"
    reference_predictions = _artifact_files(reference_root / "backtest", "predictions.parquet")
    reference_metrics = _artifact_files(reference_root / "evaluation", "metrics.json")

    checks: list[EquivalenceCheck] = []
    for mode in DATAFRAME_MODES:
        mode_root = OUTPUT_PATH / mode / "gblinear"
        checks.extend(
            [
                _compare_artifacts(
                    mode,
                    "predictions",
                    reference_predictions,
                    _artifact_files(mode_root / "backtest", "predictions.parquet"),
                ),
                _compare_artifacts(
                    mode,
                    "metrics",
                    reference_metrics,
                    _artifact_files(mode_root / "evaluation", "metrics.json"),
                ),
            ]
        )

    overview, passed = _render_overview(run_records, checks)
    overview_path = OUTPUT_PATH / "overview.md"
    overview_path.parent.mkdir(parents=True, exist_ok=True)
    overview_path.write_text(overview, encoding="utf-8")
    print(overview)
    print(f"\nOverview written to {overview_path}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


__all__ = ["main"]
