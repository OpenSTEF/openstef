# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from openstef_beam.analysis.plots import ForecastVersionPlotter
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.types import Quantile

HOUR = pd.Timedelta("1h")


def _versioned(issues: dict[str, list[float]]) -> TimeSeriesDataset:
    """Hourly forecasts per issue time; P10/P50/P90 are value-1/value/value+1."""
    frames = [
        pd.DataFrame(
            {"available_at": pd.Timestamp(issued), "quantile_P50": values},
            index=pd.date_range(issued, periods=len(values), freq="h"),
        )
        for issued, values in issues.items()
    ]
    data = pd.concat(frames)
    data["quantile_P10"] = data["quantile_P50"] - 1
    data["quantile_P90"] = data["quantile_P50"] + 1
    return TimeSeriesDataset(data, sample_interval=HOUR)


@pytest.fixture
def plotter() -> ForecastVersionPlotter:
    return ForecastVersionPlotter(
        bands=[(Quantile(0.1), Quantile(0.9))],
        lookback=timedelta(hours=1),
        lookahead=timedelta(hours=3),
        sample_interval=timedelta(hours=1),
    )


def _y(fig: go.Figure, frame: go.Frame, name: str) -> list[float]:
    """Y-values in ``frame`` of the last trace in ``fig`` called ``name``."""
    index = max(i for i, trace in enumerate(fig.data) if trace.name == name)
    return list(frame.data[index].y)


def test_plot_shows_latest_forecast_issued_at_or_before_each_issue_time(plotter: ForecastVersionPlotter):
    # Arrange
    run_a = _versioned({"2024-01-01 00:00": [10, 11, 12, 13], "2024-01-01 02:00": [20, 21, 22, 23]})
    run_b = _versioned({"2024-01-01 01:00": [30, 31, 32, 33]})

    # Act
    fig = plotter.add_model("a", run_a).add_model("b", run_b).plot()

    # Assert
    # One frame per union of issue times; the initial traces equal the first frame
    assert [frame.name for frame in fig.frames] == ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]
    assert [list(trace.y) for trace in fig.data] == [list(trace.y) for trace in fig.frames[0].data]
    medians = {frame.name: (_y(fig, frame, "a P50"), _y(fig, frame, "b P50")) for frame in fig.frames}
    # Run b has no forecast yet at 00:00
    assert medians["2024-01-01 00:00"] == ([10, 11, 12, 13], [])
    # At 01:00 run a still shows its 00:00 forecast, clipped to the issue time
    assert medians["2024-01-01 01:00"] == ([11, 12, 13], [30, 31, 32, 33])
    assert medians["2024-01-01 02:00"] == ([20, 21, 22, 23], [31, 32, 33])


def test_plot_draws_band_filled_from_lower_to_upper_quantile(plotter: ForecastVersionPlotter):
    # Arrange
    run = _versioned({"2024-01-01 00:00": [10, 11]})

    # Act
    fig = plotter.add_model("a", run).plot()

    # Assert
    lower, upper, _ = fig.data
    assert (lower.name, upper.name) == ("a P10-P90", "a P10-P90")
    assert (list(lower.y), list(upper.y)) == ([9, 10], [11, 12])
    # Only the upper trace fills (down to the lower) and shows in the legend; both toggle together
    assert (lower.fill, upper.fill) == (None, "tonexty")
    assert (lower.showlegend, upper.showlegend) == (False, None)
    assert lower.legendgroup == upper.legendgroup


def test_plot_splits_measurements_at_issue_time_and_breaks_line_at_missing_samples(plotter: ForecastVersionPlotter):
    # Arrange
    run = _versioned({"2024-01-01 02:00": [1, 2, 3, 4]})
    index = pd.date_range("2024-01-01", periods=8, freq="h")
    measurements = pd.Series(range(8), index=index, dtype=float).drop(index[3])

    # Act
    fig = plotter.add_model("a", run).add_measurements(measurements).add_limit(5.0, "Max").plot()

    # Assert
    frame = fig.frames[0]
    # Lookback of 1h before and lookahead of 3h after the 02:00 issue time; both parts include the issue time
    assert _y(fig, frame, "Realized") == [1.0, 2.0]
    np.testing.assert_array_equal(_y(fig, frame, "Realized (future)"), [2.0, np.nan, 4.0, 5.0])
    assert _y(fig, frame, "Max") == [5.0, 5.0]


def test_plot_moves_window_per_issue_time_with_fixed_y_range(plotter: ForecastVersionPlotter):
    # Arrange
    run = _versioned({"2024-01-01 00:00": [10], "2024-01-01 01:00": [15]})

    # Act
    fig = plotter.add_model("a", run).add_limit(20.0).plot()

    # Assert
    issued_at = datetime.fromisoformat("2024-01-01T01:00:00")
    layout = fig.frames[1].layout
    assert list(layout.xaxis.range) == [issued_at - timedelta(hours=1), issued_at + timedelta(hours=3)]
    assert layout.shapes[0].x0 == issued_at
    # Spans all frames (P10 of 9 up to the limit of 20) with 5% padding, since frames don't autorange
    assert list(fig.layout.yaxis.range) == pytest.approx([8.45, 20.55])


def test_plot_includes_issue_times_between_start_and_end_inclusive(plotter: ForecastVersionPlotter):
    # Arrange
    run = _versioned({f"2024-01-01 0{hour}:00": [hour] for hour in range(4)})

    # Act
    fig = plotter.add_model("a", run).plot(
        start=datetime.fromisoformat("2024-01-01T01:00:00"), end=datetime.fromisoformat("2024-01-01T02:00:00")
    )

    # Assert
    assert [frame.name for frame in fig.frames] == ["2024-01-01 01:00", "2024-01-01 02:00"]


@pytest.mark.parametrize(
    ("drop_column", "match"),
    [
        pytest.param("available_at", "not versioned", id="unversioned"),
        pytest.param("quantile_P90", r"miss quantile columns \['quantile_P90'\]", id="missing_quantile"),
    ],
)
def test_add_model_raises_when_predictions_are_invalid(plotter: ForecastVersionPlotter, drop_column: str, match: str):
    # Arrange
    data = _versioned({"2024-01-01 00:00": [1]}).data.drop(columns=drop_column)
    predictions = TimeSeriesDataset(data, sample_interval=HOUR)

    # Act & Assert
    with pytest.raises(ValueError, match=match):
        plotter.add_model("a", predictions)


def test_plot_raises_when_no_models_added(plotter: ForecastVersionPlotter):
    # Act & Assert
    with pytest.raises(ValueError, match="No models have been added"):
        plotter.plot()


@pytest.mark.parametrize(
    ("max_frames", "start", "match"),
    [
        pytest.param(10, "2024-02-01T00:00:00", "Found 0 issue times", id="none_in_range"),
        pytest.param(1, None, "Found 2 issue times", id="more_than_max_frames"),
    ],
)
def test_plot_raises_when_issue_time_count_out_of_bounds(
    plotter: ForecastVersionPlotter, max_frames: int, start: str | None, match: str
):
    # Arrange
    plotter = plotter.model_copy(update={"max_frames": max_frames})
    plotter.add_model("a", _versioned({"2024-01-01 00:00": [1], "2024-01-01 01:00": [2]}))

    # Act & Assert
    with pytest.raises(ValueError, match=match):
        plotter.plot(start=datetime.fromisoformat(start) if start else None)
