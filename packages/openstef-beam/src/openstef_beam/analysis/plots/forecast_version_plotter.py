# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Versioned forecast plotting for comparing forecast issue times.

This module provides an interactive plot that steps through forecast issue times,
showing the forecast each run had available at that moment next to the measurements.
"""

from datetime import datetime, timedelta
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.tseries.frequencies import to_offset
from pydantic import Field, PrivateAttr

from openstef_beam.analysis.plots.forecast_time_series_plotter import ForecastTimeSeriesPlotter
from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.types import Quantile


class ForecastVersionPlotter(BaseConfig):
    """Creates an interactive chart that steps through the forecast issue times of one or more runs.

    Where ``ForecastTimeSeriesPlotter`` shows one forecast per model, this plotter keeps forecast
    versions apart: each slider step is an issue time, and each run shows its latest forecast
    issued at or before that time. The plots help answer questions like:

    - How did the forecast change as new versions were issued?
    - How do runs differ for the same issue time?
    - Was an upcoming limit exceedance visible in advance?

    The plots include:

    - Quantile bands and median line per run, toggleable via the legend
    - Realized values before the issue time (solid) and after it (dashed)
    - A slider and play/pause buttons to move through issue times

    Example:
        >>> import pandas as pd
        >>> from openstef_core.datasets import TimeSeriesDataset
        >>> index = pd.date_range("2024-01-01", periods=8, freq="h")
        >>> data = pd.DataFrame(
        ...     {
        ...         "available_at": [index[0]] * 4 + [index[4]] * 4,
        ...         "quantile_P10": range(8),
        ...         "quantile_P50": range(1, 9),
        ...         "quantile_P90": range(2, 10),
        ...     },
        ...     index=index,
        ... )
        >>> predictions = TimeSeriesDataset(data, sample_interval=pd.Timedelta("1h"))
        >>> plotter = ForecastVersionPlotter(bands=[(Quantile(0.1), Quantile(0.9))])
        >>> fig = plotter.add_model("run_a", predictions).plot(title="Example")
        >>> len(fig.frames)
        2
    """

    colors: ClassVar[list[str]] = ForecastTimeSeriesPlotter.colors
    colormaps: ClassVar[list[str]] = ForecastTimeSeriesPlotter.colormaps

    colormap_range: tuple[float, float] = (0.2, 0.8)
    fill_opacity: float = 0.5
    stroke_width: float = 1.5

    bands: list[tuple[Quantile, Quantile]] = Field(
        default_factory=lambda: [(Quantile(0.1), Quantile(0.9)), (Quantile(0.3), Quantile(0.7))],
        description="Quantile pairs drawn as shaded bands. The median (P50) is always drawn as a line.",
    )
    lookback: timedelta = Field(default=timedelta(days=1), description="Visible window before the issue time.")
    lookahead: timedelta = Field(default=timedelta(days=2), description="Visible window after the issue time.")
    sample_interval: timedelta = Field(
        default=timedelta(minutes=15),
        description="Expected interval between measurements; missing samples break the line.",
    )
    max_frames: int = Field(default=500, description="Maximum number of issue times; each one embeds its own data.")
    frame_duration_ms: int = Field(default=1000, description="Time per issue time when pressing play.")
    transition_duration_ms: int = Field(default=200, description="Transition time between issue times.")
    template: str = Field(default="plotly_white", description="Plotly layout template.")

    _models: list[tuple[str, dict[pd.Timestamp, pd.DataFrame]]] = PrivateAttr(default_factory=list)
    _measurements: pd.Series | None = PrivateAttr(default=None)
    _limits: list[tuple[float, str]] = PrivateAttr(default_factory=list)

    @property
    def _quantiles(self) -> list[Quantile]:
        """Quantiles in trace order: lower and upper bound of each band, then the median."""
        return [q for band in self.bands for q in band] + [Quantile(0.5)]

    def add_model(self, model_name: str, predictions: TimeSeriesDataset) -> Self:
        """Add the versioned backtest predictions of one run.

        Args:
            model_name: Name shown in the legend.
            predictions: Versioned dataset with quantile columns (e.g. ``quantile_P50``).

        Returns:
            The current instance for method chaining.

        Raises:
            ValueError: If the predictions are not versioned or miss required quantile columns.
        """
        available_at = predictions.available_at_series
        if available_at is None:
            msg = f"Predictions for '{model_name}' are not versioned (no available_at or horizon)."
            raise ValueError(msg)
        columns = list(dict.fromkeys(q.format() for q in self._quantiles))
        missing = [c for c in columns if c not in predictions.data.columns]
        if missing:
            msg = f"Predictions for '{model_name}' miss quantile columns {missing}."
            raise ValueError(msg)

        data = predictions.data[columns]
        forecasts = {
            pd.Timestamp(issued): group.sort_index() for issued, group in data.groupby(pd.DatetimeIndex(available_at))
        }
        self._models.append((model_name, forecasts))
        return self

    def add_measurements(self, measurements: pd.Series) -> Self:
        """Add measurements (realized values) to the plot.

        Args:
            measurements: Realized values indexed by timestamp.

        Returns:
            The current instance for method chaining.
        """
        self._measurements = measurements.sort_index().asfreq(to_offset(self.sample_interval))
        return self

    def add_limit(self, value: float, name: str | None = None) -> Self:
        """Add a horizontal limit line, toggleable via the legend.

        Args:
            value: The y-value of the limit.
            name: Legend name. Defaults to "Limit N".

        Returns:
            The current instance for method chaining.
        """
        self._limits.append((value, name or f"Limit {len(self._limits) + 1}"))
        return self

    def _issue_times(self, start: datetime | None, end: datetime | None) -> pd.DatetimeIndex:
        times = sorted({t for _, forecasts in self._models for t in forecasts})
        return pd.DatetimeIndex([t for t in times if (start is None or t >= start) and (end is None or t <= end)])

    def _band_color(self, lower: Quantile, colormap: str) -> str:
        """Semi-transparent band fill; bands closer to the median are darker, as in ``ForecastTimeSeriesPlotter``."""
        value = 1 - abs(lower - 0.5) / 0.5
        low, high = self.colormap_range
        color = px.colors.sample_colorscale(colorscale=colormap, samplepoints=[low + value * (high - low)])[0]
        r, g, b = px.colors.unlabel_rgb(color)
        return f"rgba({r},{g},{b},{self.fill_opacity})"

    def _trace_styles(self) -> list[dict[str, Any]]:
        """Static trace properties, in the same order as ``_frame_data``; later traces are drawn on top."""
        styles: list[dict[str, Any]] = []
        for index, (model_name, _) in enumerate(self._models):
            colormap = self.colormaps[index % len(self.colormaps)]
            for lower, upper in self.bands:
                lower_label, upper_label = (q.format().removeprefix("quantile_") for q in (lower, upper))
                name = f"{model_name} {lower_label}-{upper_label}"
                band = {"name": name, "legendgroup": name, "line": {"width": 0}, "hoverinfo": "skip"}
                styles.append({**band, "showlegend": False})
                styles.append({**band, "fill": "tonexty", "fillcolor": self._band_color(lower, colormap)})
            styles.append(
                {
                    "name": f"{model_name} P50",
                    "line": {"color": self.colors[index % len(self.colors)], "width": self.stroke_width},
                    "hovertemplate": f"{model_name} P50: %{{y:,.4s}}<extra></extra>",
                }
            )
        if self._measurements is not None:
            line = {"color": "black", "width": self.stroke_width}
            hover = "Realized: %{y:,.4s}<extra></extra>"
            styles.append({"name": "Realized", "line": line, "hovertemplate": hover})
            styles.append({"name": "Realized (future)", "line": {**line, "dash": "dash"}, "hovertemplate": hover})
        styles.extend(
            {"name": name, "line": {"color": "red", "dash": "dot", "width": 1.2}, "hoverinfo": "skip"}
            for _, name in self._limits
        )
        return styles

    def _frame_data(self, issued_at: pd.Timestamp) -> list[dict[str, Any]]:
        """Trace x/y values at one issue time, in the same order as ``_trace_styles``."""
        start, end = issued_at - self.lookback, issued_at + self.lookahead
        data: list[dict[str, Any]] = []
        for _, forecasts in self._models:
            latest = max((t for t in forecasts if t <= issued_at), default=None)
            if latest is None:
                data.extend({"x": [], "y": []} for _ in self._quantiles)
                continue
            forecast = forecasts[latest].loc[issued_at:end]
            data.extend({"x": forecast.index, "y": forecast[q.format()].to_numpy()} for q in self._quantiles)
        if self._measurements is not None:
            parts = (self._measurements.loc[start:issued_at], self._measurements.loc[issued_at:end])
            data.extend({"x": part.index, "y": part.to_numpy()} for part in parts)
        data.extend({"x": [start, end], "y": [value, value]} for value, _ in self._limits)
        return data

    def _frame_layout(self, issued_at: pd.Timestamp) -> dict[str, Any]:
        """Visible window and issue time marker at one issue time."""
        return {
            "xaxis": {"range": [issued_at - self.lookback, issued_at + self.lookahead]},
            "shapes": [
                {
                    "type": "line",
                    "x0": issued_at,
                    "x1": issued_at,
                    "yref": "paper",
                    "y0": 0,
                    "y1": 1,
                    "line": {"color": "grey", "dash": "dash", "width": 1},
                }
            ],
        }

    def plot(
        self, title: str = "Forecast Versions", start: datetime | None = None, end: datetime | None = None
    ) -> go.Figure:
        """Plot the forecast versions with one slider step per issue time.

        Args:
            title: Title of the plot.
            start: First issue time to include. Defaults to the first issue time.
            end: Last issue time to include. Defaults to the last issue time.

        Returns:
            plotly.graph_objects.Figure: The plot. Pass ``auto_play=False`` to ``write_html`` to avoid
            playing on open.

        Raises:
            ValueError: If no models have been added, or the number of issue times in range is zero or
                exceeds ``max_frames``.
        """
        if not self._models:
            msg = "No models have been added. Use add_model first."
            raise ValueError(msg)
        issue_times = self._issue_times(start, end)
        if not 0 < len(issue_times) <= self.max_frames:
            msg = f"Found {len(issue_times)} issue times in range; expected between 1 and max_frames={self.max_frames}."
            raise ValueError(msg)

        names = [t.strftime("%Y-%m-%d %H:%M") for t in issue_times]
        frame_data = [self._frame_data(t) for t in issue_times]
        frames = [
            go.Frame(name=name, data=[go.Scatter(**trace) for trace in data], layout=self._frame_layout(t))
            for t, name, data in zip(issue_times, names, frame_data, strict=True)
        ]
        traces = [
            go.Scatter(mode="lines", **style, **trace)
            for style, trace in zip(self._trace_styles(), frame_data[0], strict=True)
        ]
        figure = go.Figure(data=traces, frames=frames)

        # Fixed y-range over all issue times: animation frames don't trigger autorange.
        y_values = np.concatenate([np.asarray(trace["y"], dtype=float) for data in frame_data for trace in data])
        y_min, y_max = float(np.nanmin(y_values)), float(np.nanmax(y_values))
        padding = 0.05 * (y_max - y_min or 1.0)

        transition = {"duration": self.transition_duration_ms, "easing": "linear"}
        step_args = {
            "mode": "immediate",
            "frame": {"duration": self.transition_duration_ms, "redraw": True},
            "transition": transition,
        }

        figure.update_layout(**self._frame_layout(issue_times[0]))
        figure.update_layout(
            title=title,
            xaxis_title="Datetime [UTC]",
            yaxis_title="Load [W]",
            yaxis_range=[y_min - padding, y_max + padding],
            template=self.template,
            hovermode="x unified",
            sliders=[
                {
                    "active": 0,
                    "currentvalue": {"prefix": "Issued: "},
                    "pad": {"t": 50},
                    "steps": [{"label": n, "method": "animate", "args": [[n], step_args]} for n in names],
                }
            ],
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "left",
                    "x": 0,
                    "y": 0,
                    "xanchor": "right",
                    "yanchor": "top",
                    "pad": {"t": 50, "r": 10},
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": self.frame_duration_ms, "redraw": True},
                                    "transition": transition,
                                    "fromcurrent": True,
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}],
                        },
                    ],
                }
            ],
        )
        return figure
