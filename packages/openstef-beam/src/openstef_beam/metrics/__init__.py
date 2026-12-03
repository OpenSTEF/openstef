# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Metrics for measuring how well energy forecasting models perform.

Energy forecasting models can predict either single values (deterministic) or probability
distributions (probabilistic). This module provides specialized metrics for both types,
with particular focus on the operational challenges of energy systems like peak detection
and scale differences between high and low load periods.

What you can measure:

    - Forecast accuracy: How close are predictions to actual values?
    - Peak detection: Can the model identify congestion events?
    - Uncertainty quality: For probabilistic forecasts, are confidence intervals reliable?
    - Cross-period comparison: Compare model performance across seasons, times, etc.
"""

from openstef_beam.metrics.metrics_deterministic import (
    ConfusionMatrix,
    PrecisionRecall,
    completeness,
    confusion_matrix,
    fbeta,
    mae,
    mape,
    pinball_loss,
    precision_recall,
    r2,
    rcs,
    relative_pinball_loss,
    riqd,
    rmae,
    rmse,
    rrmse,
)
from openstef_beam.metrics.metrics_helpers import SampleWeighter, skill_score
from openstef_beam.metrics.metrics_probabilistic import (
    brier_score,
    crps,
    crpss,
    mean_absolute_calibration_error,
    observed_probability,
    rcrps,
)

__all__ = [
    "ConfusionMatrix",
    "PrecisionRecall",
    "SampleWeighter",
    "brier_score",
    "completeness",
    "confusion_matrix",
    "crps",
    "crpss",
    "fbeta",
    "mae",
    "mape",
    "mean_absolute_calibration_error",
    "observed_probability",
    "pinball_loss",
    "precision_recall",
    "r2",
    "rcrps",
    "rcs",
    "relative_pinball_loss",
    "riqd",
    "rmae",
    "rmse",
    "rrmse",
    "skill_score",
]
