# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Forecast postprocessing transformations.

Contains transforms that are applied to forecast results to improve accuracy,
apply business constraints, or enhance prediction quality. These transforms
operate on ForecastDataset objects after the core prediction step.
"""

import warnings
from typing import TYPE_CHECKING

from openstef_models.transforms.postprocessing.conformalized_quantile_calibrator import ConformalizedQuantileCalibrator
from openstef_models.transforms.postprocessing.isotonic_quantile_calibrator import IsotonicQuantileCalibrator
from openstef_models.transforms.postprocessing.quantile_moments_adder import QuantileMomentsAdder
from openstef_models.transforms.postprocessing.quantile_sorter import QuantileSorter
from openstef_models.transforms.postprocessing.residuals_standard_deviation_adder import ResidualsStandardDeviationAdder

if TYPE_CHECKING:
    ConfidenceIntervalApplicator = ResidualsStandardDeviationAdder


def __getattr__(name: str) -> type[ResidualsStandardDeviationAdder]:
    """Warn when the legacy package export is requested."""
    if name == "ConfidenceIntervalApplicator":
        warnings.warn(
            "ConfidenceIntervalApplicator is deprecated; use ResidualsStandardDeviationAdder instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return ResidualsStandardDeviationAdder
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)


__all__ = [
    "ConfidenceIntervalApplicator",
    "ConformalizedQuantileCalibrator",
    "IsotonicQuantileCalibrator",
    "QuantileMomentsAdder",
    "QuantileSorter",
    "ResidualsStandardDeviationAdder",
]
