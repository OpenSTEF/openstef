# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Deprecated import path for the residual-based standard deviation transform."""

import warnings

from openstef_models.transforms.postprocessing.residuals_standard_deviation_adder import ResidualsStandardDeviationAdder

warnings.warn(
    "ConfidenceIntervalApplicator is deprecated; use ResidualsStandardDeviationAdder instead.",
    DeprecationWarning,
    stacklevel=2,
)

ConfidenceIntervalApplicator = ResidualsStandardDeviationAdder

__all__ = ["ConfidenceIntervalApplicator"]
