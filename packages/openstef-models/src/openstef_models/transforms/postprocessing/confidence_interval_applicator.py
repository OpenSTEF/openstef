# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Deprecated import path for the residual-based standard deviation transform."""

import warnings
from typing import TYPE_CHECKING

from openstef_models.transforms.postprocessing.residuals_standard_deviation_adder import ResidualsStandardDeviationAdder

if TYPE_CHECKING:
    ConfidenceIntervalApplicator = ResidualsStandardDeviationAdder


def __getattr__(name: str) -> type[ResidualsStandardDeviationAdder]:
    """Resolve the legacy name to the same class and warn on access.

    The alias is resolved lazily so importing the new name does not warn.
    Keeping this module also allows old pickle class references to resolve.

    Raises:
        AttributeError: If the requested name is not the legacy class name.
    """
    if name == "ConfidenceIntervalApplicator":
        warnings.warn(
            "ConfidenceIntervalApplicator is deprecated; use ResidualsStandardDeviationAdder instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return ResidualsStandardDeviationAdder
    message = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(message)


__all__ = ["ConfidenceIntervalApplicator"]
