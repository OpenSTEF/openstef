# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Foundation-model forecasters.

These forecasters compose an
:class:`~openstef_foundation_models.inference.backend.InferenceBackend` and are
themselves dependency-free: the heavy runtime (ONNX Runtime) lives in the
injected backend, not here.
"""

from openstef_foundation_models.models.forecasting.chronos import (
    Chronos2Forecaster,
    Chronos2HyperParams,
    Chronos3Forecaster,
    Chronos3HyperParams,
    ChronosHyperParams,
)

__all__ = [
    "Chronos2Forecaster",
    "Chronos2HyperParams",
    "Chronos3Forecaster",
    "Chronos3HyperParams",
    "ChronosHyperParams",
]
