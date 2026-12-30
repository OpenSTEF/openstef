# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from typing import Any

import pytest
from pydantic import ValidationError

from openstef_core.types import Q
from openstef_meta.presets import EnsembleForecastingWorkflowConfig

REQUIRED: dict[str, Any] = {"model_id": "test", "mlflow_storage": None}


def test_default_quantiles_fit_the_default_stdev_method() -> None:
    # Act
    config = EnsembleForecastingWorkflowConfig(**REQUIRED)

    # Assert
    assert config.quantiles == [Q(0.1), Q(0.5), Q(0.9)]
    assert config.stdev_method == "quantiles"


def test_single_quantile_with_quantiles_method_raises() -> None:
    """The error comes before training and names the setting to change."""
    # Act & Assert
    with pytest.raises(ValidationError, match="Set stdev_method='residuals'"):
        EnsembleForecastingWorkflowConfig(**REQUIRED, quantiles=[Q(0.5)])


def test_single_quantile_with_residuals_method_is_accepted() -> None:
    # Act
    config = EnsembleForecastingWorkflowConfig(**REQUIRED, quantiles=[Q(0.5)], stdev_method="residuals")

    # Assert
    assert config.quantiles == [Q(0.5)]
