# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Settings with an alias must work under their own name and under the alias."""

from datetime import timedelta
from typing import Any

import pytest

from openstef_core.base_model import BaseConfig
from openstef_core.types import LeadTime, Q
from openstef_models.models.forecasting.lgbm_forecaster import LGBMForecaster, LGBMHyperParams
from openstef_models.models.forecasting.lgbmlinear_forecaster import LGBMLinearForecaster, LGBMLinearHyperParams
from openstef_models.models.forecasting.xgboost_forecaster import XGBoostHyperParams

FORECASTER_ARGS: dict[str, Any] = {"quantiles": [Q(0.5)], "horizons": [LeadTime(timedelta(days=1))]}


@pytest.mark.parametrize(
    ("config_class", "required", "field", "alias", "value"),
    [
        pytest.param(LGBMHyperParams, {}, "learning_rate", "eta", 0.01, id="lgbm_learning_rate"),
        pytest.param(LGBMLinearHyperParams, {}, "learning_rate", "eta", 0.01, id="lgbmlinear_learning_rate"),
        pytest.param(XGBoostHyperParams, {}, "learning_rate", "eta", 0.01, id="xgboost_learning_rate"),
        pytest.param(XGBoostHyperParams, {}, "gamma", "min_split_loss", 0.5, id="xgboost_gamma"),
        pytest.param(LGBMForecaster, FORECASTER_ARGS, "random_state", "seed", 42, id="lgbm_random_state"),
        pytest.param(LGBMLinearForecaster, FORECASTER_ARGS, "random_state", "seed", 42, id="lgbmlinear_random_state"),
    ],
)
def test_setting_is_used_under_its_name_and_its_alias(
    config_class: type[BaseConfig], required: dict[str, Any], field: str, alias: str, value: float
) -> None:
    # Act
    by_name = config_class.model_validate({**required, field: value})
    by_alias = config_class.model_validate({**required, alias: value})

    # Assert
    assert getattr(by_name, field) == value
    assert getattr(by_alias, field) == value
