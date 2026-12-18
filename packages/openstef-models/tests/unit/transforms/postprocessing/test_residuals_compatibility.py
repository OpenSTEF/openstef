# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import importlib
import pickle
import sys
import warnings
from typing import cast

import pandas as pd
import pytest

from openstef_core.datasets import ForecastDataset
from openstef_core.types import Q
from openstef_models.transforms.postprocessing import ResidualsStandardDeviationAdder


@pytest.mark.parametrize(
    "module_name",
    [
        "openstef_models.transforms.postprocessing",
        "openstef_models.transforms.postprocessing.confidence_interval_applicator",
    ],
)
def test_old_import_is_same_class_with_deprecation_warning(module_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    if module_name.endswith(".confidence_interval_applicator"):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    # Act
    if module_name.endswith(".confidence_interval_applicator"):
        with pytest.warns(DeprecationWarning, match="use ResidualsStandardDeviationAdder"):
            module = importlib.import_module(module_name)
        legacy_class = module.ConfidenceIntervalApplicator
    else:
        module = importlib.import_module(module_name)
        with pytest.warns(DeprecationWarning, match="use ResidualsStandardDeviationAdder"):
            legacy_class = module.ConfidenceIntervalApplicator

    # Assert
    assert legacy_class is ResidualsStandardDeviationAdder
    assert type(legacy_class(quantiles=[Q(0.5)])) is ResidualsStandardDeviationAdder
    with pytest.raises(AttributeError, match="does_not_exist"):
        _ = module.does_not_exist


def test_new_import_does_not_warn() -> None:
    # Arrange / Act
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = importlib.import_module("openstef_models.transforms.postprocessing")
        transform = module.ResidualsStandardDeviationAdder(quantiles=[Q(0.5)])

    # Assert
    assert isinstance(transform, ResidualsStandardDeviationAdder)
    assert not caught


def test_fitted_pickle_using_legacy_class_path_restores_predictions() -> None:
    # Arrange
    forecasts = ForecastDataset(
        pd.DataFrame(
            {"load": [1.0, 3.0, 2.0, 6.0], "quantile_P50": [0.0] * 4},
            index=pd.date_range("2026-01-01", periods=4, freq="h"),
        )
    )
    transform = ResidualsStandardDeviationAdder(quantiles=[Q(0.5)], add_quantiles_from_std=False)
    transform.fit(forecasts)
    expected = transform.transform(forecasts)
    # Protocol 0 exposes the class global as text. Use the historical module/name
    # while keeping the fitted state, whose structure did not change on rename.
    payload = pickle.dumps(transform, protocol=0)
    new_reference = (
        b"copenstef_models.transforms.postprocessing.residuals_standard_deviation_adder\n"
        b"ResidualsStandardDeviationAdder\n"
    )
    old_reference = (
        b"copenstef_models.transforms.postprocessing.confidence_interval_applicator\nConfidenceIntervalApplicator\n"
    )
    assert new_reference in payload
    legacy_payload = payload.replace(new_reference, old_reference)

    # Act
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="ConfidenceIntervalApplicator is deprecated", category=DeprecationWarning
        )
        restored = cast(ResidualsStandardDeviationAdder, pickle.loads(legacy_payload))  # noqa: S301 - locally created data
    actual = restored.transform(forecasts)

    # Assert
    assert type(restored) is ResidualsStandardDeviationAdder
    assert restored.is_fitted
    assert not restored.add_quantiles_from_std
    pd.testing.assert_frame_equal(restored.standard_deviation, transform.standard_deviation)
    pd.testing.assert_frame_equal(actual.to_native(), expected.to_native(), check_freq=False)
