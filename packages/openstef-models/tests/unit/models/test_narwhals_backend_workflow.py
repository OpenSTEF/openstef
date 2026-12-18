# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import datetime, timedelta
from typing import Literal, override

import narwhals as nw
import numpy as np
import pandas as pd
import pytest
from pydantic import Field

from openstef_core.base_model import BaseConfig
from openstef_core.datasets import TimeSeriesDataset
from openstef_core.datasets.dataframe import collect_if_lazy, into_narwhals_timeseries, to_native_timeseries
from openstef_core.mixins import TransformPipeline
from openstef_core.transforms import TimeSeriesTransform
from openstef_core.types import LeadTime, Q
from openstef_models.presets import ForecastingWorkflowConfig, create_forecasting_workflow
from openstef_models.presets.forecasting_workflow import GBLinearForecaster
from openstef_models.transforms.energy_domain import WindPowerFeatureAdder
from openstef_models.transforms.general import Imputer, Scaler
from openstef_models.transforms.time_domain import (
    CyclicFeaturesAdder,
    DatetimeFeaturesAdder,
    HolidayFeatureAdder,
    LagsAdder,
)
from openstef_models.transforms.validation import CompletenessChecker
from openstef_models.transforms.weather_domain import DaylightFeatureAdder
from openstef_models.utils.feature_selection import Exclude

pl = pytest.importorskip("polars")

type Backend = Literal["pandas", "polars", "polars_lazy"]


class _RateOfChangeAdder(BaseConfig, TimeSeriesTransform):
    feature: str = Field(default="load")
    window: int = Field(default=4)

    @property
    @override
    def is_fitted(self) -> bool:
        return True

    @override
    def fit(self, data: TimeSeriesDataset) -> None:
        pass

    @override
    def transform(self, data: TimeSeriesDataset) -> TimeSeriesDataset:
        frame, index_column = into_narwhals_timeseries(data.data)
        rate = nw.col(self.feature) - nw.col(self.feature).shift(self.window).over(order_by=index_column)
        transformed = to_native_timeseries(
            data.data, frame.with_columns(rate.alias(f"{self.feature}_roc")), index_column
        )
        return data.copy_with(data=transformed, is_sorted=True)

    @override
    def features_added(self) -> list[str]:
        return [f"{self.feature}_roc"]


def _make_dataset(backend: Backend, *, days: int) -> TimeSeriesDataset:
    sample_count = days * 24
    timestamps = pd.date_range("2025-03-01", periods=sample_count, freq="1h", tz="UTC", name="timestamp")
    time_values = np.arange(sample_count, dtype=np.float64)
    hour = time_values % 24
    data = pd.DataFrame(
        {
            "load": 120.0 + 18.0 * np.sin(2 * np.pi * hour / 24) + 0.02 * time_values,
            "temperature_2m": 8.0 + 6.0 * np.sin(2 * np.pi * (hour - 6) / 24),
            "relative_humidity_2m": 65.0 + 10.0 * np.cos(2 * np.pi * hour / 24),
            "surface_pressure": 1010.0 + 3.0 * np.sin(2 * np.pi * time_values / (24 * 5)),
            "wind_speed_10m": 5.0 + 2.0 * np.cos(2 * np.pi * time_values / (24 * 3)),
            "shortwave_radiation": np.maximum(0.0, 500.0 * np.sin(np.pi * (hour - 6) / 12)),
        },
        index=timestamps,
    )
    data.loc[timestamps[37], "temperature_2m"] = np.nan

    if backend == "pandas":
        native_data = data
    else:
        native_data = pl.DataFrame(
            {
                "timestamp": timestamps.to_pydatetime().tolist(),
                **{column: data[column].tolist() for column in data.columns},
            }
        )
        if backend == "polars_lazy":
            native_data = native_data.lazy()

    return TimeSeriesDataset(data=native_data, sample_interval=timedelta(hours=1))


def _to_pandas(dataset: TimeSeriesDataset) -> pd.DataFrame:
    frame, index_column = into_narwhals_timeseries(dataset.data)
    frame = collect_if_lazy(frame)
    timestamps = pd.DatetimeIndex(frame.get_column(index_column).to_list(), name="timestamp")
    columns = {column: frame.get_column(column).to_list() for column in frame.columns if column != index_column}
    return pd.DataFrame(columns, index=timestamps)


def _tutorial_preprocessing() -> TransformPipeline[TimeSeriesDataset]:
    return TransformPipeline(
        transforms=[
            CompletenessChecker(completeness_threshold=0.5),
            CyclicFeaturesAdder(),
            HolidayFeatureAdder(country_code="NL"),
            DatetimeFeaturesAdder(),
            DaylightFeatureAdder(coordinate=(52.0, 5.9)),
            LagsAdder(
                history_available=timedelta(days=14),
                horizons=[LeadTime.from_string("PT36H")],
                add_trivial_lags=False,
                target_column="load",
                custom_lags=[timedelta(days=7)],
                lag_fallback_offset=timedelta(days=7),
            ),
            WindPowerFeatureAdder(windspeed_reference_column="wind_speed_10m"),
            _RateOfChangeAdder(feature="load"),
            Imputer(selection=Exclude("load"), imputation_strategy="mean"),
            Scaler(selection=Exclude("load"), method="standard"),
        ]
    )


def test_composed_tutorial_preprocessing_matches_pandas_and_stays_lazy() -> None:
    pytest.importorskip("pvlib")
    pandas_dataset = _make_dataset("pandas", days=30)
    polars_dataset = _make_dataset("polars_lazy", days=30)

    expected = _tutorial_preprocessing().fit_transform(pandas_dataset)
    result = _tutorial_preprocessing().fit_transform(polars_dataset)

    assert isinstance(result.data, nw.LazyFrame)
    assert result.feature_names == expected.feature_names
    pd.testing.assert_frame_equal(
        _to_pandas(result),
        _to_pandas(expected),
        check_dtype=False,
        check_exact=False,
        atol=1e-7,
        rtol=1e-6,
    )


def test_cyclic_transform_does_not_collect_lazy_input(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _make_dataset("polars_lazy", days=3)

    def fail_collect(*args: object, **kwargs: object) -> None:
        pytest.fail("CyclicFeaturesAdder must not collect its lazy input.")

    monkeypatch.setattr(nw.LazyFrame, "collect", fail_collect)
    result = CyclicFeaturesAdder().transform(dataset)

    assert isinstance(result.data, nw.LazyFrame)


def test_quickstart_workflow_fit_predict_matches_all_supported_backends() -> None:
    pytest.importorskip("pvlib")
    start = datetime.fromisoformat("2025-03-01T00:00:00+00:00")
    train_end = start + timedelta(days=30)
    forecasts_by_backend: dict[str, pd.DataFrame] = {}

    for backend in ("pandas", "polars", "polars_lazy"):
        dataset = _make_dataset(backend, days=35)
        train_data = dataset.filter_by_range(start=start, end=train_end)
        predict_data = dataset.filter_by_range(start=train_end - timedelta(days=14))
        workflow = create_forecasting_workflow(
            config=ForecastingWorkflowConfig(
                model_id="narwhals-backend-test",
                model="gblinear",
                horizons=[LeadTime.from_string("PT36H")],
                quantiles=[Q(0.5), Q(0.1), Q(0.9)],
                target_column="load",
                temperature_column="temperature_2m",
                relative_humidity_column="relative_humidity_2m",
                wind_speed_column="wind_speed_10m",
                radiation_column="shortwave_radiation",
                pressure_column="surface_pressure",
                verbosity=0,
                mlflow_storage=None,
                gblinear_hyperparams=GBLinearForecaster.HyperParams(
                    n_steps=5,
                    updater="coord_descent",
                    feature_selector="cyclic",
                    random_state=42,
                    early_stopping_rounds=None,
                ),
            )
        )

        result = workflow.fit(train_data)
        forecast = workflow.predict(predict_data, forecast_start=train_end)

        assert result is not None
        assert forecast.quantiles == [0.5, 0.1, 0.9]
        assert isinstance(forecast.data, nw.DataFrame | nw.LazyFrame)
        native_forecast = forecast.to_native()
        if backend == "pandas":
            assert isinstance(native_forecast, pd.DataFrame)
        elif backend == "polars":
            assert isinstance(native_forecast, pl.DataFrame)
        else:
            assert isinstance(native_forecast, pl.LazyFrame)
        forecasts_by_backend[backend] = _to_pandas(forecast)

    reference = forecasts_by_backend["pandas"]
    for backend in ("polars", "polars_lazy"):
        pd.testing.assert_frame_equal(
            forecasts_by_backend[backend],
            reference,
            check_dtype=False,
            check_exact=False,
            atol=1e-5,
            rtol=1e-5,
        )
