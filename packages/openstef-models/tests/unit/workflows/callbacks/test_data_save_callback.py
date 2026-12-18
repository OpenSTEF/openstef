# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pandas as pd

from openstef_core.datasets import ForecastDataset, TimeSeriesDataset
from openstef_models.mixins.callbacks import WorkflowContext
from openstef_models.workflows.callbacks.data_save import DataSaveCallback
from openstef_models.workflows.custom_forecasting_workflow import CustomForecastingWorkflow


class _ContributionModel:
    def predict_contributions(
        self,
        data: TimeSeriesDataset,
        forecast_start: datetime | None = None,
    ) -> TimeSeriesDataset:
        index = pd.DatetimeIndex(data.index.to_list())
        if forecast_start is not None:
            index = index[index >= pd.Timestamp(forecast_start)]
        return TimeSeriesDataset(
            data=pd.DataFrame({"bias": 1.0}, index=index),
            sample_interval=data.sample_interval,
        )


def test_data_save_callback_saves_contributions_from_canonical_datasets(tmp_path: Path) -> None:
    # Arrange
    timestamps = pd.date_range("2025-01-01", periods=3, freq="h")
    sample_interval = timedelta(hours=1)
    data = TimeSeriesDataset(
        data=pd.DataFrame({"load": [1.0, 2.0, 3.0]}, index=timestamps),
        sample_interval=sample_interval,
    )
    forecast = ForecastDataset(
        data=pd.DataFrame(
            {"load": [2.0, 3.0], "quantile_P50": [2.1, 3.1]},
            index=timestamps[1:],
        ),
        sample_interval=sample_interval,
        forecast_start=timestamps[1],
    )
    workflow = SimpleNamespace(run_name="test-run", model=_ContributionModel())
    context = cast(WorkflowContext[CustomForecastingWorkflow], SimpleNamespace(workflow=workflow))
    callback = DataSaveCallback(
        cache_dir=tmp_path,
        save_training_data=False,
        save_prepared_data=False,
        save_predict_data=False,
        save_forecast=False,
        save_contributions=True,
    )

    # Act
    callback.on_predict_end(context, data, forecast)

    # Assert
    saved = pd.read_parquet(tmp_path / "contrib_test-run_predict.parquet")
    assert list(saved.columns) == ["bias", "quantile_P50"]
    assert saved["bias"].eq(1.0).all()
    assert saved["quantile_P50"].tolist() == [2.1, 3.1]
