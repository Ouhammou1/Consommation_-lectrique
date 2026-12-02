import numpy as np
import pandas as pd
import pytest

from backend.config import HORIZONS
from backend.forecasting.baseline import naive, seasonal_naive_daily, seasonal_naive_weekly
from backend.forecasting.evaluation import backtest, select_origins
from backend.forecasting.holt_winters import HoltWintersForecaster
from backend.forecasting.preprocessing import split_bounds
from backend.forecasting.sarima import SarimaForecaster
from backend.forecasting.xgboost_model import XGBoostForecaster
from conftest import hourly


def test_seasonal_naive_values():
    y = hourly(np.arange(400, dtype=float))
    out = seasonal_naive_daily().fit(y, 100).predict([y], 48).mean[0]
    assert out[0] == 400 - 24 and out[23] == 399 and out[24] == 400 - 24  # repeats the last day
    assert np.all(naive().fit(y, 100).predict([y], 5).mean[0] == 399)
    assert seasonal_naive_weekly().fit(y, 100).predict([y], 168).mean[0][0] == 400 - 168


def test_select_origins_are_inside_segment(clean_series):
    n = len(clean_series)
    tr, va = split_bounds(n)
    origins = select_origins(clean_series.index, tr, va, 10, 168)
    assert len(origins) == 10 and origins == sorted(origins)
    assert origins[0] >= tr - 1 and origins[-1] + 168 <= va - 1
    assert all(clean_series.index[o].hour == 23 for o in origins)


@pytest.mark.parametrize("factory", [
    lambda: seasonal_naive_weekly(),
    lambda: HoltWintersForecaster(None, False, "add"),
    lambda: XGBoostForecaster(max_depth=3, learning_rate=0.1, n_estimators=50),
    lambda: SarimaForecaster((1, 0, 0), (0, 1, 1, 24), maxiter=20),
])
def test_forecast_length_alignment_and_no_future_access(clean_series, factory):
    y = clean_series.iloc[-24 * 120:]
    window = 24 * 60
    train_end = len(y) - 24 * 30
    model = factory().fit(y.iloc[:train_end], window)
    origins = select_origins(y.index, train_end, len(y), 3, max(HORIZONS))
    bt = backtest(model, y, origins, max(HORIZONS))
    assert bt["mean"].shape == (3, 168) and np.isfinite(bt["mean"]).all()
    for i, o in enumerate(origins):  # timestamps start right after the origin, hourly
        expected = pd.date_range(y.index[o] + pd.Timedelta(hours=1), periods=168, freq="h")
        got = pd.DatetimeIndex(bt["timestamps"][i])
        got = got.tz_localize("UTC") if got.tz is None else got
        assert (got == expected).all()
    # Changing values after the origin must not change the forecast.
    y_mod = y.copy()
    y_mod.iloc[origins[0] + 1:] *= 3
    bt_mod = backtest(model, y_mod, origins[:1], 168)
    np.testing.assert_allclose(bt_mod["mean"][0], bt["mean"][0])


def test_sarima_has_native_intervals(clean_series):
    y = clean_series.iloc[-24 * 60:]
    model = SarimaForecaster((1, 0, 0), (0, 1, 1, 24), maxiter=20).fit(y, 24 * 30)
    out = model.predict([y], 24)
    assert out.lower is not None and np.all(out.lower <= out.mean) and np.all(out.mean <= out.upper)
