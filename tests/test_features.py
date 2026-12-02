import numpy as np
import pandas as pd

from backend.forecasting.features import (CONTEXT, FEATURE_COLUMNS, LAG_COLUMNS, ROLL_COLUMNS, calendar_features,
                                          make_features, recursive_features)
from conftest import hourly


def test_features_at_t_do_not_depend_on_y_t_or_future():
    rng = np.random.default_rng(1)
    y = hourly(rng.normal(50_000, 1000, 600))
    t = 400
    base = make_features(y).iloc[t]
    y2 = y.copy()
    y2.iloc[t:] += 1e6  # perturb the target and everything after it
    pert = make_features(y2).iloc[t]
    pd.testing.assert_series_equal(base, pert)


def test_lags_and_shifted_rolling_values():
    y = hourly(np.arange(500, dtype=float))
    f = make_features(y)
    t = 300
    assert f["lag_1"].iloc[t] == 299 and f["lag_24"].iloc[t] == 276 and f["lag_168"].iloc[t] == 132
    assert f["roll_mean_24"].iloc[t] == np.mean(np.arange(276, 300))  # window ends at t-1
    assert np.isclose(f["roll_std_168"].iloc[t], np.std(np.arange(132, 300), ddof=1))


def test_recursive_builder_matches_batch_features():
    rng = np.random.default_rng(2)
    y = hourly(rng.normal(50_000, 1000, 800))
    batch = make_features(y)
    t = 700  # target position; buffer holds the CONTEXT values before it
    buf = y.to_numpy()[t - CONTEXT: t][None, :]
    buf = np.concatenate([buf, [[np.nan]]], axis=1)
    rec = recursive_features(buf, CONTEXT, calendar_features(y.index[[t]]))[0]
    np.testing.assert_allclose(rec, batch.iloc[t][FEATURE_COLUMNS].to_numpy(dtype=float), rtol=1e-10)
    assert len(FEATURE_COLUMNS) == 10 + len(LAG_COLUMNS) + len(ROLL_COLUMNS)


def test_calendar_uses_german_local_time_with_dst():
    idx = pd.DatetimeIndex(["2020-01-15 11:00", "2020-07-15 11:00"], tz="UTC")
    cal = calendar_features(idx)
    assert list(cal["hour"]) == [12, 13]  # CET (UTC+1) in winter, CEST (UTC+2) in summer
