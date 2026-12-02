"""Leakage-free feature engineering and the recursive multi-step strategy for tree models.

For a target timestamp t the features only use observations strictly before t:
lags y(t-k) for k in LAGS and rolling statistics computed on y shifted by one hour.
Calendar features are deterministic functions of t (known in advance), derived from
German local time so that daylight saving time is handled correctly.

Multi-step strategy: RECURSIVE. A single one-step-ahead model is applied step by step;
lags and rolling windows that fall after the forecast origin are filled with the model's
own previous predictions, never with actual future observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import LOCAL_TZ
from backend.forecasting.base import ForecastOutput, Forecaster

LAGS = (1, 2, 3, 24, 48, 168)
ROLL_WINDOWS = (24, 168)
CONTEXT = max(max(LAGS), max(ROLL_WINDOWS))  # history needed before the first target

CALENDAR_COLUMNS = ["hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                    "month_sin", "month_cos"]
LAG_COLUMNS = [f"lag_{k}" for k in LAGS]
ROLL_COLUMNS = [f"roll_{stat}_{w}" for w in ROLL_WINDOWS for stat in ("mean", "std")]
FEATURE_COLUMNS = CALENDAR_COLUMNS + LAG_COLUMNS + ROLL_COLUMNS


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    hour, dow, month = local.hour.to_numpy(), local.day_of_week.to_numpy(), local.month.to_numpy()
    return pd.DataFrame({
        "hour": hour, "dayofweek": dow, "month": month, "is_weekend": (dow >= 5).astype(int),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12), "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
    }, index=index)


def make_features(y: pd.Series) -> pd.DataFrame:
    """Feature matrix where row t only depends on y(<t) and on the calendar at t."""
    feats = calendar_features(y.index)
    for k in LAGS:
        feats[f"lag_{k}"] = y.shift(k)
    past = y.shift(1)
    for w in ROLL_WINDOWS:
        feats[f"roll_mean_{w}"] = past.rolling(w).mean()
        feats[f"roll_std_{w}"] = past.rolling(w).std()
    return feats[FEATURE_COLUMNS]


def recursive_features(buffer: np.ndarray, pos: int, calendar: pd.DataFrame) -> np.ndarray:
    """Features for target position ``pos`` of a (n_origins, length) buffer of past values/predictions."""
    cols = [calendar[c].to_numpy(dtype=float) for c in CALENDAR_COLUMNS]
    cols += [buffer[:, pos - k] for k in LAGS]
    for w in ROLL_WINDOWS:
        window = buffer[:, pos - w:pos]
        cols += [window.mean(axis=1), window.std(axis=1, ddof=1)]
    return np.column_stack(cols)


class RecursiveTreeForecaster(Forecaster):
    """One-step regressor on lag/rolling/calendar features, iterated for multi-step forecasts."""

    def build_estimator(self):
        raise NotImplementedError

    def fit(self, history: pd.Series, window: int) -> "RecursiveTreeForecaster":
        X = make_features(history).iloc[-window:]
        y = history.iloc[-window:]
        mask = X.notna().all(axis=1).to_numpy()
        self.estimator_ = self.build_estimator()
        self.estimator_.fit(X[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float))
        fitted = self.estimator_.predict(X[mask].to_numpy(dtype=float))
        self._residuals = pd.Series(y[mask].to_numpy() - fitted, index=y.index[mask])
        return self

    def predict(self, histories: list[pd.Series], horizon: int) -> ForecastOutput:
        n = len(histories)
        buffer = np.full((n, CONTEXT + horizon), np.nan)
        for i, h in enumerate(histories):
            buffer[i, :CONTEXT] = h.to_numpy(dtype=float)[-CONTEXT:]
        origins = pd.DatetimeIndex([h.index[-1] for h in histories])
        for step in range(1, horizon + 1):
            pos = CONTEXT + step - 1
            calendar = calendar_features(origins + pd.Timedelta(hours=step))
            X = recursive_features(buffer, pos, calendar)
            buffer[:, pos] = self.estimator_.predict(X)
        return ForecastOutput(mean=buffer[:, CONTEXT:])

    def fitted_residuals(self) -> pd.Series:
        return self._residuals
