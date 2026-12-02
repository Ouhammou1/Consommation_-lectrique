"""Reference models: naive and seasonal naive forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.forecasting.base import ForecastOutput, Forecaster


class SeasonalNaiveForecaster(Forecaster):
    """y_hat(T+h) = y(T + h - s * ceil(h / s)). With s = 1 this is the naive forecast."""

    def __init__(self, period: int, model_id: str):
        self.period = period
        self.model_id = model_id
        self._residuals: pd.Series | None = None

    def fit(self, history: pd.Series, window: int) -> "SeasonalNaiveForecaster":
        y = history.iloc[-(window + self.period):]
        self._residuals = (y - y.shift(self.period)).dropna().iloc[-window:]
        return self

    def predict(self, histories: list[pd.Series], horizon: int) -> ForecastOutput:
        s = self.period
        steps = np.arange(1, horizon + 1)
        src = steps - s * np.ceil(steps / s).astype(int)  # negative offsets from the end (0 = last value)
        mean = np.vstack([h.to_numpy(dtype=float)[src - 1] for h in histories])
        return ForecastOutput(mean=mean)

    def fitted_residuals(self) -> pd.Series:
        return self._residuals

    def describe(self) -> dict:
        return {"saisonnalité (h)": self.period}


def naive() -> SeasonalNaiveForecaster:
    return SeasonalNaiveForecaster(1, "naive")


def seasonal_naive_daily() -> SeasonalNaiveForecaster:
    return SeasonalNaiveForecaster(24, "seasonal_naive_24")


def seasonal_naive_weekly() -> SeasonalNaiveForecaster:
    return SeasonalNaiveForecaster(168, "seasonal_naive_168")
