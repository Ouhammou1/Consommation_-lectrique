"""Holt-Winters triple exponential smoothing (statsmodels), seasonal period 24 h.

Parameters (smoothing constants and initial states) are estimated once on the training
window. At each forecast origin the recursions are re-run with these *fixed* parameters
over the observations available up to the origin, so the level/trend/season states are
updated with new data without re-estimating anything on future data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from backend.forecasting.base import ForecastOutput, Forecaster

SEASONAL_PERIOD = 24

# Candidate configurations compared on validation data.
CONFIGS = [
    {"trend": "add", "damped_trend": True, "seasonal": "add"},
    {"trend": "add", "damped_trend": True, "seasonal": "mul"},
    {"trend": None, "damped_trend": False, "seasonal": "add"},
    {"trend": None, "damped_trend": False, "seasonal": "mul"},
]


def config_name(cfg: dict) -> str:
    trend = "sans tendance" if cfg["trend"] is None else ("tendance amortie" if cfg["damped_trend"] else "tendance additive")
    season = "saison additive" if cfg["seasonal"] == "add" else "saison multiplicative"
    return f"{trend}, {season}"


class HoltWintersForecaster(Forecaster):
    model_id = "holt_winters"

    def __init__(self, trend=None, damped_trend=False, seasonal="add"):
        self.config = {"trend": trend, "damped_trend": damped_trend, "seasonal": seasonal}
        self.params_: dict | None = None
        self.start_: pd.Timestamp | None = None
        self._residuals: pd.Series | None = None

    def _model(self, y: pd.Series, known: bool) -> ExponentialSmoothing:
        kwargs = dict(trend=self.config["trend"], damped_trend=self.config["damped_trend"],
                      seasonal=self.config["seasonal"], seasonal_periods=SEASONAL_PERIOD)
        if known:
            p = self.params_
            kwargs.update(initialization_method="known", initial_level=p["initial_level"],
                          initial_seasonal=p["initial_seasons"])
            if self.config["trend"] is not None:
                kwargs["initial_trend"] = p["initial_trend"]
        else:
            kwargs["initialization_method"] = "estimated"
        return ExponentialSmoothing(y.to_numpy(dtype=float), **kwargs)

    def _fixed_fit(self, y: pd.Series):
        p = self.params_
        kw = {"smoothing_level": p["smoothing_level"], "smoothing_seasonal": p["smoothing_seasonal"], "optimized": False}
        if self.config["trend"] is not None:
            kw["smoothing_trend"] = p["smoothing_trend"]
            if self.config["damped_trend"]:
                kw["damping_trend"] = p["damping_trend"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._model(y, known=True).fit(**kw)

    def fit(self, history: pd.Series, window: int) -> "HoltWintersForecaster":
        y = history.iloc[-window:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(y, known=False).fit(optimized=True)
        keys = ["smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend", "initial_level",
                "initial_trend", "initial_seasons"]
        self.params_ = {k: (np.asarray(res.params[k]) if k == "initial_seasons" else res.params[k]) for k in keys}
        self.start_ = y.index[0]
        self._residuals = pd.Series(y.to_numpy() - res.fittedvalues, index=y.index)
        return self

    def predict(self, histories: list[pd.Series], horizon: int) -> ForecastOutput:
        rows = []
        for h in histories:
            res = self._fixed_fit(h.loc[self.start_:])
            rows.append(np.asarray(res.forecast(horizon)))
        return ForecastOutput(mean=np.vstack(rows))

    def fitted_residuals(self) -> pd.Series:
        return self._residuals

    def describe(self) -> dict:
        p = self.params_ or {}
        out = {"configuration": config_name(self.config), "période saisonnière": SEASONAL_PERIOD}
        for k, label in [("smoothing_level", "alpha (niveau)"), ("smoothing_trend", "beta (tendance)"),
                         ("smoothing_seasonal", "gamma (saison)"), ("damping_trend", "phi (amortissement)")]:
            v = p.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                out[label] = round(float(v), 4)
        return out
