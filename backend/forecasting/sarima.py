"""SARIMA(p,d,q)(P,D,Q,24) with bounded AIC/BIC search.

Estimation uses ``simple_differencing=True`` (the differenced series is modelled
directly, which keeps the state vector small and fitting fast on a CPU). Forecasts use
the same parameters in the equivalent non-simple-differenced state space model, filtered
on the most recent observations available at the origin, which yields forecasts in MW
and native (Gaussian) prediction intervals.
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from backend.config import INTERVAL_LEVEL
from backend.forecasting.base import ForecastOutput, Forecaster

S = 24
FILTER_LOOKBACK = 24 * 60  # observations used to update the state at each origin

GRIDS = {
    "small": {"p": [1, 2], "q": [1], "P": [0, 1], "Q": [1]},
    "full": {"p": [1, 2, 3], "q": [0, 1], "P": [0, 1], "Q": [0, 1]},
}


def choose_differencing(y: pd.Series) -> dict:
    """D = 1 (daily seasonality, see ACF). d is chosen by ADF + KPSS on the seasonally differenced window."""
    z = (y - y.shift(S)).dropna().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = adfuller(z, maxlag=48, autolag="AIC")[1]
        kpss_p = kpss(z, regression="c", nlags="auto")[1]
    d = 0 if (adf_p < 0.05 and kpss_p > 0.05) else 1
    return {"d": d, "D": 1, "adf_p_value": float(adf_p), "kpss_p_value": float(kpss_p)}


class SarimaForecaster(Forecaster):
    model_id = "sarima"
    native_intervals = True

    def __init__(self, order=(1, 0, 1), seasonal_order=(1, 1, 1, S), maxiter: int = 100):
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.maxiter = maxiter
        self.params_: np.ndarray | None = None
        self.param_names_: list[str] = []
        self.info_: dict = {}
        self._residuals: pd.Series | None = None

    def fit(self, history: pd.Series, window: int) -> "SarimaForecaster":
        y = history.iloc[-window:].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(y, order=self.order, seasonal_order=self.seasonal_order, simple_differencing=True)
            res = model.fit(disp=False, maxiter=self.maxiter, method="lbfgs")
        # Only the specification, parameters and residuals are kept (the full statsmodels
        # results object would make the serialized model ~100 MB).
        self.params_ = np.asarray(res.params)
        self.param_names_ = list(res.model.param_names)
        burn = self.order[0] + self.seasonal_order[0] * S + 1  # initialisation-dominated residuals
        resid = np.asarray(res.resid)[burn:]
        self._residuals = pd.Series(resid, index=history.index[-len(resid):])
        self.info_ = {"aic": float(res.aic), "bic": float(res.bic), "converged": bool(res.mle_retvals.get("converged", False))}
        return self

    def predict(self, histories: list[pd.Series], horizon: int) -> ForecastOutput:
        alpha = 1 - INTERVAL_LEVEL
        means, lows, highs = [], [], []
        for h in histories:
            y = h.iloc[-FILTER_LOOKBACK:].to_numpy(dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y, order=self.order, seasonal_order=self.seasonal_order).filter(self.params_)
                fc = res.get_forecast(horizon)
            ci = np.asarray(fc.conf_int(alpha=alpha))
            means.append(np.asarray(fc.predicted_mean))
            lows.append(ci[:, 0])
            highs.append(ci[:, 1])
        return ForecastOutput(mean=np.vstack(means), lower=np.vstack(lows), upper=np.vstack(highs))

    def fitted_residuals(self) -> pd.Series:
        """One-step-ahead innovations of the (seasonally) differenced model on the training window."""
        return self._residuals

    def describe(self) -> dict:
        p, d, q = self.order
        P, D, Q, s = self.seasonal_order
        out = {"modèle": f"SARIMA({p},{d},{q})({P},{D},{Q},{s})", **{k: round(v, 1) if isinstance(v, float) else v
                                                                     for k, v in self.info_.items()}}
        if self.params_ is not None:
            out["paramètres"] = {name: round(float(v), 4) for name, v in zip(self.param_names_, self.params_)}
        return out


def search_candidates(history: pd.Series, window: int, grid: str, maxiter: int) -> tuple[dict, list[dict]]:
    """Fit every (p,q)(P,Q) candidate with the chosen d, D and rank them by AIC (BIC reported)."""
    y = history.iloc[-window:]
    diff = choose_differencing(y)
    g = GRIDS[grid]
    candidates = []
    for p, q, P, Q in itertools.product(g["p"], g["q"], g["P"], g["Q"]):
        if P == 0 and Q == 0:
            continue
        order, sorder = (p, diff["d"], q), (P, diff["D"], Q, S)
        t0 = time.perf_counter()
        try:
            m = SarimaForecaster(order, sorder, maxiter).fit(history, window)
        except Exception as exc:  # numerical failure of one candidate must not stop the search
            candidates.append({"order": order, "seasonal_order": sorder, "error": str(exc)})
            continue
        candidates.append({"order": order, "seasonal_order": sorder, "aic": m.info_["aic"], "bic": m.info_["bic"],
                           "converged": m.info_["converged"], "fit_seconds": round(time.perf_counter() - t0, 2)})
        print(f"     SARIMA{order}{sorder}: AIC={m.info_['aic']:.0f} BIC={m.info_['bic']:.0f} "
              f"({time.perf_counter() - t0:.1f} s)")
    ok = sorted([c for c in candidates if "aic" in c], key=lambda c: c["aic"])
    return diff, ok + [c for c in candidates if "aic" not in c]
