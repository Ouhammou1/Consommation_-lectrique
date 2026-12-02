"""XGBoost regressor with a limited hyperparameter search using time series cross-validation."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from backend.config import RANDOM_STATE
from backend.forecasting.features import RecursiveTreeForecaster, make_features

GRIDS = {
    "small": {"max_depth": [4, 6], "learning_rate": [0.05, 0.1], "n_estimators": [400]},
    "full": {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.1], "n_estimators": [300, 800]},
}
FIXED = {"subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "tree_method": "hist"}


class XGBoostForecaster(RecursiveTreeForecaster):
    model_id = "xgboost"

    def __init__(self, max_depth: int = 6, learning_rate: float = 0.05, n_estimators: int = 400):
        self.params = {"max_depth": max_depth, "learning_rate": learning_rate, "n_estimators": n_estimators}

    def build_estimator(self):
        return XGBRegressor(**self.params, **FIXED, n_jobs=-1, random_state=RANDOM_STATE)

    def describe(self) -> dict:
        return {**self.params, **{k: v for k, v in FIXED.items() if k != "tree_method"},
                "stratégie multi-horizon": "récursive"}


def time_series_search(history: pd.Series, window: int, grid: str, n_splits: int) -> tuple[dict, list[dict]]:
    """Expanding-window CV on the training window only (one-step-ahead MAE)."""
    X = make_features(history).iloc[-window:]
    y = history.iloc[-window:]
    mask = X.notna().all(axis=1).to_numpy()
    X, y = X[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float)
    g = GRIDS[grid]
    results = []
    for depth, lr, n_est in itertools.product(g["max_depth"], g["learning_rate"], g["n_estimators"]):
        params = {"max_depth": depth, "learning_rate": lr, "n_estimators": n_est}
        maes = []
        for tr, va in TimeSeriesSplit(n_splits=n_splits, gap=24).split(X):
            est = XGBRegressor(**params, **FIXED, n_jobs=-1, random_state=RANDOM_STATE).fit(X[tr], y[tr])
            maes.append(float(np.mean(np.abs(est.predict(X[va]) - y[va]))))
        results.append({**params, "cv_mae": float(np.mean(maes)), "cv_mae_folds": maes})
    results.sort(key=lambda r: r["cv_mae"])
    best = {k: results[0][k] for k in ("max_depth", "learning_rate", "n_estimators")}
    return best, results
