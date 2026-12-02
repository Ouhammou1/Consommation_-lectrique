"""Random Forest regressor with time series features and recursive multi-step forecasting."""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor

from backend.config import RANDOM_STATE
from backend.forecasting.features import RecursiveTreeForecaster


class RandomForestForecaster(RecursiveTreeForecaster):
    model_id = "random_forest"

    def __init__(self, n_estimators: int = 300, max_depth: int | None = 20, min_samples_leaf: int = 3,
                 max_features: float = 0.5):
        self.params = {"n_estimators": n_estimators, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
                       "max_features": max_features}

    def build_estimator(self):
        return RandomForestRegressor(**self.params, n_jobs=-1, random_state=RANDOM_STATE)

    def describe(self) -> dict:
        return {**self.params, "stratégie multi-horizon": "récursive"}
