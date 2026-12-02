"""Common forecaster interface.

Leakage protection is structural: ``fit`` receives only the history up to the end of
the training period, and ``predict`` receives, for each forecast origin, the history
truncated at that origin. A model therefore never has access to future observations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ForecastOutput:
    mean: np.ndarray                    # shape (n_origins, horizon)
    lower: np.ndarray | None = None     # native interval bounds, if the model has them
    upper: np.ndarray | None = None


class Forecaster:
    model_id: str = "base"
    native_intervals: bool = False

    def fit(self, history: pd.Series, window: int) -> "Forecaster":
        """Fit on the last ``window`` observations of ``history`` (which ends at the training cut-off).

        Earlier observations may only be used as lagged inputs (feature context)."""
        raise NotImplementedError

    def predict(self, histories: list[pd.Series], horizon: int) -> ForecastOutput:
        """Forecast ``horizon`` steps after the last timestamp of each history."""
        raise NotImplementedError

    def fitted_residuals(self) -> pd.Series:
        """In-sample one-step-ahead residuals on the training window."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {}
