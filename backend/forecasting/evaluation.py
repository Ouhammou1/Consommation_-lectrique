"""Walk-forward evaluation: forecast origins, backtests, metrics and empirical intervals."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from backend.config import HORIZONS, INTERVAL_LEVEL
from backend.forecasting.base import Forecaster

ORIGIN_HOUR_UTC = 23  # same issuance hour as the final forecast (last observation 23:00 UTC)


# ----------------------------------------------------------------------------- metrics
def compute_metrics(actual: np.ndarray, pred: np.ndarray, valid: np.ndarray | None = None) -> dict:
    a, p = np.asarray(actual, dtype=float).ravel(), np.asarray(pred, dtype=float).ravel()
    keep = np.isfinite(a) & np.isfinite(p)
    if valid is not None:
        keep &= np.asarray(valid, dtype=bool).ravel()
    a, p = a[keep], p[keep]
    if a.size == 0:
        return {"mae": None, "rmse": None, "mape": None, "smape": None, "n": 0}
    err = a - p
    denom = np.abs(a) + np.abs(p)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err) / np.abs(a)) * 100),
        "smape": float(np.mean(np.where(denom == 0, 0.0, 2 * np.abs(err) / denom)) * 100),
        "n": int(a.size),
    }


# ----------------------------------------------------------------------------- origins
def select_origins(index: pd.DatetimeIndex, seg_start: int, seg_end: int, n_origins: int, horizon: int) -> list[int]:
    """Evenly spaced origins (position of the last observed hour) inside [seg_start-1, seg_end-1-horizon].

    All forecast targets of every origin fall inside the segment; origins are at 23:00 UTC."""
    lo, hi = seg_start - 1, seg_end - 1 - horizon
    candidates = [p for p in range(lo, hi + 1) if index[p].hour == ORIGIN_HOUR_UTC]
    if not candidates:
        raise ValueError("Segment trop court pour l'horizon demandé")
    pick = np.unique(np.round(np.linspace(0, len(candidates) - 1, min(n_origins, len(candidates)))).astype(int))
    return [candidates[i] for i in pick]


# ----------------------------------------------------------------------------- backtest
def backtest(model: Forecaster, y: pd.Series, origins: list[int], horizon: int) -> dict:
    """Forecast from each origin using only y[:origin+1]; actual values are looked up afterwards."""
    histories = [y.iloc[: o + 1] for o in origins]
    t0 = time.perf_counter()
    out = model.predict(histories, horizon)
    elapsed = time.perf_counter() - t0
    actual = np.vstack([y.iloc[o + 1: o + 1 + horizon].to_numpy(dtype=float) for o in origins])
    timestamps = np.vstack([y.index[o + 1: o + 1 + horizon].to_numpy() for o in origins])
    return {
        "origins": [y.index[o] for o in origins], "timestamps": timestamps, "actual": actual,
        "mean": out.mean, "lower": out.lower, "upper": out.upper,
        "predict_seconds_per_origin": elapsed / len(origins),
    }


def backtest_to_frame(bt: dict, model_id: str, phase: str) -> pd.DataFrame:
    n, h = bt["mean"].shape
    frame = pd.DataFrame({
        "phase": phase, "model": model_id,
        "origin": np.repeat(pd.DatetimeIndex(bt["origins"]), h),
        "step": np.tile(np.arange(1, h + 1), n),
        "timestamp": pd.DatetimeIndex(bt["timestamps"].ravel()),
        "actual": bt["actual"].ravel(), "forecast": bt["mean"].ravel(),
        "native_lower": np.nan if bt["lower"] is None else bt["lower"].ravel(),
        "native_upper": np.nan if bt["upper"] is None else bt["upper"].ravel(),
    })
    return frame


def frame_to_matrices(df: pd.DataFrame) -> dict:
    """Inverse of backtest_to_frame for one model/phase (rows sorted by origin, step)."""
    df = df.sort_values(["origin", "step"])
    origins = df["origin"].unique()
    h = int(df["step"].max())
    shape = (len(origins), h)
    out = {"origins": list(pd.DatetimeIndex(origins)), "timestamps": df["timestamp"].to_numpy().reshape(shape)}
    for col in ("actual", "forecast", "native_lower", "native_upper", "valid"):
        if col in df:
            out[col] = df[col].to_numpy().reshape(shape)
    return out


def horizon_metrics(actual: np.ndarray, pred: np.ndarray, valid: np.ndarray | None = None) -> dict:
    return {str(h): compute_metrics(actual[:, :h], pred[:, :h], None if valid is None else valid[:, :h])
            for h in HORIZONS}


# ----------------------------------------------------------------------------- intervals
def empirical_error_quantiles(errors: np.ndarray, level: float = INTERVAL_LEVEL, half_window: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Horizon-specific quantiles of validation errors (actual - forecast).

    For step k, errors from steps [k-half_window, k+half_window] are pooled across origins
    so that each quantile rests on enough observations."""
    n_steps = errors.shape[1]
    alpha = (1 - level) / 2
    lo, hi = np.empty(n_steps), np.empty(n_steps)
    for k in range(n_steps):
        a, b = max(0, k - half_window), min(n_steps, k + half_window + 1)
        pool = errors[:, a:b].ravel()
        pool = pool[np.isfinite(pool)]
        lo[k], hi[k] = np.quantile(pool, alpha), np.quantile(pool, 1 - alpha)
    return lo, hi


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    out = {}
    for h in HORIZONS:
        a, l_, u = actual[:, :h], lower[:, :h], upper[:, :h]
        ok = np.isfinite(a) & np.isfinite(l_) & np.isfinite(u)
        inside = (a >= l_) & (a <= u)
        out[str(h)] = {"coverage": float(inside[ok].mean()), "mean_width": float((u - l_)[ok].mean())}
    return out
