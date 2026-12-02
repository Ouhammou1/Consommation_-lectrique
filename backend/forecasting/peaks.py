"""Demand peak anticipation: threshold, forecast peak summary, alert level and evaluation.

A peak hour is an hour whose demand is at or above a threshold (by default the 95th
percentile of the TRAINING data). Alerts are deterministic threshold crossings of the
point forecast; they are not probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import HORIZONS

VIGILANCE_MARGIN = 0.03  # forecast maximum within 3 % below the threshold -> vigilance


def peak_threshold(y_train: pd.Series, percentile: float) -> float:
    return float(np.percentile(y_train.to_numpy(dtype=float), percentile))


def alert_level(forecast: np.ndarray, threshold: float, upper: np.ndarray | None = None) -> dict:
    n_peak = int(np.sum(forecast >= threshold))
    fmax = float(np.max(forecast))
    upper_cross = bool(upper is not None and np.any(upper >= threshold))
    if n_peak > 0:
        level, label, text = "alerte", "Alerte forte demande", (
            f"La prévision dépasse le seuil pendant {n_peak} heure(s).")
    elif fmax >= threshold * (1 - VIGILANCE_MARGIN) or upper_cross:
        level, label = "vigilance", "Vigilance"
        text = ("Le maximum prévu est proche du seuil" if fmax >= threshold * (1 - VIGILANCE_MARGIN)
                else "La prévision reste sous le seuil mais la borne haute de l'intervalle le dépasse")
        text += " : un dépassement reste possible compte tenu de l'erreur de prévision."
    else:
        level, label, text = "normal", "Normal", "Aucun dépassement du seuil n'est prévu, même en tenant compte de la borne haute de l'intervalle."
    return {"level": level, "label": label, "message": text, "n_peak_hours": n_peak}


def forecast_peak_summary(timestamps: list, forecast: np.ndarray, threshold: float, upper: np.ndarray | None = None) -> dict:
    forecast = np.asarray(forecast, dtype=float)
    i = int(np.argmax(forecast))
    above = forecast >= threshold
    periods, start = [], None
    for k, flag in enumerate(above):
        if flag and start is None:
            start = k
        if start is not None and (not flag or k == len(above) - 1):
            end = k if flag else k - 1
            periods.append({"start": str(timestamps[start]), "end": str(timestamps[end]),
                            "max_mw": float(forecast[start:end + 1].max())})
            start = None
    return {
        "max_mw": float(forecast[i]), "max_timestamp": str(timestamps[i]),
        "min_mw": float(np.min(forecast)), "threshold_mw": float(threshold),
        "peak_periods": periods, **alert_level(forecast, threshold, upper),
    }


def evaluate_peaks(actual: np.ndarray, forecast: np.ndarray, threshold: float) -> dict:
    """Hour-level detection metrics plus peak magnitude and timing errors, per horizon.

    actual/forecast: (n_origins, max_horizon) matrices from the walk-forward test backtest."""
    out = {}
    for h in HORIZONS:
        a, f = actual[:, :h], forecast[:, :h]
        obs_peak, pred_peak = a >= threshold, f >= threshold
        tp = int(np.sum(obs_peak & pred_peak))
        fp = int(np.sum(~obs_peak & pred_peak))
        fn = int(np.sum(obs_peak & ~pred_peak))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if tp + fp and tp + fn else None)
        magnitude = f.max(axis=1) - a.max(axis=1)
        timing = np.abs(f.argmax(axis=1) - a.argmax(axis=1))
        # Daily peak timing: hour of the maximum of each 24 h block, predicted vs observed.
        days_a, days_f = a.reshape(a.shape[0], -1, 24), f.reshape(f.shape[0], -1, 24)
        daily_timing = np.abs(days_f.argmax(axis=2) - days_a.argmax(axis=2))
        daily_magnitude = days_f.max(axis=2) - days_a.max(axis=2)
        win_obs, win_pred = obs_peak.any(axis=1), pred_peak.any(axis=1)
        out[str(h)] = {
            "observed_peak_hours": int(obs_peak.sum()), "predicted_peak_hours": int(pred_peak.sum()),
            "true_positives": tp, "false_alerts": fp, "missed_peaks": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "windows_with_observed_peak": int(win_obs.sum()), "windows_with_predicted_peak": int(win_pred.sum()),
            "windows_correctly_flagged": int(np.sum(win_obs & win_pred)),
            "peak_magnitude_bias_mw": float(magnitude.mean()),
            "peak_magnitude_mae_mw": float(np.abs(magnitude).mean()),
            "peak_timing_mae_hours": float(timing.mean()),
            "daily_peak_magnitude_mae_mw": float(np.abs(daily_magnitude).mean()),
            "daily_peak_timing_mae_hours": float(daily_timing.mean()),
            "n_windows": int(a.shape[0]),
        }
    return out
