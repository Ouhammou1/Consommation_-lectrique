"""Residual diagnostics.

Two distinct objects are analysed:
  * FITTED residuals: in-sample one-step-ahead errors on the training window (how well the
    model describes the data it was estimated on);
  * FORECAST errors: out-of-sample multi-step errors on the test origins (actual - forecast).
    A positive error means the model UNDERESTIMATED demand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from backend.config import HORIZONS, LOCAL_TZ

LB_LAGS = (24, 48, 168)


def fr_num(value: float, decimals: int = 0, sign: bool = False) -> str:
    """French number formatting: thin space as thousands separator, comma as decimal mark."""
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    return text.replace(",", "\u202f").replace(".", ",")
DAY_NAMES = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
DAY_FULL = dict(zip(DAY_NAMES, ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]))


def _hist(x: np.ndarray, bins: int = 40) -> dict:
    counts, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    return {"centers": [round(float(c), 1) for c in centers], "counts": counts.tolist()}


def fitted_residual_diagnostics(resid: pd.Series, in_sample_note: str | None = None) -> dict:
    r = resid.dropna().to_numpy(dtype=float)
    lb = acorr_ljungbox(r, lags=list(LB_LAGS), return_df=True)
    a = acf(r, nlags=170, fft=True)
    recent = resid.iloc[-24 * 30:]
    return {
        "n": int(r.size),
        "mean": float(r.mean()), "std": float(r.std()),
        "skewness": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r)),
        "series": {"timestamps": [t.isoformat() for t in recent.index], "values": [round(float(v), 1) for v in recent]},
        "histogram": _hist(r),
        "acf": [round(float(v), 4) for v in a], "acf_conf": round(1.96 / np.sqrt(r.size), 4),
        "ljung_box": [{"lag": int(lag), "statistic": float(row.lb_stat), "p_value": float(row.lb_pvalue)}
                      for lag, row in zip(LB_LAGS, lb.itertuples())],
        "note": in_sample_note,
    }


def forecast_error_diagnostics(timestamps: np.ndarray, actual: np.ndarray, forecast: np.ndarray, valid: np.ndarray) -> dict:
    err = actual - forecast
    err = np.where(valid.astype(bool), err, np.nan)
    flat = err[np.isfinite(err)]
    local = pd.DatetimeIndex(pd.to_datetime(timestamps.ravel(), utc=True)).tz_convert(LOCAL_TZ)
    df = pd.DataFrame({"err": err.ravel(), "hour": local.hour, "dow": local.day_of_week}).dropna()
    by_hour = df.groupby("hour")["err"].mean()
    by_dow = df.groupby("dow")["err"].mean()
    by_step = np.nanmean(err, axis=0)
    return {
        "n": int(flat.size),
        "mean": float(flat.mean()), "std": float(flat.std()),
        "share_underestimation": float(np.mean(flat > 0)),
        "bias_by_horizon": {str(h): float(np.nanmean(err[:, :h])) for h in HORIZONS},
        "bias_by_step": [round(float(v), 1) for v in by_step],
        "bias_by_hour": {"hours": by_hour.index.tolist(), "values": [round(float(v), 1) for v in by_hour]},
        "bias_by_weekday": {"days": [DAY_NAMES[i] for i in by_dow.index], "values": [round(float(v), 1) for v in by_dow]},
        "histogram": _hist(flat),
    }


def interpret(model_label: str, fitted: dict, errors: dict) -> list[str]:
    msgs = []
    lb = {d["lag"]: d["p_value"] for d in fitted["ljung_box"]}
    acf_vals = fitted["acf"]
    conf = fitted["acf_conf"]
    if all(p < 0.05 for p in lb.values()):
        strongest = max(((k, abs(acf_vals[k])) for k in (1, 24, 168)), key=lambda t: t[1])
        msgs.append(f"Le test de Ljung-Box rejette l'absence d'autocorrélation des résidus d'ajustement (p < 0,05) : "
                    f"une partie de la structure temporelle n'est pas capturée (autocorrélation la plus forte parmi "
                    f"les retards 1, 24 et 168 : retard {strongest[0]}, ρ = {fr_num(acf_vals[strongest[0]], 2)}). Avec plusieurs "
                    f"milliers d'observations, ce test détecte aussi des dépendances faibles : il faut regarder "
                    f"l'amplitude des autocorrélations, pas seulement la p-valeur.")
    else:
        msgs.append("Le test de Ljung-Box ne rejette pas l'absence d'autocorrélation à tous les retards testés : "
                    "les résidus d'ajustement sont proches d'un bruit blanc.")
    if abs(acf_vals[168]) > max(0.1, 3 * conf):
        msgs.append(f"L'autocorrélation résiduelle au retard 168 h (ρ = {fr_num(acf_vals[168], 2)}) indique que le cycle "
                    "hebdomadaire n'est pas entièrement modélisé.")
    bias = errors["mean"]
    share_under = errors["share_underestimation"]
    direction = "sous-estime" if bias > 0 else "surestime"
    text = (f"Sur le test (hors échantillon), {model_label} {direction} la demande en moyenne de {fr_num(abs(bias))} MW "
            f"({share_under * 100:.0f} % des heures sont sous-estimées)")
    if (bias > 0 and share_under < 0.45) or (bias < 0 and share_under > 0.55):
        text += (" : la moyenne et la majorité des heures vont dans des sens opposés, car quelques erreurs de grande "
                 "amplitude dominent la moyenne")
    msgs.append(text + ".")
    hours = errors["bias_by_hour"]
    if hours["values"]:
        i = int(np.argmax(np.abs(hours["values"])))
        msgs.append(f"Le biais le plus marqué apparaît vers {hours['hours'][i]} h (heure locale) : "
                    f"{fr_num(hours['values'][i], sign=True)} MW en moyenne.")
    days = errors["bias_by_weekday"]
    if days["values"]:
        i = int(np.argmax(np.abs(days["values"])))
        msgs.append(f"Par jour de la semaine, l'erreur moyenne la plus forte concerne le {DAY_FULL[days['days'][i]]} "
                    f"({fr_num(days['values'][i], sign=True)} MW).")
    steps = errors["bias_by_step"]
    msgs.append(f"L'erreur moyenne passe de {fr_num(steps[0], sign=True)} MW à 1 h à {fr_num(np.mean(steps[-24:]), sign=True)} MW "
                "sur les 24 dernières heures de l'horizon de 168 h.")
    return msgs
