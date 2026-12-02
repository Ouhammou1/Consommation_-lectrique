"""Exploratory time series analysis (results are cached as JSON by scripts/analyze.py)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from backend.config import LOCAL_TZ

DAY_NAMES = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MONTH_NAMES = ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin", "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."]


def _local(y: pd.Series) -> pd.Series:
    return y.tz_convert(LOCAL_TZ)


def _iso(index) -> list[str]:
    return [t.isoformat() for t in index]


def _round(values, nd=1) -> list:
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), nd) for v in values]


def seasonality(y: pd.Series) -> dict:
    """Calendar profiles computed in German local time (DST handled by tz conversion)."""
    loc = _local(y)
    hour, dow, month = loc.index.hour, loc.index.day_of_week, loc.index.month
    weekend = dow >= 5
    hourly_wd = loc[~weekend].groupby(hour[~weekend]).mean()
    hourly_we = loc[weekend].groupby(hour[weekend]).mean()
    by_dow = loc.groupby(dow).mean()
    by_month = loc.groupby(month).mean()
    by_year = loc.groupby(loc.index.year).agg(["mean", "max", "count"])
    heat = loc.groupby([dow, hour]).mean().unstack()

    daily = loc.resample("D").mean()
    weekly = loc.resample("W-MON", label="left", closed="left").mean()
    monthly = loc.resample("MS").mean()
    return {
        "hourly_profile": {"hours": list(range(24)), "weekday": _round(hourly_wd.values), "weekend": _round(hourly_we.values)},
        "weekday_profile": {"days": DAY_NAMES, "mean": _round(by_dow.values)},
        "weekday_vs_weekend": {"weekday_mean": float(loc[~weekend].mean()), "weekend_mean": float(loc[weekend].mean())},
        "monthly_profile": {"months": MONTH_NAMES, "mean": _round(by_month.values)},
        "annual": {"years": [int(v) for v in by_year.index], "mean": _round(by_year["mean"]), "max": _round(by_year["max"]),
                   "n_hours": [int(v) for v in by_year["count"]]},
        "heatmap": {"days": DAY_NAMES, "hours": list(range(24)), "values": [_round(r) for r in heat.values]},
        "averages": {
            "daily": {"timestamps": [d.strftime("%Y-%m-%d") for d in daily.index], "values": _round(daily.values)},
            "weekly": {"timestamps": [d.strftime("%Y-%m-%d") for d in weekly.index], "values": _round(weekly.values)},
            "monthly": {"timestamps": [d.strftime("%Y-%m") for d in monthly.index], "values": _round(monthly.values)},
        },
        "rolling": rolling_stats(y),
        "explanation": (
            "La demande suit un cycle journalier marqué (creux nocturne, pic en journée), un cycle hebdomadaire "
            "(demande plus faible le samedi et surtout le dimanche) et un cycle annuel (plus forte en hiver à cause "
            "de l'éclairage et du chauffage). Les profils sont calculés en heure locale allemande (Europe/Berlin), "
            "en tenant compte du passage heure d'été / heure d'hiver."
        ),
    }


def rolling_stats(y: pd.Series) -> dict:
    """30-day rolling mean / std, sampled daily for display."""
    window = 24 * 30
    rm = y.rolling(window, min_periods=window).mean().resample("D").last()
    rs = y.rolling(window, min_periods=window).std().resample("D").last()
    return {
        "window_hours": window,
        "timestamps": [d.strftime("%Y-%m-%d") for d in rm.index],
        "mean": _round(rm.values), "std": _round(rs.values),
        "explanation": (
            "La moyenne mobile sur 30 jours varie avec les saisons (niveau non constant) et l'écart-type mobile "
            "change aussi : la série brute n'est donc pas stationnaire au sens strict."
        ),
    }


def decomposition(y_train: pd.Series) -> dict:
    """MSTL (24 h + 168 h) on the last 8 weeks of training data and STL on daily means."""
    recent = y_train.iloc[-24 * 7 * 8:]
    mstl = MSTL(recent.to_numpy(), periods=(24, 168), stl_kwargs={"robust": True}).fit()
    seas = np.asarray(mstl.seasonal)
    daily = y_train.tz_convert(LOCAL_TZ).resample("D").mean()
    stl = STL(daily, period=7, robust=True, trend=91).fit()
    var_resid = np.var(mstl.resid)
    strength_daily = max(0.0, 1 - var_resid / np.var(seas[:, 0] + mstl.resid))
    strength_weekly = max(0.0, 1 - var_resid / np.var(seas[:, 1] + mstl.resid))
    return {
        "hourly_mstl": {
            "timestamps": _iso(recent.index), "observed": _round(recent.values), "trend": _round(mstl.trend),
            "seasonal_24": _round(seas[:, 0]), "seasonal_168": _round(seas[:, 1]), "resid": _round(mstl.resid),
            "strength_daily": round(float(strength_daily), 3), "strength_weekly": round(float(strength_weekly), 3),
        },
        "daily_stl": {
            "timestamps": [d.strftime("%Y-%m-%d") for d in daily.index], "observed": _round(daily.values),
            "trend": _round(stl.trend.values), "seasonal_7": _round(stl.seasonal.values), "resid": _round(stl.resid.values),
        },
        "explanation": (
            "La décomposition sépare la série en tendance (évolution lente), composantes saisonnières (motifs "
            "répétitifs) et résidu (ce qui reste). Sur les 8 dernières semaines d'entraînement, MSTL isole un "
            "cycle de 24 h et un cycle de 168 h (semaine). Sur les moyennes journalières, STL (période 7 jours) "
            "montre une tendance lente qui contient surtout le cycle annuel hiver/été. Une force saisonnière "
            "proche de 1 indique une saisonnalité très marquée."
        ),
    }


def _stationarity_tests(x: np.ndarray) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, _, adf_crit, _ = adfuller(x, maxlag=48, autolag="AIC")
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(x, regression="c", nlags="auto")
    adf_stationary = adf_p < 0.05
    kpss_stationary = kpss_p > 0.05
    if adf_stationary and kpss_stationary:
        verdict, text = "stationnaire", "Les deux tests concluent à la stationnarité."
    elif not adf_stationary and not kpss_stationary:
        verdict, text = "non stationnaire", "Les deux tests concluent à la non-stationnarité : une différenciation est nécessaire."
    elif adf_stationary and not kpss_stationary:
        verdict, text = "stationnaire autour d'une composante persistante", (
            "ADF rejette la racine unitaire mais KPSS rejette la stationnarité : la série n'a pas de racine "
            "unitaire mais présente une forte persistance / saisonnalité (cas fréquent sur de longues séries).")
    else:
        verdict, text = "non concluant", "ADF ne rejette pas la racine unitaire mais KPSS ne rejette pas la stationnarité : résultats contradictoires."
    return {
        "adf": {"statistic": float(adf_stat), "p_value": float(adf_p), "lags": int(adf_lags),
                "critical_values": {k: float(v) for k, v in adf_crit.items()}, "stationary": bool(adf_stationary)},
        "kpss": {"statistic": float(kpss_stat), "p_value": float(kpss_p), "lags": int(kpss_lags),
                 "critical_values": {k: float(v) for k, v in kpss_crit.items()}, "stationary": bool(kpss_stationary),
                 "p_value_note": "La p-valeur KPSS est tabulée entre 0,01 et 0,10 (valeurs bornées)."},
        "verdict": verdict, "interpretation": text,
    }


def transformations(y: np.ndarray) -> dict[str, np.ndarray]:
    d1 = np.diff(y)
    d24 = y[24:] - y[:-24]
    return {
        "brute": y,
        "diff_1": d1,
        "diff_24": d24,
        "diff_1_diff_24": np.diff(d24),
    }


TRANSFORM_LABELS = {
    "brute": "Série brute",
    "diff_1": "Différence ordinaire (1 - B)",
    "diff_24": "Différence saisonnière (1 - B²⁴)",
    "diff_1_diff_24": "Différences ordinaire et saisonnière (1 - B)(1 - B²⁴)",
}


def stationarity(y_train: pd.Series) -> dict:
    """ADF and KPSS on the raw and differenced training series (last 2 years for KPSS/ADF speed)."""
    x = y_train.iloc[-24 * 730:].to_numpy(dtype=float)
    results = []
    for key, arr in transformations(x).items():
        res = _stationarity_tests(arr)
        res.update(key=key, label=TRANSFORM_LABELS[key], n_obs=int(len(arr)))
        results.append(res)
    return {
        "sample": {"start": y_train.index[-len(x)].isoformat(), "end": y_train.index[-1].isoformat(), "n_obs": int(len(x))},
        "tests": results,
        "explanation": (
            "Une série stationnaire a une moyenne, une variance et une autocorrélation stables dans le temps. "
            "Le test ADF (Dickey-Fuller augmenté) a pour hypothèse nulle « la série a une racine unitaire » "
            "(non stationnaire) : une p-valeur < 0,05 conduit à conclure à la stationnarité. Le test KPSS a "
            "l'hypothèse inverse (« la série est stationnaire ») : une p-valeur < 0,05 conduit à rejeter la "
            "stationnarité. Utiliser les deux tests ensemble rend la conclusion plus fiable. Les tests sont "
            "calculés uniquement sur les deux dernières années de la période d'entraînement."
        ),
        "conclusion": _stationarity_conclusion(results),
    }


def _stationarity_conclusion(results: list[dict]) -> str:
    by_key = {r["key"]: r for r in results}
    parts = [f"Série brute : {by_key['brute']['verdict']}.",
             f"Après différence saisonnière (24 h) : {by_key['diff_24']['verdict']}.",
             f"Après différences ordinaire et saisonnière : {by_key['diff_1_diff_24']['verdict']}."]
    parts.append("Le corrélogramme de la série brute décroît lentement aux retards multiples de 24 : une "
                 "différence saisonnière D = 1 (période 24) est retenue pour SARIMA ; l'ordre d est choisi "
                 "par les tests sur la fenêtre d'entraînement de SARIMA (voir la page Modèles).")
    return " ".join(parts)


def acf_pacf(y_train: pd.Series, nlags_acf: int = 170, nlags_pacf: int = 72) -> dict:
    x = y_train.iloc[-24 * 730:].to_numpy(dtype=float)
    out = []
    for key, arr in transformations(x).items():
        a = acf(arr, nlags=nlags_acf, fft=True)
        p = pacf(arr, nlags=nlags_pacf, method="ywm")
        out.append({"key": key, "label": TRANSFORM_LABELS[key], "acf": _round(a, 4), "pacf": _round(p, 4),
                    "conf": round(1.96 / np.sqrt(len(arr)), 4)})
    return {
        "series": out,
        "explanation": (
            "L'ACF mesure la corrélation entre la série et sa version décalée de k heures ; la PACF mesure cette "
            "corrélation une fois retirées les corrélations des retards intermédiaires. Sur la série brute, l'ACF "
            "présente des pics aux retards 24, 48, … et 168 : c'est la signature des saisonnalités journalière "
            "et hebdomadaire. Après différenciation, les autocorrélations restantes guident le choix des ordres "
            "p, q (retards courts) et P, Q (retards multiples de 24) du modèle SARIMA. La bande grise correspond "
            "à l'intervalle ±1,96/√n : une barre qui en sort est significativement non nulle."
        ),
    }
