from __future__ import annotations

import io

import numpy as np
import pandas as pd
from flask import Blueprint, Response, jsonify, request

from backend.config import LOCAL_TZ, MODEL_IDS, PEAK_PERCENTILE
from backend.forecasting import peaks
from backend.forecasting.preprocessing import split_bounds
from backend.services import artifacts
from backend.services.validation import ApiError, parse_float, parse_horizon, parse_int, parse_model

bp = Blueprint("forecast", __name__, url_prefix="/api")

DISCLAIMER = ("Démonstration de prévision historique : les données s'arrêtent à la dernière observation du jeu "
              "OPSD ; les prévisions démarrent juste après cette observation, et non à la date du jour.")


def _forecast_block(mid: str, horizon: int) -> dict:
    final = artifacts.final_forecast()
    comp = artifacts.metrics("comparison")
    f = final["models"][mid]
    fc = np.array(f["forecast"][:horizon], dtype=float)
    ts = f["timestamps"][:horizon]
    i_max, i_min = int(np.argmax(fc)), int(np.argmin(fc))
    return {"model": mid, "label": comp["models"][mid]["label"], "timestamps": ts,
            "forecast": f["forecast"][:horizon], "lower": f["lower"][:horizon], "upper": f["upper"][:horizon],
            "interval_type": f["interval_type"], "max_mw": float(fc[i_max]), "max_timestamp": ts[i_max],
            "min_mw": float(fc[i_min]), "min_timestamp": ts[i_min]}


def _history(hours: int) -> dict:
    y = artifacts.clean_series().iloc[-hours:]
    return {"timestamps": [t.isoformat() for t in y.index], "values": artifacts.to_list(y.to_numpy())}


@bp.get("/forecast")
def forecast():
    model = parse_model(request.args.get("model"), allow_all=True,
                        default=artifacts.metrics("comparison")["selection"]["best_model"])
    horizon = parse_horizon(request.args.get("horizon"))
    history_hours = parse_int(request.args.get("history_hours"), "history_hours", 24, 24 * 28, 168)
    final = artifacts.final_forecast()
    comp = artifacts.metrics("comparison")
    models = list(final["models"]) if model == "all" else [model]
    return jsonify({
        "last_observation": final["last_observation"],
        "last_observation_local": pd.Timestamp(final["last_observation"]).tz_convert(LOCAL_TZ).isoformat(),
        "horizon": horizon, "interval_level": final["interval_level"], "best_model": comp["selection"]["best_model"],
        "history": _history(history_hours), "forecasts": [_forecast_block(m, horizon) for m in models],
        "disclaimer": DISCLAIMER,
        "interval_note": ("Les intervalles sont des estimations, pas des garanties : intervalles gaussiens du modèle "
                          "pour SARIMA, intervalles empiriques calibrés sur les erreurs de validation (par horizon) "
                          "pour les autres modèles. Leur couverture réelle sur le test est indiquée dans la page "
                          "Comparaison."),
    })


@bp.get("/export/forecast")
def export_forecast():
    model = parse_model(request.args.get("model"), allow_all=True,
                        default=artifacts.metrics("comparison")["selection"]["best_model"])
    horizon = parse_horizon(request.args.get("horizon"))
    final = artifacts.final_forecast()
    models = list(final["models"]) if model == "all" else [model]
    frames = []
    for m in models:
        b = _forecast_block(m, horizon)
        ts = pd.DatetimeIndex(pd.to_datetime(b["timestamps"], utc=True))
        frames.append(pd.DataFrame({"model": m, "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "local_time": ts.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d %H:%M %Z"),
                                    "forecast_mw": b["forecast"], "lower_mw": b["lower"], "upper_mw": b["upper"],
                                    "interval_type": b["interval_type"]}))
    buf = io.StringIO()
    pd.concat(frames).to_csv(buf, index=False)
    name = f"prevision_{model}_{horizon}h.csv"
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@bp.get("/peaks")
def peak_anticipation():
    comp = artifacts.metrics("comparison")
    model = parse_model(request.args.get("model"), default=comp["selection"]["best_model"])
    horizon = parse_horizon(request.args.get("horizon"), default=168)
    threshold_mw = parse_float(request.args.get("threshold"), "threshold", 1_000, 200_000)
    percentile = parse_float(request.args.get("percentile"), "percentile", 50, 99.9)
    if threshold_mw is not None and percentile is not None:
        raise ApiError("Indiquez soit 'threshold' (MW), soit 'percentile', pas les deux.")
    y = artifacts.clean_series()
    train_end, _ = split_bounds(len(y))
    if threshold_mw is None:
        percentile = percentile or PEAK_PERCENTILE
        threshold_mw = peaks.peak_threshold(y.iloc[:train_end], percentile)
        source = f"{percentile:g}e centile de la demande d'entraînement ({y.index[0]:%Y-%m-%d} → {y.index[train_end - 1]:%Y-%m-%d})"
    else:
        source = "Seuil fixé manuellement"

    block = _forecast_block(model, horizon)
    fc = np.array(block["forecast"], dtype=float)
    upper = np.array(block["upper"], dtype=float)
    summary = peaks.forecast_peak_summary(block["timestamps"], fc, threshold_mw, upper)

    evaluation = {}
    for m in MODEL_IDS:
        mats = artifacts.backtest_matrices(m)
        evaluation[m] = peaks.evaluate_peaks(mats["actual"], mats["forecast"], threshold_mw)[str(horizon)]
    return jsonify({
        "model": model, "label": block["label"], "horizon": horizon,
        "threshold_mw": threshold_mw, "threshold_source": source, "percentile": percentile,
        "share_of_training_hours_above": float((y.iloc[:train_end] >= threshold_mw).mean()),
        "forecast": block, "summary": summary, "history": _history(72),
        "historical_evaluation": {"by_model": evaluation,
                                  "labels": {m: comp["models"][m]["label"] for m in MODEL_IDS},
                                  "n_origins": comp["n_origins"]["test"],
                                  "period": comp["splits"]["test"]},
        "note": ("Les alertes résultent d'un franchissement déterministe du seuil par la prévision ponctuelle ; ce ne "
                 "sont pas des probabilités. La vigilance tient compte de la borne haute de l'intervalle de prévision."),
    })
