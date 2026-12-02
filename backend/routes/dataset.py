from __future__ import annotations

import pandas as pd
from flask import Blueprint, jsonify, request

from backend.config import LOCAL_TZ, get_mode
from backend.services import artifacts
from backend.services.validation import ApiError, parse_date

bp = Blueprint("dataset", __name__, url_prefix="/api")

MAX_HOURLY_POINTS = 24 * 120  # beyond ~4 months the hourly series is aggregated


@bp.get("/health")
def health():
    checks = {}
    for name, fn in {"dataset": artifacts.clean_series, "analysis": lambda: artifacts.analysis("seasonality"),
                     "models": lambda: artifacts.metrics("comparison"), "forecast": artifacts.final_forecast}.items():
        try:
            fn()
            checks[name] = True
        except artifacts.ArtifactMissing:
            checks[name] = False
    mode = None
    if checks["models"]:
        mode = artifacts.metrics("comparison")["mode"]
    return jsonify({"status": "ok" if all(checks.values()) else "incomplete", "artifacts": checks,
                    "evaluation_mode": mode, "configured_mode": get_mode()})


@bp.get("/dataset/info")
def dataset_info():
    meta = artifacts.metadata()
    y = artifacts.clean_series()
    last = y.index[-1]
    return jsonify({
        "metadata": meta,
        "summary": {
            "n_observations": int(len(y)), "start": y.index[0].isoformat(), "end": last.isoformat(),
            "end_local": last.tz_convert(LOCAL_TZ).isoformat(),
            "last_value_mw": float(y.iloc[-1]), "mean_mw": float(y.mean()), "std_mw": float(y.std()),
            "min_mw": float(y.min()), "min_timestamp": y.idxmin().isoformat(),
            "max_mw": float(y.max()), "max_timestamp": y.idxmax().isoformat(),
        },
    })


@bp.get("/dataset/quality")
def dataset_quality():
    return jsonify(artifacts.analysis("quality"))


@bp.get("/consumption/history")
def history():
    y = artifacts.clean_series()
    start = parse_date(request.args.get("start"), "start")
    end = parse_date(request.args.get("end"), "end")
    resolution = request.args.get("resolution", "auto")
    if resolution not in ("auto", "hourly", "daily", "weekly"):
        raise ApiError("Paramètre 'resolution' invalide (auto, hourly, daily, weekly).")
    if end is not None and len(request.args.get("end", "")) <= 10:
        end = end + pd.Timedelta(hours=23)  # a date-only end bound includes the whole day
    if start and end and start > end:
        raise ApiError("La date de début doit précéder la date de fin.")
    sub = y.loc[start:end]
    if sub.empty:
        raise ApiError(f"Aucune donnée dans cette période (données disponibles du {y.index[0]:%Y-%m-%d} "
                       f"au {y.index[-1]:%Y-%m-%d}).", 404)
    if resolution == "auto":
        resolution = "hourly" if len(sub) <= MAX_HOURLY_POINTS else "daily"
    if resolution == "hourly" and len(sub) > 24 * 400:
        raise ApiError("Période trop longue pour une résolution horaire (maximum 400 jours).")
    if resolution == "hourly":
        series = sub
    else:
        local = sub.tz_convert(LOCAL_TZ)
        series = local.resample("D" if resolution == "daily" else "W-MON").mean().dropna()
    return jsonify({
        "resolution": resolution, "start": sub.index[0].isoformat(), "end": sub.index[-1].isoformat(),
        "timestamps": [t.isoformat() for t in series.index], "values": artifacts.to_list(series.to_numpy()),
        "stats": {"mean": float(sub.mean()), "min": float(sub.min()), "max": float(sub.max()), "std": float(sub.std()),
                  "n_hours": int(len(sub))},
        "available": {"start": y.index[0].isoformat(), "end": y.index[-1].isoformat()},
    })
