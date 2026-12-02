from __future__ import annotations

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request

from backend.config import MODEL_IDS
from backend.services import artifacts
from backend.services.validation import ApiError, parse_date

bp = Blueprint("models", __name__, url_prefix="/api/models")


@bp.get("")
def list_models():
    comp = artifacts.metrics("comparison")
    best = comp["selection"]["best_model"]
    out = []
    for mid, info in comp["models"].items():
        out.append({"id": mid, "label": info["label"], "family": info["family"], "is_best": mid == best,
                    "hyperparameters": info["hyperparameters"], "selection": info["selection"],
                    "native_intervals": info["native_intervals"], "fit_seconds": info["fit_seconds"],
                    "search_seconds": info["search_seconds"],
                    "predict_seconds_per_origin": info["predict_seconds_per_origin"]})
    return jsonify({"models": out, "best_model": best, "mode": comp["mode"],
                    "training_windows": comp["training_windows"]})


@bp.get("/comparison")
def comparison():
    comp = artifacts.metrics("comparison")
    return jsonify({k: v for k, v in comp.items() if k != "models"} | {
        "models": {m: {"label": v["label"], "family": v["family"], "fit_seconds": v["fit_seconds"],
                       "predict_seconds_per_origin": v["predict_seconds_per_origin"]} for m, v in comp["models"].items()}})


@bp.get("/<model_id>/diagnostics")
def model_diagnostics(model_id: str):
    if model_id not in MODEL_IDS:
        raise ApiError(f"Modèle inconnu '{model_id}'.", 404)
    return jsonify(artifacts.diagnostics(model_id))


@bp.get("/backtest")
def backtest():
    """Observed vs predicted values on the test split for one forecast origin."""
    comp = artifacts.metrics("comparison")
    intervals = artifacts.metrics("intervals")
    raw_models = request.args.get("models")
    models = raw_models.split(",") if raw_models else list(comp["models"])
    unknown = [m for m in models if m not in comp["models"]]
    if unknown:
        raise ApiError(f"Modèle(s) inconnu(s) : {', '.join(unknown)}.")
    df = artifacts.test_backtests()
    origins = pd.DatetimeIndex(df["origin"].unique()).sort_values()
    origin = parse_date(request.args.get("origin"), "origin")
    if origin is None:
        origin = df.groupby("origin")["actual"].max().idxmax()  # window with the highest observed demand
    elif origin not in origins:
        raise ApiError("Origine inconnue : choisissez une origine de la liste 'origins'.", 404)
    sub = df[df["origin"] == origin]
    series = []
    for m in models:
        s = sub[sub["model"] == m].sort_values("step")
        fc = s["forecast"].to_numpy()
        if intervals[m]["type"] == "native":
            lo, hi = s["native_lower"].to_numpy(), s["native_upper"].to_numpy()
        else:
            q = intervals[m]["empirical_quantiles"]
            lo, hi = fc + np.array(q["lower"]), fc + np.array(q["upper"])
        series.append({"model": m, "label": comp["models"][m]["label"], "forecast": artifacts.to_list(fc),
                       "lower": artifacts.to_list(lo), "upper": artifacts.to_list(hi), "interval_type": intervals[m]["type"]})
    first = sub[sub["model"] == models[0]].sort_values("step")
    return jsonify({"origin": pd.Timestamp(origin).isoformat(), "origins": [o.isoformat() for o in origins],
                    "timestamps": [t.isoformat() for t in first["timestamp"]],
                    "actual": artifacts.to_list(first["actual"].to_numpy()), "series": series})
