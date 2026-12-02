from __future__ import annotations

from flask import Blueprint, jsonify

from backend.services import artifacts

bp = Blueprint("analysis", __name__, url_prefix="/api/analysis")


@bp.get("/seasonality")
def seasonality():
    return jsonify(artifacts.analysis("seasonality"))


@bp.get("/stationarity")
def stationarity():
    return jsonify(artifacts.analysis("stationarity"))


@bp.get("/decomposition")
def decomposition():
    return jsonify(artifacts.analysis("decomposition"))


@bp.get("/acf-pacf")
def acf_pacf():
    return jsonify(artifacts.analysis("acf_pacf"))
