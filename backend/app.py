"""Flask REST API serving precomputed analyses, evaluations and forecasts.

Run:  python -m backend.app   (or `make backend`)
"""
from __future__ import annotations

import os

from flask import Flask, jsonify
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from backend.routes import analysis, dataset, forecast, models
from backend.services.artifacts import ArtifactMissing
from backend.services.validation import ApiError


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    for module in (dataset, analysis, models, forecast):
        app.register_blueprint(module.bp)

    @app.errorhandler(ApiError)
    def api_error(err: ApiError):
        return jsonify({"error": err.message, "status": err.status}), err.status

    @app.errorhandler(ArtifactMissing)
    def missing(err: ArtifactMissing):
        return jsonify({"error": str(err), "status": 503}), 503

    @app.errorhandler(HTTPException)
    def http_error(err: HTTPException):
        message = "Ressource introuvable." if err.code == 404 else err.description
        return jsonify({"error": message, "status": err.code}), err.code

    @app.errorhandler(Exception)
    def unexpected(err: Exception):
        app.logger.exception(err)
        return jsonify({"error": "Erreur interne du serveur.", "status": 500}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), debug=False)
