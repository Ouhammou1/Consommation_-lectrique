"""Input validation helpers for the REST API."""
from __future__ import annotations

import pandas as pd

from backend.config import HORIZONS, MODEL_IDS


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def parse_model(value: str | None, allow_all: bool = False, default: str | None = None) -> str:
    if value is None or value == "":
        if default is None:
            raise ApiError("Paramètre 'model' requis.")
        return default
    if allow_all and value == "all":
        return value
    if value not in MODEL_IDS:
        allowed = ", ".join(MODEL_IDS + (("all",) if allow_all else ()))
        raise ApiError(f"Modèle inconnu '{value}'. Valeurs possibles : {allowed}.")
    return value


def parse_horizon(value: str | None, default: int = 24) -> int:
    if value is None or value == "":
        return default
    try:
        h = int(value)
    except ValueError:
        raise ApiError("Le paramètre 'horizon' doit être un entier (24, 48 ou 168).") from None
    if h not in HORIZONS:
        raise ApiError(f"Horizon {h} non supporté. Valeurs possibles : 24, 48, 168.")
    return h


def parse_date(value: str | None, name: str) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise ApiError(f"Date invalide pour '{name}' : '{value}' (format attendu AAAA-MM-JJ).") from None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def parse_float(value: str | None, name: str, lo: float, hi: float) -> float | None:
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except ValueError:
        raise ApiError(f"Le paramètre '{name}' doit être numérique.") from None
    if not lo <= x <= hi:
        raise ApiError(f"Le paramètre '{name}' doit être compris entre {lo:g} et {hi:g}.")
    return x


def parse_int(value: str | None, name: str, lo: int, hi: int, default: int) -> int:
    if value is None or value == "":
        return default
    try:
        x = int(value)
    except ValueError:
        raise ApiError(f"Le paramètre '{name}' doit être un entier.") from None
    if not lo <= x <= hi:
        raise ApiError(f"Le paramètre '{name}' doit être compris entre {lo} et {hi}.")
    return x
