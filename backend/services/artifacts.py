"""Read-only access to precomputed artifacts, cached in memory and reloaded when files change."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import (ANALYSIS_DIR, CLEAN_FILE, FORECASTS_DIR, METADATA_FILE, METRICS_DIR, ROOT_DIR)


class ArtifactMissing(Exception):
    def __init__(self, path: Path, hint: str):
        rel = path.relative_to(ROOT_DIR) if path.is_relative_to(ROOT_DIR) else path
        super().__init__(f"Artefact manquant : {rel}. {hint}")


_cache: dict[tuple[str, str], tuple[float, object]] = {}
_lock = threading.Lock()

HINTS = {
    "data": "Lancez `make download` puis `make preprocess`.",
    "analysis": "Lancez `make analyze` (ou `python scripts/run_pipeline.py`).",
    "models": "Lancez `make train` puis `make evaluate`.",
}


def _cached(path: Path, kind: str, loader, hint: str):
    if not path.exists():
        raise ArtifactMissing(path, HINTS[hint])
    mtime = path.stat().st_mtime
    key = (str(path), kind)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == mtime:
            return hit[1]
    value = loader(path)
    with _lock:
        _cache[key] = (mtime, value)
    return value


def load_json(path: Path, hint: str):
    return _cached(path, "json", lambda p: json.loads(p.read_text(encoding="utf-8")), hint)


def metadata() -> dict:
    return load_json(METADATA_FILE, "data")


def analysis(name: str) -> dict:
    return load_json(ANALYSIS_DIR / f"{name}.json", "analysis")


def metrics(name: str) -> dict:
    return load_json(METRICS_DIR / f"{name}.json", "models")


def diagnostics(model_id: str) -> dict:
    return load_json(METRICS_DIR / "diagnostics" / f"{model_id}.json", "models")


def final_forecast() -> dict:
    return load_json(FORECASTS_DIR / "final_forecast.json", "models")


def clean_series() -> pd.Series:
    def load(p):
        df = pd.read_csv(p, usecols=["timestamp", "load_mw"])
        idx = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True))
        return pd.Series(df["load_mw"].to_numpy(dtype=float), index=idx, name="load_mw")
    return _cached(CLEAN_FILE, "series", load, "data")


def test_backtests() -> pd.DataFrame:
    def load(p):
        df = pd.read_csv(p, parse_dates=["origin", "timestamp"])
        return df[df["phase"] == "test"].reset_index(drop=True)
    return _cached(FORECASTS_DIR / "backtests.csv.gz", "test", load, "models")


def backtest_matrices(model_id: str) -> dict:
    """(n_origins, horizon) matrices of the test backtest for one model."""
    df = test_backtests()
    sub = df[df["model"] == model_id].sort_values(["origin", "step"])
    if sub.empty:
        raise KeyError(model_id)
    n_steps = int(sub["step"].max())
    shape = (sub["origin"].nunique(), n_steps)
    return {"origins": list(pd.DatetimeIndex(sub["origin"].unique())),
            "actual": sub["actual"].to_numpy().reshape(shape),
            "forecast": sub["forecast"].to_numpy().reshape(shape),
            "native_lower": sub["native_lower"].to_numpy().reshape(shape),
            "native_upper": sub["native_upper"].to_numpy().reshape(shape),
            "timestamps": sub["timestamp"].to_numpy().reshape(shape)}


def to_list(values, nd: int = 1) -> list:
    arr = np.asarray(values, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]
