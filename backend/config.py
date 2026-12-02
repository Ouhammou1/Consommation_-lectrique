"""Central configuration: paths, constants and execution modes."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
RAW_FILE = RAW_DIR / "time_series_60min_singleindex.csv"
PROCESSED_FILE = PROCESSED_DIR / "electricity_demand.csv"
CLEAN_FILE = PROCESSED_DIR / "electricity_demand_clean.csv"
METADATA_FILE = DATASET_DIR / "metadata.json"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FORECASTS_DIR = ARTIFACTS_DIR / "forecasts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
ANALYSIS_DIR = ARTIFACTS_DIR / "analysis"

DATASET_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
SOURCE_COLUMNS = {
    "utc_timestamp": "timestamp",
    "DE_load_actual_entsoe_transparency": "load_mw",
}

LOCAL_TZ = "Europe/Berlin"
FREQ = "h"
HORIZONS = (24, 48, 168)
MAX_HORIZON = max(HORIZONS)
SPLIT_RATIOS = (0.70, 0.15, 0.15)
PEAK_PERCENTILE = 95.0
INTERVAL_LEVEL = 0.90
RANDOM_STATE = 42

MODEL_IDS = (
    "naive",
    "seasonal_naive_24",
    "seasonal_naive_168",
    "holt_winters",
    "sarima",
    "random_forest",
    "xgboost",
)

MODEL_LABELS = {
    "naive": "Naïf (dernière valeur)",
    "seasonal_naive_24": "Naïf saisonnier (24 h)",
    "seasonal_naive_168": "Naïf saisonnier (168 h)",
    "holt_winters": "Holt-Winters",
    "sarima": "SARIMA",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

# Execution modes. "train_window_hours" is the common training window applied to
# every model in the primary comparison (SARIMA is the binding constraint).
MODES = {
    "quick": {
        "train_window_hours": 24 * 90,
        "n_origins": 12,
        "sarima_candidates": "small",
        "sarima_maxiter": 50,
        "sarima_top_k": 2,
        "xgb_grid": "small",
        "rf_n_estimators": 100,
        "cv_splits": 3,
    },
    "full": {
        "train_window_hours": 24 * 365,
        "n_origins": 40,
        "sarima_candidates": "full",
        "sarima_maxiter": 100,
        "sarima_top_k": 3,
        "xgb_grid": "full",
        "rf_n_estimators": 300,
        "cv_splits": 4,
    },
}


def get_mode() -> str:
    mode = os.environ.get("FORECAST_MODE", "quick")
    if mode not in MODES:
        raise ValueError(f"Unknown FORECAST_MODE '{mode}' (expected one of {list(MODES)})")
    return mode


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, METRICS_DIR, FORECASTS_DIR, FIGURES_DIR, ANALYSIS_DIR):
        d.mkdir(parents=True, exist_ok=True)
