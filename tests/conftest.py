import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import CLEAN_FILE, METRICS_DIR  # noqa: E402


@pytest.fixture(scope="session")
def clean_series() -> pd.Series:
    if not CLEAN_FILE.exists():
        pytest.skip("Jeu de données prétraité absent : lancez make download preprocess")
    from backend.forecasting.preprocessing import load_clean_series
    return load_clean_series(CLEAN_FILE)["load_mw"]


@pytest.fixture(scope="session")
def client():
    from backend.app import create_app
    return create_app().test_client()


@pytest.fixture(scope="session")
def require_artifacts():
    if not (METRICS_DIR / "comparison.json").exists():
        pytest.skip("Artefacts d'évaluation absents : lancez make train evaluate")


def hourly(values, start="2020-01-01"):
    """Small hand-written series for unit tests of deterministic properties."""
    idx = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)
