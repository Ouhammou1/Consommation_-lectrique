"""Compute and cache the exploratory analysis results (JSON) and report figures (PNG)."""
from __future__ import annotations

import json
import sys
import time

import _bootstrap  # noqa: F401

from backend.config import ANALYSIS_DIR, CLEAN_FILE, ensure_dirs
from backend.forecasting import analysis
from backend.forecasting.preprocessing import load_clean_series, split_bounds


def dump(name: str, payload: dict) -> None:
    (ANALYSIS_DIR / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ensure_dirs()
    if not CLEAN_FILE.exists():
        print("ERREUR : lancez d'abord scripts/preprocess.py", file=sys.stderr)
        return 1
    df = load_clean_series(CLEAN_FILE)
    y = df["load_mw"]
    train_end, _ = split_bounds(len(y))
    y_train = y.iloc[:train_end]
    steps = {
        "seasonality": lambda: analysis.seasonality(y),
        "decomposition": lambda: analysis.decomposition(y_train),
        "stationarity": lambda: analysis.stationarity(y_train),
        "acf_pacf": lambda: analysis.acf_pacf(y_train),
    }
    for name, fn in steps.items():
        t0 = time.time()
        dump(name, fn())
        print(f" - {name}: {time.time() - t0:.1f} s")
    from backend.services.figures import exploration_figures
    exploration_figures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
