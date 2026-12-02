"""Clean the German load series and write the data quality report."""
from __future__ import annotations

import json
import sys

import _bootstrap  # noqa: F401

from backend.config import ANALYSIS_DIR, CLEAN_FILE, PROCESSED_FILE, ensure_dirs
from backend.forecasting.preprocessing import load_raw_demand, preprocess, quality_report


def main() -> int:
    ensure_dirs()
    if not PROCESSED_FILE.exists():
        print("ERREUR : lancez d'abord scripts/download_dataset.py", file=sys.stderr)
        return 1
    raw = load_raw_demand(PROCESSED_FILE)
    clean, report = preprocess(raw)
    out = clean.reset_index()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(CLEAN_FILE, index=False)
    quality = quality_report(clean, raw, report)
    (ANALYSIS_DIR / "quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    for op in report.operations:
        print(" -", op)
    s = quality["splits"]
    for k in ("train", "validation", "test"):
        print(f"   {k:<10} {s[k]['start']} -> {s[k]['end']} ({s[k]['n_obs']} h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
