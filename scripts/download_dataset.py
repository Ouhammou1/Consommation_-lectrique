"""Download the Open Power System Data hourly time series and extract German load.

Real data only: if the download fails, the script exits with an error. No synthetic
replacement data is ever generated.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import _bootstrap  # noqa: F401
import pandas as pd
import requests

from backend.config import (
    DATASET_DIR,
    DATASET_URL,
    METADATA_FILE,
    PROCESSED_FILE,
    RAW_DIR,
    RAW_FILE,
    SOURCE_COLUMNS,
    PROCESSED_DIR,
)

MIN_EXPECTED_ROWS = 40_000  # the 2020-10-06 release covers ~2015-2020 hourly


def raw_file_is_valid() -> bool:
    if not RAW_FILE.exists() or RAW_FILE.stat().st_size < 1_000_000:
        return False
    try:
        header = pd.read_csv(RAW_FILE, nrows=0).columns
    except Exception:
        return False
    return all(c in header for c in SOURCE_COLUMNS)


def download_raw() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RAW_FILE.with_suffix(".csv.part")
    print(f"Téléchargement : {DATASET_URL}")
    try:
        with requests.get(DATASET_URL, stream=True, timeout=(15, 120)) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Réponse HTTP {resp.status_code} pour {DATASET_URL}")
            total = int(resp.headers.get("content-length", 0))
            done = 0
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} Mo", end="", flush=True)
            print()
            if total and done != total:
                raise RuntimeError(f"Téléchargement incomplet ({done} / {total} octets)")
    except requests.RequestException as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Erreur réseau lors du téléchargement : {exc}") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(RAW_FILE)
    if not raw_file_is_valid():
        raise RuntimeError("Le fichier téléchargé ne contient pas les colonnes attendues.")


def extract_demand() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, usecols=list(SOURCE_COLUMNS), dtype={"DE_load_actual_entsoe_transparency": "float64"})
    df = df.rename(columns=SOURCE_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # The release covers several countries with different spans: keep the German span.
    valid = df["load_mw"].notna()
    df = df.loc[valid.idxmax(): valid[::-1].idxmax()].reset_index(drop=True)
    if len(df) < MIN_EXPECTED_ROWS:
        raise RuntimeError(f"Trop peu d'observations ({len(df)}) : fichier source suspect.")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(PROCESSED_FILE, index=False)
    return df


def write_metadata(df: pd.DataFrame) -> None:
    meta = {
        "title": "Open Power System Data - Time series (version 2020-10-06)",
        "source_page": "https://data.open-power-system-data.org/time_series/",
        "download_url": DATASET_URL,
        "doi": "10.25832/time_series/2020-10-06",
        "license": "Open Database License (ODbL) v1.0 pour la compilation ; "
                   "les données ENTSO-E Transparency sont soumises aux conditions de l'ENTSO-E.",
        "original_source": "ENTSO-E Transparency Platform (Actual Total Load, Germany)",
        "series": "DE_load_actual_entsoe_transparency",
        "renamed_columns": SOURCE_COLUMNS,
        "unit": "MW (puissance moyenne horaire)",
        "frequency": "1 heure",
        "timezone": "UTC (heure locale dérivée : Europe/Berlin)",
        "start_utc": df["timestamp"].min().isoformat(),
        "end_utc": df["timestamp"].max().isoformat(),
        "n_rows": int(len(df)),
        "n_missing_load": int(df["load_mw"].isna().sum()),
        "raw_file": str(RAW_FILE.relative_to(DATASET_DIR.parent)),
        "raw_file_bytes": RAW_FILE.stat().st_size,
        "processed_file": str(PROCESSED_FILE.relative_to(DATASET_DIR.parent)),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    METADATA_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    try:
        if raw_file_is_valid():
            print(f"Fichier brut déjà présent et valide : {RAW_FILE} (téléchargement ignoré)")
        else:
            download_raw()
        df = extract_demand()
        write_metadata(df)
    except Exception as exc:  # explicit failure, never synthetic data
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    print(f"Série extraite : {len(df)} lignes, {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Valeurs manquantes : {int(df['load_mw'].isna().sum())}")
    print(f"Fichier traité : {PROCESSED_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
