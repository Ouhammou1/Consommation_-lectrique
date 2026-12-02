"""Reproducible, leakage-aware preprocessing of the hourly load series."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.config import LOCAL_TZ, SPLIT_RATIOS

# Data-error rules (documented in docs/methodology.md). High values are NEVER removed
# because they are high: only physically implausible values, frozen sensors and
# isolated one-hour spikes that immediately revert are treated as errors.
MIN_PLAUSIBLE_RATIO = 0.35     # value < 35 % of the median load -> implausible
FLATLINE_HOURS = 6             # identical value repeated >= 6 h -> frozen sensor
SPIKE_ROBUST_Z = 12.0          # isolated spike threshold (robust z-score)
SPIKE_MIN_RELATIVE = 0.15      # ... and at least 15 % away from its neighbours


@dataclass
class PreprocessingReport:
    operations: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def log(self, message: str) -> None:
        self.operations.append(message)


def load_raw_demand(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"timestamp", "load_mw"}.issubset(df.columns):
        raise ValueError("Colonnes 'timestamp' et 'load_mw' requises")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["load_mw"] = pd.to_numeric(df["load_mw"], errors="coerce")
    return df


def regularize_index(df: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
    """Sort, deduplicate and reindex onto a complete hourly UTC grid."""
    n0 = len(df)
    df = df.sort_values("timestamp", kind="stable")
    dup_mask = df["timestamp"].duplicated(keep=False)
    n_dup = int(df["timestamp"].duplicated().sum())
    if n_dup:
        # Average duplicated readings (no preference for one source row).
        df = df.groupby("timestamp", as_index=False)["load_mw"].mean()
    report.log(f"Tri chronologique de {n0} lignes ; {n_dup} horodatage(s) dupliqué(s) "
               f"({int(dup_mask.sum())} lignes concernées) fusionné(s) par moyenne.")

    deltas = df["timestamp"].diff().dropna()
    irregular = deltas[deltas != pd.Timedelta(hours=1)]
    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h", tz="UTC")
    series = df.set_index("timestamp")["load_mw"].reindex(full_index)
    n_inserted = len(full_index) - len(df)
    report.log(f"Validation de la fréquence horaire : {len(irregular)} intervalle(s) irrégulier(s) ; "
               f"{n_inserted} horodatage(s) manquant(s) inséré(s) dans la grille UTC complète.")
    report.stats.update(n_raw_rows=n0, n_duplicates=n_dup, n_irregular_intervals=int(len(irregular)),
                        n_missing_timestamps=int(n_inserted))
    out = series.rename("load_mw").to_frame()
    out.index.name = "timestamp"
    return out


def detect_data_errors(y: pd.Series, reference_end: int) -> pd.Series:
    """Return a boolean mask of observations considered as measurement errors.

    Thresholds (median level, robust scale) are computed on the training part only
    (positions < reference_end). Spikes are flagged only if they revert immediately,
    so genuine sustained demand peaks are kept.
    """
    ref = y.iloc[:reference_end].dropna()
    median_level = float(ref.median())
    implausible = y < MIN_PLAUSIBLE_RATIO * median_level

    run_id = (y != y.shift()).cumsum()
    run_len = y.groupby(run_id).transform("size")
    flatline = (run_len >= FLATLINE_HOURS) & y.notna()

    neighbours = pd.concat([y.shift(1), y.shift(-1)], axis=1)
    dev_prev = y - y.shift(1)
    dev_next = y - y.shift(-1)
    local_dev = (y - neighbours.mean(axis=1)).abs()
    ref_dev = local_dev.iloc[:reference_end].dropna()
    mad = float(np.median(np.abs(ref_dev - np.median(ref_dev)))) or 1.0
    robust_z = local_dev / (1.4826 * mad)
    reverting = np.sign(dev_prev) == np.sign(dev_next)  # up-then-down or down-then-up
    spike = (robust_z > SPIKE_ROBUST_Z) & reverting & (local_dev > SPIKE_MIN_RELATIVE * neighbours.mean(axis=1))
    return (implausible | flatline | spike).fillna(False)


def causal_impute(y: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Fill gaps using past information only (same hour one week earlier, else last value)."""
    missing = y.isna()
    filled = y.copy()
    for pos in np.flatnonzero(missing.to_numpy()):
        if pos >= 168 and not np.isnan(filled.iat[pos - 168]):
            filled.iat[pos] = filled.iat[pos - 168]
        elif pos >= 1:
            filled.iat[pos] = filled.iat[pos - 1]
    return filled, missing


def split_bounds(n: int, ratios=SPLIT_RATIOS) -> tuple[int, int]:
    """Chronological split: returns (train_end, val_end) as exclusive positions."""
    train_end = int(round(n * ratios[0]))
    val_end = int(round(n * (ratios[0] + ratios[1])))
    return train_end, val_end


def add_local_calendar(df: pd.DataFrame) -> pd.DataFrame:
    local = df.index.tz_convert(LOCAL_TZ)
    df = df.copy()
    df["local_time"] = local.strftime("%Y-%m-%d %H:%M:%S%z")
    return df


def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
    report = PreprocessingReport()
    df = regularize_index(raw, report)

    # Trim leading/trailing gaps (no information to impute from at the start).
    valid = df["load_mw"].notna()
    df = df.loc[valid.idxmax(): valid[::-1].idxmax()]
    n = len(df)
    train_end, _ = split_bounds(n)
    n_missing = int(df["load_mw"].isna().sum())
    report.log(f"{n_missing} valeur(s) manquante(s) détectée(s) après alignement horaire.")

    errors = detect_data_errors(df["load_mw"], train_end)
    n_err = int(errors.sum())
    df.loc[errors, "load_mw"] = np.nan
    report.log(f"{n_err} observation(s) identifiée(s) comme erreur de mesure (valeur implausible, "
               f"capteur figé >= {FLATLINE_HOURS} h ou pic isolé réversible) et remplacée(s). "
               "Les pics de demande réels (élevés mais cohérents avec leurs voisins) sont conservés.")

    filled, imputed = causal_impute(df["load_mw"])
    df["load_mw"] = filled
    df["is_imputed"] = imputed.astype(int)
    report.log(f"{int(imputed.sum())} valeur(s) imputée(s) de manière causale (même heure la semaine "
               "précédente, sinon dernière valeur connue). Ces instants sont exclus du calcul des métriques.")
    report.stats.update(n_missing_values=n_missing, n_data_errors=n_err, n_imputed=int(imputed.sum()))
    return add_local_calendar(df), report


def quality_report(clean: pd.DataFrame, raw: pd.DataFrame, report: PreprocessingReport) -> dict:
    y = clean["load_mw"]
    n = len(clean)
    train_end, val_end = split_bounds(n)
    idx = clean.index
    q1, q3 = y.quantile([0.25, 0.75])
    iqr = q3 - q1
    high = y > q3 + 1.5 * iqr
    low = y < q1 - 1.5 * iqr

    def seg(a, b):
        return {"start": idx[a].isoformat(), "end": idx[b - 1].isoformat(), "n_obs": int(b - a)}

    return {
        "n_observations": int(n),
        "start": idx[0].isoformat(),
        "end": idx[-1].isoformat(),
        "frequency": "1h",
        "unit": "MW",
        "raw_missing_values": int(raw["load_mw"].isna().sum()),
        **report.stats,
        "extreme_values_iqr": {
            "rule": "Q1 - 1,5·IQR / Q3 + 1,5·IQR (diagnostic uniquement, rien n'est supprimé)",
            "n_high": int(high.sum()),
            "n_low": int(low.sum()),
        },
        "descriptive_statistics": {
            "mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()),
            "q25": float(q1), "median": float(y.median()), "q75": float(q3), "max": float(y.max()),
            "min_timestamp": y.idxmin().isoformat(), "max_timestamp": y.idxmax().isoformat(),
        },
        "splits": {"train": seg(0, train_end), "validation": seg(train_end, val_end), "test": seg(val_end, n)},
        "operations": report.operations,
    }


def load_clean_series(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")
    df.index.freq = "h"
    return df
