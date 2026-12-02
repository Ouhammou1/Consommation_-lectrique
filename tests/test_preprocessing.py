import numpy as np
import pandas as pd

from backend.forecasting.preprocessing import (PreprocessingReport, causal_impute, detect_data_errors, preprocess,
                                                quality_report, regularize_index, split_bounds)
from conftest import hourly


def test_regularize_sorts_deduplicates_and_fills_grid():
    ts = pd.to_datetime(["2020-01-01 02:00", "2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 04:00"], utc=True)
    df = pd.DataFrame({"timestamp": ts, "load_mw": [3.0, 1.0, 3.0, 5.0]})
    rep = PreprocessingReport()
    out = regularize_index(df, rep)
    assert list(out.index.hour) == [0, 1, 2, 3, 4]
    assert out.index.is_monotonic_increasing
    assert out["load_mw"].iloc[0] == 2.0  # duplicates averaged
    assert out["load_mw"].isna().sum() == 2  # 01:00 and 03:00 inserted as missing
    assert rep.stats["n_duplicates"] == 1 and rep.stats["n_missing_timestamps"] == 2


def test_causal_imputation_uses_only_past_values():
    values = np.arange(400, dtype=float)
    values[300] = np.nan
    values[5] = np.nan
    y = hourly(values)
    filled, mask = causal_impute(y)
    assert filled.iloc[300] == values[300 - 168]  # same hour one week earlier
    assert filled.iloc[5] == values[4]            # last known value (no week of history)
    assert mask.sum() == 2


def test_genuine_peaks_are_kept_but_isolated_spikes_flagged():
    rng = np.random.default_rng(0)
    base = 50_000 + 8_000 * np.sin(np.arange(2000) * 2 * np.pi / 24) + rng.normal(0, 300, 2000)
    base[1000:1006] += 15_000      # sustained high-demand episode -> real peak
    base[1500] += 30_000           # one-hour spike that reverts -> error
    base[1700] = 100               # implausible value
    flags = detect_data_errors(hourly(base), reference_end=1400)
    assert not flags.iloc[1000:1006].any()
    assert flags.iloc[1500] and flags.iloc[1700]


def test_split_is_chronological_70_15_15():
    tr, va = split_bounds(1000)
    assert (tr, va) == (700, 850)


def test_real_dataset_quality(clean_series):
    df = pd.DataFrame({"timestamp": clean_series.index, "load_mw": clean_series.to_numpy()})
    clean, rep = preprocess(df)
    q = quality_report(clean, df, rep)
    assert q["n_observations"] == len(clean_series)
    assert clean.index.is_monotonic_increasing and clean.index.is_unique
    assert (clean.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    s = q["splits"]
    assert s["train"]["end"] < s["validation"]["start"] < s["validation"]["end"] < s["test"]["start"]
    # local time is derived with DST: summer timestamps are UTC+2
    summer = clean.loc["2019-07-01 12:00:00+00:00", "local_time"]
    assert summer.endswith("+0200")
