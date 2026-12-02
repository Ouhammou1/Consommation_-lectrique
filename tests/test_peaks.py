import numpy as np

from backend.forecasting.peaks import alert_level, evaluate_peaks, forecast_peak_summary, peak_threshold
from conftest import hourly


def test_threshold_is_training_percentile():
    y = hourly(np.arange(1, 101, dtype=float))
    assert np.isclose(peak_threshold(y, 95), np.percentile(np.arange(1, 101), 95))


def test_peak_detection_counts():
    actual = np.full((2, 168), 50.0)
    forecast = np.full((2, 168), 50.0)
    actual[0, 10:13] = 100      # 3 observed peak hours
    forecast[0, 11:13] = 100    # 2 hits
    forecast[1, 30] = 100       # 1 false alert
    ev = evaluate_peaks(actual, forecast, threshold=90)["168"]
    assert (ev["true_positives"], ev["false_alerts"], ev["missed_peaks"]) == (2, 1, 1)
    assert np.isclose(ev["precision"], 2 / 3) and np.isclose(ev["recall"], 2 / 3)
    assert ev["windows_with_observed_peak"] == 1 and ev["windows_correctly_flagged"] == 1
    assert ev["peak_timing_mae_hours"] == (abs(11 - 10) + abs(30 - 0)) / 2
    no_peak = evaluate_peaks(np.zeros((1, 168)), np.zeros((1, 168)), 1)["24"]
    assert no_peak["precision"] is None and no_peak["recall"] is None


def test_alert_levels_and_periods():
    thr = 100.0
    assert alert_level(np.array([50.0, 60.0]), thr)["level"] == "normal"
    assert alert_level(np.array([50.0, 98.0]), thr)["level"] == "vigilance"
    assert alert_level(np.array([50.0, 60.0]), thr, upper=np.array([80.0, 101.0]))["level"] == "vigilance"
    assert alert_level(np.array([50.0, 120.0]), thr)["level"] == "alerte"
    ts = [f"t{i}" for i in range(6)]
    s = forecast_peak_summary(ts, np.array([1, 120, 130, 1, 110, 1.0]), thr)
    assert s["n_peak_hours"] == 3 and s["max_timestamp"] == "t2"
    assert [(p["start"], p["end"]) for p in s["peak_periods"]] == [("t1", "t2"), ("t4", "t4")]
