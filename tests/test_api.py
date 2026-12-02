import pytest

from backend.config import MODEL_IDS

ENDPOINTS = [
    "/api/health", "/api/dataset/info", "/api/dataset/quality", "/api/consumption/history",
    "/api/analysis/seasonality", "/api/analysis/stationarity", "/api/analysis/decomposition", "/api/analysis/acf-pacf",
    "/api/models", "/api/models/comparison", "/api/models/xgboost/diagnostics", "/api/models/backtest",
    "/api/forecast", "/api/peaks", "/api/export/forecast",
]


@pytest.mark.parametrize("url", ENDPOINTS)
def test_endpoints_return_200(client, require_artifacts, url):
    r = client.get(url)
    assert r.status_code == 200, r.get_data(as_text=True)


@pytest.mark.parametrize("url,status", [
    ("/api/forecast?horizon=12", 400),
    ("/api/forecast?model=unknown", 400),
    ("/api/consumption/history?start=pas-une-date", 400),
    ("/api/consumption/history?start=2020-02-01&end=2020-01-01", 400),
    ("/api/consumption/history?start=2030-01-01", 404),
    ("/api/peaks?percentile=10", 400),
    ("/api/peaks?percentile=90&threshold=60000", 400),
    ("/api/models/unknown/diagnostics", 404),
    ("/api/models/backtest?origin=2000-01-01", 404),
    ("/api/does-not-exist", 404),
])
def test_invalid_inputs_return_json_errors(client, require_artifacts, url, status):
    r = client.get(url)
    assert r.status_code == status
    assert "error" in r.get_json()


def test_forecast_starts_after_last_observation(client, require_artifacts):
    info = client.get("/api/dataset/info").get_json()
    for h in (24, 48, 168):
        f = client.get(f"/api/forecast?model=all&horizon={h}").get_json()
        assert f["last_observation"] == info["summary"]["end"]
        assert len(f["forecasts"]) == len(MODEL_IDS)
        for block in f["forecasts"]:
            assert len(block["timestamps"]) == len(block["forecast"]) == h
            assert block["timestamps"][0] > f["last_observation"]
            # Empirical intervals are shifted by the validation bias, so only lower <= upper is guaranteed.
            assert all(lo <= hi for lo, hi in zip(block["lower"], block["upper"]))


def test_history_filter(client, require_artifacts):
    r = client.get("/api/consumption/history?start=2020-09-01&end=2020-09-02").get_json()
    assert r["resolution"] == "hourly" and len(r["values"]) == 48


def test_export_csv(client, require_artifacts):
    r = client.get("/api/export/forecast?model=sarima&horizon=48")
    assert r.mimetype == "text/csv"
    lines = r.get_data(as_text=True).strip().splitlines()
    assert lines[0].startswith("model,timestamp_utc") and len(lines) == 49


def test_peaks_threshold_configurable(client, require_artifacts):
    default = client.get("/api/peaks").get_json()
    custom = client.get("/api/peaks?threshold=60000").get_json()
    assert default["percentile"] == 95 and custom["threshold_mw"] == 60000
    assert set(custom["historical_evaluation"]["by_model"]) == set(MODEL_IDS)


def test_missing_artifacts_return_503(client, monkeypatch, tmp_path):
    from backend.services import artifacts
    monkeypatch.setattr(artifacts, "METRICS_DIR", tmp_path)
    r = client.get("/api/models/comparison")
    assert r.status_code == 503 and "make train" in r.get_json()["error"]
