"""Contract test between the React client and the Flask API.

Every endpoint called by frontend/src/services/api.ts must be served by the backend with
real (non-placeholder) artifacts, and pages must obtain data only through that client."""
import re
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "src"


def client_paths() -> list[str]:
    source = (FRONTEND / "services" / "api.ts").read_text(encoding="utf-8")
    paths = re.findall(r'getJson<\w+>\(\s*[`"]([^`"]+)[`"]', source)
    paths += re.findall(r'buildUrl\("([^"]+)"', source)
    return sorted({p.replace("${model}", "sarima") for p in paths})


def test_client_declares_all_required_endpoints():
    paths = client_paths()
    for required in ["/health", "/dataset/info", "/dataset/quality", "/consumption/history", "/analysis/seasonality",
                     "/analysis/stationarity", "/analysis/decomposition", "/analysis/acf-pacf", "/models",
                     "/models/comparison", "/models/sarima/diagnostics", "/forecast", "/peaks", "/export/forecast"]:
        assert required in paths


@pytest.mark.parametrize("path", client_paths())
def test_backend_serves_every_client_endpoint(client, require_artifacts, path):
    r = client.get(f"/api{path}")
    assert r.status_code == 200, f"{path}: {r.get_data(as_text=True)[:200]}"


def test_pages_use_the_api_client_only():
    for page in (FRONTEND / "pages").glob("*.tsx"):
        src = page.read_text(encoding="utf-8")
        assert "fetch(" not in src, f"{page.name} appelle fetch directement"
        assert "api." in src, f"{page.name} n'utilise pas le client API"
        assert not re.search(r"Math\.random|placeholder|lorem", src, re.I), f"{page.name} contient des données factices"


def test_metrics_shown_come_from_execution(client, require_artifacts):
    comp = client.get("/api/models/comparison").get_json()
    for model, phases in comp["metrics"].items():
        for phase, horizons in phases.items():
            for h, m in horizons.items():
                assert m["n"] > 0 and m["mae"] > 0, (model, phase, h)
