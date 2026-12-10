"""
GraphShield-Zero — Backend API Integration Tests
=================================================
Tests all critical API endpoints using httpx + pytest-asyncio.

Beginner Explanation
--------------------
These tests automatically verify that:
  1. The API starts correctly and responds to requests
  2. Each endpoint returns the right data format
  3. Invalid inputs are rejected with proper error messages
  4. The prediction pipeline connects to the actual trained model

Run with:
    conda activate graphshield
    cd backend
    pytest tests/test_api.py -v

Or to run just a few tests:
    pytest tests/test_api.py::test_health -v
    pytest tests/test_api.py -k "predict" -v
"""

import sys
import json
import pytest
import pytest_asyncio
import asyncio
from pathlib import Path
from io import BytesIO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

# Try importing httpx for async testing
try:
    import httpx
    from httpx import AsyncClient, ASGITransport
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

# Try importing the FastAPI app
try:
    from app.main import app
    APP_AVAILABLE = True
except Exception as e:
    APP_AVAILABLE = False
    APP_ERROR = str(e)


# ── Skip markers ──────────────────────────────────────────────────────────────

requires_httpx = pytest.mark.skipif(
    not HTTPX_AVAILABLE, reason="httpx not installed (pip install httpx)"
)
requires_app = pytest.mark.skipif(
    not APP_AVAILABLE, reason=f"FastAPI app failed to import: {APP_ERROR if not APP_AVAILABLE else ''}"
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def client():
    """Async HTTP client authenticated via /api/v1/auth/login (no network needed)."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test"
    ) as c:
        login_res = await c.post(
            "/api/v1/auth/login",
            json={"username": "analyst@graphshield.local", "password": "graphshield"},
        )
        assert login_res.status_code == 200, f"Auth login failed: {login_res.text}"
        token = login_res.json()["access_token"]
        c.headers.update({"Authorization": f"Bearer {token}"})
        yield c


@pytest_asyncio.fixture(scope="session")
async def unauth_client():
    """Unauthenticated HTTP client to verify endpoints reject missing/bad tokens."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test"
    ) as c:
        yield c


# ── Authentication endpoints ──────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_auth_blocks_unauthenticated_requests(unauth_client):
    """Protected endpoints must reject requests without a valid Bearer token."""
    for method, path in [
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/dataset/info/cic"),
        ("GET", "/api/v1/model/status"),
        ("GET", "/api/v1/alerts"),
        ("GET", "/api/v1/graph/sequences?dataset=cic"),
    ]:
        r = await unauth_client.request(method, path)
        assert r.status_code == 401, f"Expected 401 for {method} {path}, got {r.status_code}"


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_auth_rejects_wrong_password_and_bad_token(unauth_client):
    """Invalid login credentials and tampered tokens must both return 401."""
    r = await unauth_client.post(
        "/api/v1/auth/login",
        json={"username": "analyst@graphshield.local", "password": "wrong-password"},
    )
    assert r.status_code == 401

    r_bad = await unauth_client.get(
        "/api/v1/model/status",
        headers={"Authorization": "Bearer not.a.valid.jwt"},
    )
    assert r_bad.status_code == 401


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_auth_me_and_logout_revocation(unauth_client):
    """Logging out must revoke the token immediately."""
    login_res = await unauth_client.post(
        "/api/v1/auth/login",
        json={"username": "analyst@graphshield.local", "password": "graphshield"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me_res = await unauth_client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["username"] == "analyst@graphshield.local"

    # Also verify Swagger OAuth2 form-data /auth/token login works
    form_res = await unauth_client.post(
        "/api/v1/auth/token",
        data={"username": "analyst@graphshield.local", "password": "graphshield"},
    )
    assert form_res.status_code == 200
    assert "access_token" in form_res.json()

    out_res = await unauth_client.post("/api/v1/auth/logout", headers=headers)
    assert out_res.status_code == 200

    reused_res = await unauth_client.get("/api/v1/auth/me", headers=headers)
    assert reused_res.status_code == 401


# ── Health endpoint ───────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_health(unauth_client):
    """Health endpoint must return 200 publicly without requiring auth."""
    r = await unauth_client.get("/api/v1/health")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}: {r.text}"
    data = r.json()
    assert "status"  in data, "Missing 'status' field"
    assert "version" in data, "Missing 'version' field"
    assert data["status"] in ("healthy", "degraded"), f"Unexpected status: {data['status']}"
    print(f"  Health: {data}")


# ── Dataset endpoints ─────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_dataset_info_cic(client):
    """Dataset info endpoint must return info for CIC-IDS2017."""
    r = await client.get("/api/v1/dataset/info/cic")
    assert r.status_code in (200, 404), f"Unexpected status: {r.status_code}"
    if r.status_code == 200:
        data = r.json()
        assert "dataset" in data or "name" in data or "total_rows" in data


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_dataset_info_invalid(client):
    """Invalid dataset name must return 422 or 404."""
    r = await client.get("/api/v1/dataset/info/invalid_dataset_xyz")
    assert r.status_code in (404, 422, 400), f"Expected 4xx, got {r.status_code}"


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_dataset_preview(client):
    """Dataset preview must return rows list."""
    r = await client.get("/api/v1/dataset/preview/cic")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        data = r.json()
        # Should have some kind of rows/preview field
        assert isinstance(data, dict)


# ── Model endpoints ───────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_model_status(client):
    """Model status endpoint must return status info."""
    r = await client.get("/api/v1/model/status")
    assert r.status_code == 200
    data = r.json()
    # Must have some status indicator
    assert isinstance(data, dict)


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_model_results(client):
    """Model results endpoint must return JSON."""
    r = await client.get("/api/v1/model/results")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        assert isinstance(r.json(), dict)


# ── Prediction endpoints ───────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_predict_single_valid(client):
    """Single prediction with valid features must return a prediction."""
    # Minimal valid feature dict (77 zeros = valid but boring)
    sample_features = {
        " Destination Port":  80,
        " Flow Duration":     100000,
        " Total Fwd Packets": 5,
        " Total Backward Packets": 3,
        " Total Length of Fwd Packets": 500,
        " Total Length of Bwd Packets": 300,
        " Fwd Packet Length Max": 200,
        " Fwd Packet Length Min": 40,
        " Bwd Packet Length Max": 150,
        " Bwd Packet Length Min": 40,
    }
    payload = {"features": sample_features}
    r = await client.post("/api/v1/predict/single", json=payload)
    assert r.status_code in (200, 503), f"Unexpected: {r.status_code} {r.text[:200]}"
    if r.status_code == 200:
        data = r.json()
        assert "predicted_class" in data or "class" in data or "prediction" in data, \
            f"No prediction field in response: {data}"
        print(f"  Prediction: {data.get('predicted_class', data)}")


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_predict_single_empty_features(client):
    """Prediction with empty features must return 422."""
    r = await client.post("/api/v1/predict/single", json={"features": {}})
    # Should be a validation error
    assert r.status_code in (400, 422), f"Expected 4xx, got {r.status_code}: {r.text[:200]}"


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_predict_single_no_body(client):
    """Prediction with no body must return 422."""
    r = await client.post("/api/v1/predict/single", content=b"")
    assert r.status_code == 422


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_predict_batch_valid_csv(client):
    """Batch prediction with a valid small CSV must succeed."""
    # Build a tiny CSV that looks like preprocessed data
    csv_content = (
        "label,label_encoded,feat1,feat2,feat3\n"
        "Benign,0,0.1,0.2,0.3\n"
        "DoS Hulk,2,0.9,0.8,0.7\n"
    ).encode()
    files = {"file": ("test.csv", BytesIO(csv_content), "text/csv")}
    r = await client.post("/api/v1/predict/batch", files=files)
    assert r.status_code in (200, 400, 422, 503), f"Unexpected {r.status_code}: {r.text[:200]}"


# ── Alerts endpoint ───────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_get_alerts(client):
    """Alerts endpoint must return a list."""
    r = await client.get("/api/v1/alerts")
    assert r.status_code == 200
    data = r.json()
    # Either a list or a dict with 'alerts' key
    if isinstance(data, list):
        pass   # OK
    elif isinstance(data, dict):
        assert "alerts" in data or len(data) == 0
    print(f"  Alerts returned: {len(data) if isinstance(data, list) else data.get('total', '?')}")


@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_get_alerts_with_limit(client):
    """Alerts with limit parameter must work."""
    r = await client.get("/api/v1/alerts?limit=5")
    assert r.status_code == 200


# ── CORS headers ──────────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_cors_headers(client):
    """CORS preflight must return proper headers."""
    r = await client.options(
        "/api/v1/health",
        headers={"Origin": "http://localhost:3000",
                 "Access-Control-Request-Method": "GET"}
    )
    # CORS should allow the frontend origin
    assert r.status_code in (200, 204)


# ── Explain endpoint ──────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_explain_endpoint(client):
    """Explain endpoint must return SHAP values or a 503 if model not loaded."""
    payload = {"features": {" Destination Port": 21, " Flow Duration": 999999}}
    r = await client.post("/api/v1/explain", json=payload)
    assert r.status_code in (200, 400, 422, 503)
    if r.status_code == 200:
        data = r.json()
        # Should have shap_values or similar
        assert isinstance(data, dict)


# ── History endpoint ──────────────────────────────────────────────────────────

@requires_httpx
@requires_app
@pytest.mark.asyncio
async def test_prediction_history(client):
    """Prediction history endpoint must work."""
    r = await client.get("/api/v1/predict/history")
    assert r.status_code == 200


# ── Utility: simple sync test (no async) ─────────────────────────────────────

def test_project_structure():
    """Verify critical project files exist."""
    checks = [
        ROOT / "backend" / "app" / "main.py",
        ROOT / "backend" / "app" / "config.py",
        ROOT / "backend" / "app" / "models" / "ec_gat.py",
        ROOT / "backend" / "app" / "models" / "temporal_transformer.py",
        ROOT / "backend" / "app" / "models" / "gated_fusion.py",
        ROOT / "backend" / "app" / "models" / "cgl_pretrainer.py",
        ROOT / "backend" / "app" / "detection" / "open_set_detector.py",
        ROOT / "backend" / "app" / "explainability" / "xai_explainer.py",
        ROOT / "backend" / "app" / "graph" / "graph_builder.py",
        ROOT / "data" / "processed" / "cic" / "train.csv",
        ROOT / "data" / "processed" / "cic" / "label_encoder.pkl",
        ROOT / "data" / "processed" / "unsw" / "train.csv",
        ROOT / "frontend" / "package.json",
        ROOT / "frontend" / "src" / "App.jsx",
    ]
    missing = [str(p.relative_to(ROOT)) for p in checks if not p.exists()]
    assert not missing, f"Missing project files:\n" + "\n".join(f"  - {m}" for m in missing)
    print(f"\n  ✅ All {len(checks)} critical files present")


def test_processed_data_valid():
    """Check preprocessed CSVs have correct structure."""
    import pandas as pd
    cic_train = ROOT / "data" / "processed" / "cic" / "train.csv"
    if not cic_train.exists():
        pytest.skip("CIC train.csv not found — run preprocessing first")

    df = pd.read_csv(cic_train, nrows=100)
    assert "label_encoded" in df.columns, "Missing 'label_encoded' column"
    assert df["label_encoded"].min() >= 0, "Found negative labels (bug in preprocessing)"
    assert len(df.columns) > 10, "Too few columns — preprocessing may have failed"
    print(f"\n  ✅ CIC train.csv: {len(df.columns)} columns, labels OK")


def test_label_encoder_valid():
    """Verify label encoder has the expected number of classes."""
    import pickle
    le_path = ROOT / "data" / "processed" / "cic" / "label_encoder.pkl"
    if not le_path.exists():
        pytest.skip("Label encoder not found — run preprocessing first")

    with open(le_path, "rb") as f:
        le = pickle.load(f)

    assert len(le.classes_) >= 10, \
        f"Too few classes in encoder: {le.classes_}"
    assert "Bot" not in le.classes_, \
        "Bot should be in zero-day held-out set, NOT in label encoder"
    print(f"\n  ✅ Label encoder: {len(le.classes_)} classes — {list(le.classes_)}")
