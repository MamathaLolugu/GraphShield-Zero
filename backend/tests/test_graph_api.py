"""Additive integration tests for GraphShield-Zero Graph Topology & Inference endpoints."""
import sys
from pathlib import Path
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import app


@pytest_asyncio.fixture(scope="module")
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        login_res = await c.post(
            "/api/v1/auth/login",
            json={"username": "analyst@graphshield.local", "password": "graphshield"},
        )
        assert login_res.status_code == 200, login_res.text
        token = login_res.json()["access_token"]
        c.headers.update({"Authorization": f"Bearer {token}"})
        yield c


@pytest.mark.asyncio
async def test_graph_sequences_cic_and_unsw(client):
    for ds in ("cic", "unsw"):
        r = await client.get(f"/api/v1/graph/sequences?dataset={ds}")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["dataset"] == ds
        assert len(data["sequences"]) > 0
        first = data["sequences"][0]
        assert "sequence_key" in first and "ground_truth" in first


@pytest.mark.asyncio
async def test_graph_sequence_topology_cic_zeroday(client):
    r = await client.get("/api/v1/graph/sequence/cic/zeroday/0?seq_len=8")
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["windows"]) == 8
    w = data["windows"][0]
    assert len(w["nodes"]) > 0
    assert len(w["edges"]) > 0
    assert "density" in w["telemetry"]
    assert "features" in w["nodes"][0]
    assert "attributes" in w["edges"][0]


@pytest.mark.asyncio
async def test_graph_analyze_real_sstg(client):
    r = await client.post(
        "/api/v1/graph/analyze",
        json={"dataset": "cic", "split": "zeroday", "start_idx": 0, "seq_len": 8, "log_alert": False},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert "is_unknown" in data
    assert len(data["pipeline_trace"]) == 7
    assert len(data["temporal_window_weights"]) == 8
    assert len(data["node_saliency"]) > 0
    assert len(data["summary_lines"]) == 4


@pytest.mark.asyncio
async def test_graph_upload_csv(client):
    from io import BytesIO
    import pandas as pd

    zd_path = ROOT / "data" / "processed" / "cic" / "zeroday_held_out.csv"
    df = pd.read_csv(zd_path, nrows=24)
    csv_bytes = df.to_csv(index=False).encode()
    files = {"file": ("bot_sample.csv", BytesIO(csv_bytes), "text/csv")}
    r = await client.post("/api/v1/graph/upload?dataset=cic", files=files)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["sequence_key"].startswith("cic:uploaded:")
    assert len(data["sequence"]["windows"]) == 8
    assert len(data["analysis"]["summary_lines"]) == 4
