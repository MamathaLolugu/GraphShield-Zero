"""Integration tests for GraphShield-Zero Website & Application Live Monitoring API."""
import sys
from pathlib import Path

from httpx import ASGITransport, AsyncClient
import pandas as pd
import pytest
import pytest_asyncio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.api.monitoring import _norm_key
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
async def test_monitoring_schema_and_auth_required(client):
    r_unauth = await AsyncClient(transport=ASGITransport(app=app), base_url="http://test").get(
        "/api/v1/monitoring/targets"
    )
    assert r_unauth.status_code == 401

    r = await client.get("/api/v1/monitoring/schema/cic")
    assert r.status_code == 200
    data = r.json()
    assert data["feature_count"] == 78
    assert "destination_port" in data["required_features"]


@pytest.mark.asyncio
async def test_target_lifecycle_and_four_connection_statuses(client):
    # Must confirm ownership
    r_no_owner = await client.post(
        "/api/v1/monitoring/targets",
        json={
            "name": "Unauthorized Test",
            "target_type": "website",
            "url": "https://example.com",
            "owner_confirmed": False,
        },
    )
    assert r_no_owner.status_code == 400

    # Valid website registration starts Not Started / Not Connected
    r_web = await client.post(
        "/api/v1/monitoring/targets",
        json={
            "name": "My Docs Site",
            "target_type": "website",
            "url": "https://example.com",
            "monitoring_mode": "passive",
            "dataset": "cic",
            "owner_confirmed": True,
        },
    )
    assert r_web.status_code == 200
    t = r_web.json()["target"]
    tid = t["target_id"]
    assert t["status"] == "inactive"
    assert t["monitoring_status"] == "Not Started"
    assert t["telemetry_connected"] is False
    assert t["telemetry_connection_label"] == "Not Connected"
    assert t["last_telemetry_at"] is None
    assert t["live_stats"]["total_flows"] == 0

    # Start enters waiting_for_telemetry (Monitoring Status Running, Telemetry still Not Connected)
    r_start = await client.post(f"/api/v1/monitoring/targets/{tid}/state", json={"action": "start"})
    assert r_start.status_code == 200
    started = r_start.json()["target"]
    assert started["status"] == "waiting_for_telemetry"
    assert started["monitoring_status"] == "Running"
    assert started["telemetry_connected"] is False

    # Pause blocks incoming telemetry
    r_pause = await client.post(f"/api/v1/monitoring/targets/{tid}/state", json={"action": "pause"})
    assert r_pause.json()["target"]["monitoring_status"] == "Paused"
    r_blocked = await client.post(
        "/api/v1/monitoring/telemetry",
        json={"target_id": tid, "flows": [{"dst_port": 443, "features": {}}]},
    )
    assert r_blocked.status_code == 409

    # Stop & delete
    r_stop = await client.post(f"/api/v1/monitoring/targets/{tid}/state", json={"action": "stop"})
    assert r_stop.json()["target"]["monitoring_status"] == "Stopped"
    r_del = await client.delete(f"/api/v1/monitoring/targets/{tid}")
    assert r_del.status_code == 200


@pytest.mark.asyncio
async def test_incomplete_telemetry_reports_unavailable_packets_and_privacy(client):
    r = await client.post(
        "/api/v1/monitoring/targets",
        json={
            "name": "Campus Android App",
            "target_type": "mobile",
            "app_identifier": "com.graphshield.mobile",
            "monitoring_mode": "android_vpn",
            "dataset": "cic",
            "owner_confirmed": True,
        },
    )
    tid = r.json()["target"]["target_id"]
    await client.post(f"/api/v1/monitoring/targets/{tid}/state", json={"action": "start"})

    # Rejects sensitive credentials/payloads
    r_priv = await client.post(
        "/api/v1/monitoring/telemetry",
        json={"target_id": tid, "flows": [{"features": {"password": "secret"}}]},
    )
    assert r_priv.status_code == 400

    # Metadata-only telemetry without packet/byte fields -> packets_available=False, bytes_available=False, None (not 0)
    r_inc = await client.post(
        "/api/v1/monitoring/telemetry",
        json={
            "target_id": tid,
            "source_name": "windows-socket-metadata",
            "strict": False,
            "flows": [{"src_ip": "10.0.0.2", "dst_port": 443, "protocol": "TCP", "features": {"destination_port": 443}}],
        },
    )
    assert r_inc.status_code == 200
    body = r_inc.json()
    assert body["inference_status"] == "incomplete_features"
    assert body["missing_feature_count"] > 0
    tgt = body["target"]
    assert tgt["telemetry_connected"] is True
    assert tgt["last_telemetry_at"] is not None
    assert tgt["live_stats"]["total_flows"] == 1
    assert tgt["live_stats"]["packets_available"] is False
    assert tgt["live_stats"]["bytes_available"] is False
    assert tgt["live_stats"]["recent_flows"][0]["packets"] is None
    assert tgt["live_stats"]["recent_flows"][0]["bytes"] is None

    await client.delete(f"/api/v1/monitoring/targets/{tid}")


@pytest.mark.asyncio
async def test_test_dataset_separation_real_packets_and_novelty_ratio(client):
    r = await client.post(
        "/api/v1/monitoring/targets",
        json={
            "name": "Production Web App",
            "target_type": "webapp",
            "url": "https://example.com",
            "monitoring_mode": "proxy_logs",
            "dataset": "cic",
            "owner_confirmed": True,
        },
    )
    tid = r.json()["target"]["target_id"]

    # Record current global alerts count so we verify TEST DATASET never leaks to global Command Center alerts
    r_global_before = await client.get("/api/v1/alerts?limit=200")
    global_before_count = len(r_global_before.json()["alerts"])

    # 1. Benign Test CSV (can run without active live telemetry)
    r_ben = await client.post(
        f"/api/v1/monitoring/targets/{tid}/test-telemetry",
        json={"scenario": "benign"},
    )
    assert r_ben.status_code == 200, r_ben.text
    d_ben = r_ben.json()
    assert d_ben["source_type"] == "TEST DATASET"
    assert d_ben["target"]["test_stats"]["total_flows"] > 0
    assert d_ben["target"]["test_stats"]["packets_available"] is True
    assert d_ben["target"]["test_stats"]["bytes_available"] is True
    assert d_ben["target"]["test_stats"]["total_packets"] > 0
    assert d_ben["target"]["test_stats"]["total_bytes"] > 0
    # Strictly separated from LIVE TELEMETRY
    assert d_ben["target"]["live_stats"]["total_flows"] == 0
    assert d_ben["target"]["telemetry_connected"] is False
    assert d_ben["target"]["status"] == "inactive"

    # 2. Known Attack Test CSV
    r_atk = await client.post(
        f"/api/v1/monitoring/targets/{tid}/test-telemetry",
        json={"scenario": "dos_hulk"},
    )
    assert r_atk.status_code == 200, r_atk.text
    d_atk = r_atk.json()
    assert d_atk["inference_status"] == "evaluated"
    pred = d_atk["prediction"]
    assert pred["source_type"] == "TEST DATASET"
    assert pred["confidence"] > 0.5
    assert pred["novelty_ratio"] is not None
    assert pred["open_set_distance"] is not None
    assert pred["open_set_threshold"] is not None
    assert len(pred["explanation"]["contributing_features"]) >= 3
    assert len(pred["explanation"]["what_to_do"]) >= 2
    assert d_atk["alert"]["source_type"] == "TEST DATASET"

    # 3. Unfamiliar / UNKNOWN Test CSV -> must use careful beginner English, not claim confirmed zero-day
    r_unk = await client.post(
        f"/api/v1/monitoring/targets/{tid}/test-telemetry",
        json={"scenario": "unknown"},
    )
    assert r_unk.status_code == 200, r_unk.text
    d_unk = r_unk.json()
    assert d_unk["inference_status"] == "evaluated"
    assert d_unk["prediction"]["is_unknown"] is True
    assert d_unk["prediction"]["novelty_ratio"] > 1.0
    assert d_unk["prediction"]["explanation"]["category_assessment"] == (
        "The model detected traffic that does not closely match its known categories. "
        "It may be unfamiliar or suspicious and requires further investigation."
    )
    assert "confirmed zero-day" not in d_unk["prediction"]["explanation"]["what_detected"].lower()

    # Global alerts unchanged by TEST DATASET runs
    r_global_after = await client.get("/api/v1/alerts?limit=200")
    assert len(r_global_after.json()["alerts"]) == global_before_count

    # Source filter on /monitoring/alerts separates TEST DATASET vs LIVE TELEMETRY
    r_test_alerts = await client.get(f"/api/v1/monitoring/alerts?target_id={tid}&source_type=TEST%20DATASET")
    r_live_alerts = await client.get(f"/api/v1/monitoring/alerts?target_id={tid}&source_type=LIVE%20TELEMETRY")
    assert r_test_alerts.json()["total"] >= 1
    assert r_live_alerts.json()["total"] == 0

    await client.delete(f"/api/v1/monitoring/targets/{tid}")


@pytest.mark.asyncio
async def test_live_telemetry_ingestion_populates_packets_bytes_and_live_alerts(client):
    r = await client.post(
        "/api/v1/monitoring/targets",
        json={
            "name": "Live Telemetry Web App",
            "target_type": "webapp",
            "url": "https://example.com",
            "monitoring_mode": "agent",
            "dataset": "cic",
            "owner_confirmed": True,
        },
    )
    tid = r.json()["target"]["target_id"]
    await client.post(f"/api/v1/monitoring/targets/{tid}/state", json={"action": "start"})

    schema = (await client.get("/api/v1/monitoring/schema/cic")).json()["required_features"]
    df = pd.read_csv(ROOT / "data/samples/sample_dos_hulk.csv", nrows=16)
    df.columns = [_norm_key(c) for c in df.columns]
    flows = [
        {
            "src_ip": f"10.50.0.{1 + i}",
            "dst_ip": "10.0.1.5",
            "features": {col: float(row[col]) for col in schema if col in df.columns},
        }
        for i, (_, row) in enumerate(df.iterrows())
    ]

    r_ing = await client.post(
        "/api/v1/monitoring/telemetry",
        json={"target_id": tid, "source_name": "nginx-flow-exporter", "flows": flows},
    )
    assert r_ing.status_code == 200, r_ing.text
    d = r_ing.json()
    assert d["inference_status"] == "evaluated"
    assert d["source_type"] == "LIVE TELEMETRY"
    tgt = d["target"]
    assert tgt["telemetry_connected"] is True
    assert tgt["status"] == "active"
    assert tgt["live_stats"]["total_flows"] == 16
    assert tgt["live_stats"]["packets_available"] is True
    assert tgt["live_stats"]["bytes_available"] is True
    assert tgt["live_stats"]["total_packets"] > 0
    assert tgt["live_stats"]["total_bytes"] > 0
    assert tgt["test_stats"]["total_flows"] == 0
    assert tgt["latest_live_prediction"]["source_type"] == "LIVE TELEMETRY"
    assert tgt["latest_test_prediction"] is None
    assert d["alert"]["source_type"] == "LIVE TELEMETRY"

    await client.delete(f"/api/v1/monitoring/targets/{tid}")
