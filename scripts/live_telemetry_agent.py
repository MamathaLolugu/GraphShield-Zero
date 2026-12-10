"""
GraphShield-Zero — Authorized Telemetry Shipper / Connector Agent
===================================================================
Connects an authorized server, reverse-proxy flow export (CSV), or local
OS socket monitor to the GraphShield-Zero Live Network Monitoring API.

Usage examples:
  1) Stream real recorded flow features (from CICFlowMeter / Zeek / CSV export):
     python scripts/live_telemetry_agent.py --target-id <TARGET_ID> --csv data/samples/sample_dos_hulk.csv

  2) Stream authorized local OS TCP/UDP connection metadata (metadata-only):
     python scripts/live_telemetry_agent.py --target-id <TARGET_ID> --mode os-metadata
"""
from __future__ import annotations

import argparse
import re
import time
from typing import Dict, List

import httpx
import pandas as pd
import psutil


def _norm(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", name.strip().lower())).strip("_")


def login(base_url: str, username: str, password: str) -> str:
    res = httpx.post(
        f"{base_url}/auth/login",
        json={"username": username, "password": password},
        timeout=15.0,
    )
    res.raise_for_status()
    return res.json()["access_token"]


def stream_csv_flows(
    base_url: str,
    headers: Dict[str, str],
    target_id: str,
    csv_path: str,
    dataset: str,
    batch_size: int = 24,
    interval: float = 2.0,
) -> None:
    schema_res = httpx.get(f"{base_url}/monitoring/schema/{dataset}", headers=headers, timeout=15.0)
    schema_res.raise_for_status()
    required = schema_res.json()["required_features"]

    df = pd.read_csv(csv_path, nrows=batch_size * 5)
    df.columns = [_norm(c) for c in df.columns]

    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        req_cols = [c for c in required if c in chunk.columns]
        is_scaled = False
        if req_cols:
            mat = chunk[req_cols].to_numpy(dtype=float)
            if float(mat.min()) < 0.0 and abs(float(mat.mean())) < 3.0 and float(mat.max()) < 30.0:
                is_scaled = True

        flows: List[dict] = []
        for idx, row in chunk.iterrows():
            feat_map = {c: float(row[c]) for c in req_cols}
            flow_item: dict = {
                "src_ip": f"10.20.0.{10 + (idx % 12)}",
                "dst_ip": "10.0.1.5",
                "src_port": 51000 + (idx % 1000),
                "features": feat_map,
            }
            if not is_scaled:
                dst_p = int(round(feat_map.get("destination_port", 443))) if "destination_port" in feat_map else 443
                if dst_p <= 0 or dst_p > 65535:
                    dst_p = 443
                flow_item.update({
                    "dst_port": dst_p,
                    "protocol": "HTTPS/TCP" if dst_p == 443 else "HTTP/TCP",
                    "flow_duration": float(feat_map["flow_duration"]) if "flow_duration" in feat_map else (float(feat_map["dur"]) if "dur" in feat_map else None),
                    "total_fwd_packets": float(feat_map["total_fwd_packets"]) if "total_fwd_packets" in feat_map else (float(feat_map["spkts"]) if "spkts" in feat_map else None),
                    "total_backward_packets": float(feat_map["total_backward_packets"]) if "total_backward_packets" in feat_map else (float(feat_map["dpkts"]) if "dpkts" in feat_map else None),
                    "total_length_of_fwd_packets": float(feat_map["total_length_of_fwd_packets"]) if "total_length_of_fwd_packets" in feat_map else (float(feat_map["sbytes"]) if "sbytes" in feat_map else None),
                    "total_length_of_bwd_packets": float(feat_map["total_length_of_bwd_packets"]) if "total_length_of_bwd_packets" in feat_map else (float(feat_map["dbytes"]) if "dbytes" in feat_map else None),
                })
            flows.append(flow_item)

        res = httpx.post(
            f"{base_url}/monitoring/telemetry",
            headers=headers,
            json={"target_id": target_id, "source_name": "authorized-csv-agent", "flows": flows},
            timeout=60.0,
        )
        print(f"[batch {start // batch_size + 1}] status={res.status_code} {res.json().get('inference_status')}")
        if start + batch_size < len(df):
            time.sleep(interval)


def stream_os_metadata(
    base_url: str,
    headers: Dict[str, str],
    target_id: str,
    iterations: int = 3,
    interval: float = 3.0,
) -> None:
    """Read active local OS TCP/UDP socket metadata (no payloads, no fabricated ML features)."""
    for step in range(iterations):
        flows: List[dict] = []
        for conn in psutil.net_connections(kind="inet")[:20]:
            if not conn.raddr:
                continue
            flows.append({
                "src_ip": conn.laddr.ip if conn.laddr else "127.0.0.1",
                "dst_ip": conn.raddr.ip,
                "src_port": conn.laddr.port if conn.laddr else None,
                "dst_port": conn.raddr.port,
                "protocol": "TCP" if conn.type == 1 else "UDP",
                "features": {},
            })
        if flows:
            res = httpx.post(
                f"{base_url}/monitoring/telemetry",
                headers=headers,
                json={"target_id": target_id, "source_name": "windows-socket-metadata", "flows": flows},
                timeout=30.0,
            )
            print(f"[os-metadata {step + 1}] status={res.status_code} {res.json().get('inference_status')}")
        if step + 1 < iterations:
            time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphShield-Zero Authorized Telemetry Agent")
    parser.add_argument("--api", default="http://localhost:8000/api/v1")
    parser.add_argument("--username", default="analyst@graphshield.local")
    parser.add_argument("--password", default="graphshield")
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--dataset", default="cic", choices=["cic", "unsw"])
    parser.add_argument("--mode", default="csv", choices=["csv", "os-metadata"])
    parser.add_argument("--csv", default="data/samples/sample_dos_hulk.csv")
    args = parser.parse_args()

    token = login(args.api, args.username, args.password)
    headers = {"Authorization": f"Bearer {token}"}
    if args.mode == "csv":
        stream_csv_flows(args.api, headers, args.target_id, args.csv, args.dataset)
    else:
        stream_os_metadata(args.api, headers, args.target_id)


if __name__ == "__main__":
    main()
