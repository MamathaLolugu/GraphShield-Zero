"""Website, Web Application & Mobile Application Live Monitoring router."""
from __future__ import annotations

from datetime import datetime
import ipaddress
import math
import re
import time
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse
import uuid

from fastapi import APIRouter, HTTPException
import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import torch
from torch_geometric.data import Batch, Data

from app.api.alerts import add_alert, add_history
from app.api.explain import describe_attack_plain, friendly_feature_name, friendly_port_name
from app.api.graph import _load_meta, _load_sstg_and_detector, _validate_dataset
from app.config import CFG
from app.graph.graph_builder import build_edge_index_and_attr, build_node_features, port_to_node

router = APIRouter()

_TARGETS: Dict[str, Dict[str, Any]] = {}
_MONITOR_ALERTS: List[Dict[str, Any]] = []

_SENSITIVE_KEYS = {
    "password", "passwd", "secret", "token", "access_token", "refresh_token",
    "cookie", "cookies", "authorization", "auth", "payload", "body", "raw_body",
    "message", "messages", "private_message", "chat", "session", "session_id",
    "credit_card", "ssn",
}

_PROTOCOL_MAP = {
    "6": "TCP",
    "tcp": "TCP",
    "17": "UDP",
    "udp": "UDP",
    "1": "ICMP",
    "icmp": "ICMP",
    "http": "HTTP/TCP",
    "https": "HTTPS/TCP",
}


def _norm_key(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", name.strip().lower())).strip("_")


def _strip_sensitive_fields(obj: Dict[str, Any]) -> List[str]:
    return [str(k) for k in obj.keys() if _norm_key(str(k)) in _SENSITIVE_KEYS]


def _normalize_protocol(raw_proto: Optional[Any], dst_port: Optional[int]) -> str:
    if raw_proto is not None and str(raw_proto).strip():
        p_low = str(raw_proto).strip().lower()
        if p_low in _PROTOCOL_MAP:
            return _PROTOCOL_MAP[p_low]
        return str(raw_proto).strip().upper()[:16]
    if dst_port == 443:
        return "HTTPS/TCP"
    if dst_port == 80:
        return "HTTP/TCP"
    if dst_port == 53:
        return "DNS/UDP"
    return "TCP"


def _node_proxy_id(ip_str: Optional[str], fallback_int: int, offset: int = 0) -> int:
    if ip_str:
        try:
            addr = ipaddress.ip_address(ip_str.strip())
            return offset + (int(addr) % 500)
        except ValueError:
            return offset + (sum(ord(ch) for ch in ip_str) % 500)
    return offset + abs(int(fallback_int))


def _format_confidence_plain(conf: float) -> str:
    pct = conf * 100.0
    if conf >= 0.90:
        return f"High confidence ({pct:.1f}%) — traffic strongly matches this pattern."
    if conf >= 0.70:
        return f"Moderate confidence ({pct:.1f}%) — traffic resembles this pattern."
    return f"Low confidence ({pct:.1f}%) — traffic does not strongly match any single known class."


def _format_novelty_plain(
    novelty_ratio: float,
    is_unknown: bool,
    os_dist: Optional[float],
    os_thresh: Optional[float],
) -> str:
    if os_dist is not None and os_thresh and os_thresh > 0:
        if is_unknown:
            return (
                f"Normalized ratio {novelty_ratio:.2f}x (raw Euclidean distance {os_dist:.2f} > threshold {os_thresh:.2f}) — "
                f"lies outside the familiar validation boundary."
            )
        return (
            f"Normalized ratio {novelty_ratio:.2f}x (raw Euclidean distance {os_dist:.2f} <= threshold {os_thresh:.2f}) — "
            f"falls inside familiar traffic baselines."
        )
    if is_unknown:
        return f"Normalized novelty ratio {novelty_ratio:.2f}x — stands outside known baseline patterns."
    return f"Normalized novelty ratio {novelty_ratio:.2f}x — consistent with known training patterns."


def _build_plain_ai_explanation(
    pred_class: str,
    conf: float,
    novelty_ratio: float,
    is_unknown: bool,
    os_dist: Optional[float],
    os_thresh: Optional[float],
    gate_spatial: float,
    top_attributions: List[Dict[str, Any]],
    flow_count: int,
    total_packets: Optional[int],
    dst_port: Optional[int],
    source_type: str,
) -> Dict[str, Any]:
    """Generate beginner-friendly natural-English XAI directly from SSTG-OSXAI outputs."""
    pct = f"{conf * 100:.1f}%"
    is_benign = (not is_unknown) and pred_class.lower() in ("benign", "normal")

    friendly_reasons: List[str] = []
    for attr in top_attributions:
        desc = attr["label"]
        if desc not in friendly_reasons:
            friendly_reasons.append(desc)
        if len(friendly_reasons) == 3:
            break
    if not friendly_reasons:
        friendly_reasons = ["packet timing and connection rate"]

    pkt_text = f"{total_packets:,} packet(s)" if total_packets is not None else "unavailable packet count"
    focus_desc = (
        "both which hosts communicated and how the pattern changed over time"
        if 0.35 <= gate_spatial <= 0.65
        else "concentrated connections on specific target ports/hosts"
        if gate_spatial > 0.65
        else "changes in traffic behavior across time windows"
    )

    if is_unknown:
        what_detected = "Unfamiliar / Unknown Traffic (UNKNOWN)"
        why_classified = (
            f"Across {flow_count} flow(s) ({pkt_text}), the nearest prototype distance ({os_dist:.2f}) "
            f"exceeded the calibrated threshold ({os_thresh:.2f}) with strong signals in {', '.join(friendly_reasons)}."
            if os_dist is not None and os_thresh is not None
            else f"Across {flow_count} flow(s), signals in {', '.join(friendly_reasons)} fell outside known patterns."
        )
        category_assessment = (
            "The model detected traffic that does not closely match its known categories. "
            "It may be unfamiliar or suspicious and requires further investigation."
        )
        next_steps = [
            "Inspect the source IP or collector logs for these connections.",
            "Verify whether any newly deployed app, scan, or script triggered this pattern.",
            "Apply temporary rate limiting or source filtering if the traffic is unauthorized.",
            "Continue monitoring to see if this unfamiliar traffic repeats.",
        ]
    elif is_benign:
        what_detected = f"Normal Traffic ({pred_class}, {pct} confidence)"
        why_classified = (
            f"Across {flow_count} flow(s) ({pkt_text}), {', '.join(friendly_reasons)} and {focus_desc} "
            f"all stayed within the normal baseline range."
        )
        category_assessment = f"Resembles safe, normal '{pred_class}' baseline activity."
        next_steps = [
            "No blocking or emergency action is required.",
            "Keep passive monitoring active to continue observing incoming telemetry.",
        ]
    else:
        plain_meaning = describe_attack_plain(pred_class)
        port_hint = f" on {friendly_port_name(dst_port)}" if dst_port else ""
        what_detected = f"Known Attack Pattern: {pred_class} ({pct} confidence)"
        why_classified = (
            f"Observed {flow_count} flow(s) ({pkt_text}){port_hint} showing {plain_meaning}, "
            f"driven mainly by {', '.join(friendly_reasons)} and {focus_desc}."
        )
        category_assessment = (
            f"Closely resembles the known '{pred_class}' attack category ({plain_meaning})."
        )
        next_steps = [
            "Verify the source IP and check reverse-proxy, firewall, or application server logs.",
            "Check if multiple hosts are hitting the same endpoint or port concurrently.",
            "Enable rate limiting or block unauthorized client IPs at your reverse proxy or firewall.",
            "Keep monitoring active to verify traffic returns to normal.",
        ]

    scope_note = (
        "Source: TEST DATASET capture replay (for model validation — not traffic hitting your website)."
        if source_type == "TEST DATASET"
        else "Source: LIVE TELEMETRY received from an authorized collector."
    )

    return {
        "source_type": source_type,
        "scope_note": scope_note,
        "classification_type": (
            "Unfamiliar Behavior (Requires Further Investigation)"
            if is_unknown
            else ("Normal Baseline Traffic" if is_benign else f"Resembles Known Attack ({pred_class})")
        ),
        "what_detected": what_detected,
        "why_flagged": why_classified,
        "why_classified": why_classified,
        "contributing_features": top_attributions[:5],
        "what_ai_noticed": [
            f"Top contributing model signal: {a['label']} ({a['feature']}, score {a['importance']:.4f})"
            for a in top_attributions[:3]
        ] or [f"Signal patterns across {focus_desc}"],
        "category_assessment": category_assessment,
        "what_it_means": category_assessment,
        "what_to_do": next_steps,
        "confidence_plain": _format_confidence_plain(conf),
        "novelty_plain": _format_novelty_plain(novelty_ratio, is_unknown, os_dist, os_thresh),
    }


def _empty_stream_stats() -> Dict[str, Any]:
    return {
        "total_packets": 0,
        "packets_available": False,
        "total_flows": 0,
        "validated_flows": 0,
        "incomplete_flows": 0,
        "benign_flows": 0,
        "malicious_flows": 0,
        "unknown_flows": 0,
        "total_bytes": 0,
        "bytes_available": False,
        "protocol_distribution": {},
        "source_distribution": {},
        "attack_category_distribution": {},
        "trend": [],
        "detection_timeline": [],
        "recent_flows": [],
    }


def _monitoring_status_label(raw_status: str) -> str:
    return {
        "inactive": "Not Started",
        "waiting_for_telemetry": "Running",
        "active": "Running",
        "paused": "Paused",
        "stopped": "Stopped",
    }.get(raw_status, "Not Started")


def _serialize_target(target: Dict[str, Any]) -> Dict[str, Any]:
    live_stats = target["live_stats"]
    live_connected = live_stats["total_flows"] > 0
    return {
        "target_id": target["target_id"],
        "name": target["name"],
        "target_type": target["target_type"],
        "url": target.get("url"),
        "app_identifier": target.get("app_identifier"),
        "monitoring_mode": target["monitoring_mode"],
        "dataset": target["dataset"],
        "status": target["status"],
        "monitoring_status": _monitoring_status_label(target["status"]),
        "telemetry_connected": live_connected,
        "telemetry_connection_label": (
            f"Connected ({target.get('last_live_source') or 'authorized source'})"
            if live_connected
            else "Not Connected"
        ),
        "last_telemetry_at": target.get("last_telemetry_at"),
        "last_test_at": target.get("last_test_at"),
        "url_reachability": target.get("last_url_check"),
        "last_url_check": target.get("last_url_check"),
        "owner_confirmed": target["owner_confirmed"],
        "created_at": target["created_at"],
        "live_stats": live_stats,
        "test_stats": target["test_stats"],
        # Keep top-level stats equal to live_stats only so test data never contaminates live counters
        "stats": live_stats,
        "latest_live_prediction": target.get("latest_live_prediction"),
        "latest_test_prediction": target.get("latest_test_prediction"),
        "latest_prediction": target.get("latest_live_prediction"),
    }


class TargetCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    target_type: Literal["website", "webapp", "mobile"] = "website"
    url: Optional[str] = None
    app_identifier: Optional[str] = None
    monitoring_mode: Literal["passive", "proxy_logs", "agent", "android_vpn"] = "passive"
    dataset: Literal["cic", "unsw"] = "cic"
    owner_confirmed: bool = False


class TargetStateRequest(BaseModel):
    action: Literal["start", "pause", "stop"]


class TelemetryFlowItem(BaseModel):
    src_ip: Optional[str] = None
    dst_ip: Optional[str] = None
    src_port: Optional[int] = None
    dst_port: Optional[int] = None
    protocol: Optional[str] = None
    timestamp: Optional[str] = None
    flow_duration: Optional[float] = None
    total_fwd_packets: Optional[float] = None
    total_backward_packets: Optional[float] = None
    total_length_of_fwd_packets: Optional[float] = None
    total_length_of_bwd_packets: Optional[float] = None
    packet_length_mean: Optional[float] = None
    features: Dict[str, Any] = Field(default_factory=dict)


class TelemetryIngestRequest(BaseModel):
    target_id: str
    source_name: str = "authorized-agent"
    strict: bool = False
    flows: List[TelemetryFlowItem] = Field(..., min_length=1, max_length=500)


class ReplayTestRequest(BaseModel):
    scenario: Literal["benign", "dos_hulk", "unknown"] = "dos_hulk"


@router.get("/monitoring/schema/{dataset}")
async def get_monitoring_schema(dataset: str):
    """Return exact validated model feature names & metadata schema for telemetry connectors."""
    _validate_dataset(dataset)
    meta = _load_meta(dataset)
    return {
        "dataset": dataset,
        "feature_count": len(meta["feature_names"]),
        "edge_feature_count": len(meta["edge_feature_names"]),
        "required_features": meta["feature_names"],
        "supported_classes": [c.replace("\ufffd", "-") for c in meta["label_names"]],
        "privacy_blocked_fields": sorted(_SENSITIVE_KEYS),
    }


@router.get("/monitoring/targets")
async def list_monitoring_targets():
    """List registered authorized websites, web apps, and mobile apps."""
    items = [_serialize_target(t) for t in _TARGETS.values()]
    return {"targets": items, "total": len(items)}


@router.post("/monitoring/targets")
async def register_monitoring_target(req: TargetCreateRequest):
    """Register an owned/authorized website, web application, or mobile app for monitoring."""
    if not req.owner_confirmed:
        raise HTTPException(
            400,
            "You must confirm that you own or are authorized to monitor this target.",
        )

    clean_url = req.url.strip() if req.url else None
    if req.target_type in ("website", "webapp"):
        if not clean_url:
            raise HTTPException(422, "Please provide a valid http:// or https:// URL.")
        parsed = urlparse(clean_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise HTTPException(422, "URL must include http:// or https:// and a valid hostname.")
    elif req.target_type == "mobile" and not (req.app_identifier and req.app_identifier.strip()):
        raise HTTPException(422, "Please provide an Android package ID or authorized device label.")

    target_id = f"mon_{uuid.uuid4().hex[:8]}"
    record = {
        "target_id": target_id,
        "name": req.name.strip(),
        "target_type": req.target_type,
        "url": clean_url,
        "app_identifier": req.app_identifier.strip() if req.app_identifier else None,
        "monitoring_mode": req.monitoring_mode,
        "dataset": req.dataset,
        "status": "inactive",
        "owner_confirmed": True,
        "created_at": datetime.utcnow().isoformat(),
        "last_telemetry_at": None,
        "last_test_at": None,
        "last_live_source": None,
        "last_url_check": None,
        "live_stats": _empty_stream_stats(),
        "test_stats": _empty_stream_stats(),
        "latest_live_prediction": None,
        "latest_test_prediction": None,
        "_live_buffer": [],
    }
    _TARGETS[target_id] = record
    return {"target": _serialize_target(record)}


@router.post("/monitoring/targets/{target_id}/state")
async def update_target_state(target_id: str, req: TargetStateRequest):
    """Start, pause, or stop live monitoring for a registered target."""
    target = _TARGETS.get(target_id)
    if not target:
        raise HTTPException(404, f"Monitoring target not found: {target_id}")

    if req.action == "start":
        has_live = target["live_stats"]["total_flows"] > 0
        target["status"] = "active" if has_live else "waiting_for_telemetry"
    elif req.action == "pause":
        target["status"] = "paused"
    else:
        target["status"] = "stopped"

    return {"target": _serialize_target(target)}


@router.delete("/monitoring/targets/{target_id}")
async def delete_monitoring_target(target_id: str):
    """Unregister a monitored website/application."""
    if target_id not in _TARGETS:
        raise HTTPException(404, f"Monitoring target not found: {target_id}")
    del _TARGETS[target_id]
    return {"deleted": target_id}


@router.post("/monitoring/targets/{target_id}/url-check")
async def run_basic_url_check(target_id: str):
    """Run a basic HTTP/TLS availability & security-header check (distinct from live flow monitoring)."""
    target = _TARGETS.get(target_id)
    if not target:
        raise HTTPException(404, f"Monitoring target not found: {target_id}")
    url = target.get("url")
    if not url:
        raise HTTPException(400, "Basic URL check is only available for Website / Web Application targets.")

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=False) as hc:
            resp = await hc.get(url)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        headers_low = {k.lower(): v for k, v in resp.headers.items()}
        sec_headers = {
            "hsts": "strict-transport-security" in headers_low,
            "csp": "content-security-policy" in headers_low,
            "x_frame_options": "x-frame-options" in headers_low,
            "x_content_type_options": "x-content-type-options" in headers_low,
        }
        result = {
            "checked_at": datetime.utcnow().isoformat(),
            "url": url,
            "reachable": True,
            "http_status": resp.status_code,
            "https_enabled": url.lower().startswith("https://"),
            "latency_ms": latency_ms,
            "security_headers": sec_headers,
            "check_scope": "URL Reachability Only (HTTP/TLS Check — Not Deep Network Telemetry)",
        }
    except Exception as exc:
        result = {
            "checked_at": datetime.utcnow().isoformat(),
            "url": url,
            "reachable": False,
            "http_status": None,
            "https_enabled": url.lower().startswith("https://"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "security_headers": {},
            "error": str(exc)[:200],
            "check_scope": "URL Reachability Only (HTTP/TLS Check — Not Deep Network Telemetry)",
        }

    target["last_url_check"] = result
    return result


def _extract_packets_and_bytes(
    item: TelemetryFlowItem,
    norm_map: Dict[str, float],
    unscaled_map: Optional[Dict[str, float]] = None,
) -> tuple[Optional[int], Optional[int]]:
    """
    Extract genuine packet and byte counts without inventing zeros when unavailable.
    Uses top-level telemetry metadata if explicitly supplied, otherwise uses unscaled feature values.
    """
    pkts: Optional[int] = None
    btes: Optional[int] = None

    if item.total_fwd_packets is not None or item.total_backward_packets is not None:
        fp = float(item.total_fwd_packets or 0.0)
        bp = float(item.total_backward_packets or 0.0)
        if math.isfinite(fp) and math.isfinite(bp) and (fp >= 0.0 and bp >= 0.0):
            pkts = int(round(fp + bp))
    else:
        src_map = unscaled_map if unscaled_map is not None else norm_map
        if "total_fwd_packets" in src_map or "total_backward_packets" in src_map:
            fp = max(0.0, float(src_map.get("total_fwd_packets", 0.0)))
            bp = max(0.0, float(src_map.get("total_backward_packets", 0.0)))
            pkts = int(round(fp + bp))
        elif "spkts" in src_map or "dpkts" in src_map:
            fp = max(0.0, float(src_map.get("spkts", 0.0)))
            bp = max(0.0, float(src_map.get("dpkts", 0.0)))
            pkts = int(round(fp + bp))

    if item.total_length_of_fwd_packets is not None or item.total_length_of_bwd_packets is not None:
        fb = float(item.total_length_of_fwd_packets or 0.0)
        bb = float(item.total_length_of_bwd_packets or 0.0)
        if math.isfinite(fb) and math.isfinite(bb) and (fb >= 0.0 and bb >= 0.0):
            btes = int(round(fb + bb))
    else:
        src_map = unscaled_map if unscaled_map is not None else norm_map
        if "total_length_of_fwd_packets" in src_map or "total_length_of_bwd_packets" in src_map:
            fb = max(0.0, float(src_map.get("total_length_of_fwd_packets", 0.0)))
            bb = max(0.0, float(src_map.get("total_length_of_bwd_packets", 0.0)))
            btes = int(round(fb + bb))
        elif "sbytes" in src_map or "dbytes" in src_map:
            fb = max(0.0, float(src_map.get("sbytes", 0.0)))
            bb = max(0.0, float(src_map.get("dbytes", 0.0)))
            btes = int(round(fb + bb))

    return pkts, btes


def _validate_and_extract_flow(
    item: TelemetryFlowItem,
    expected_features: List[str],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate privacy, normalize schema features strictly, and extract genuine metadata."""
    bad_keys = _strip_sensitive_fields(item.features)
    if bad_keys:
        raise HTTPException(
            400,
            f"Sensitive payload/credential fields are not allowed in telemetry: {', '.join(bad_keys)}",
        )

    norm_map: Dict[str, float] = {}
    non_numeric: List[str] = []

    for k, v in item.features.items():
        nk = _norm_key(str(k))
        if isinstance(v, bool):
            non_numeric.append(str(k))
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            non_numeric.append(str(k))
            continue
        if not math.isfinite(num):
            non_numeric.append(str(k))
            continue
        norm_map[nk] = num

    meta_candidates = {
        "destination_port": item.dst_port,
        "flow_duration": item.flow_duration,
        "total_fwd_packets": item.total_fwd_packets,
        "total_backward_packets": item.total_backward_packets,
        "total_length_of_fwd_packets": item.total_length_of_fwd_packets,
        "total_length_of_bwd_packets": item.total_length_of_bwd_packets,
        "packet_length_mean": item.packet_length_mean,
    }
    for k, v in meta_candidates.items():
        if v is not None and k not in norm_map:
            fv = float(v)
            if math.isfinite(fv):
                norm_map[k] = fv

    missing = [col for col in expected_features if col not in norm_map]
    ordered_vec = [norm_map[col] for col in expected_features] if not missing else None

    unscaled_map: Optional[Dict[str, float]] = None
    if ordered_vec is not None:
        vec_arr = np.array([ordered_vec], dtype=np.float32)
        if float(vec_arr.min()) < 0.0 and abs(float(vec_arr.mean())) < 3.0 and float(vec_arr.max()) < 30.0:
            try:
                inv = meta["scaler"].inverse_transform(vec_arr)[0]
                unscaled_map = {expected_features[i]: float(inv[i]) for i in range(len(expected_features))}
            except Exception:
                unscaled_map = None

    packets, nbytes = _extract_packets_and_bytes(item, norm_map, unscaled_map=unscaled_map)

    dst_port = item.dst_port
    if dst_port is None and unscaled_map and "destination_port" in unscaled_map:
        dp_est = int(round(unscaled_map["destination_port"]))
        if 0 < dp_est <= 65535:
            dst_port = dp_est
    elif dst_port is None and "destination_port" in norm_map and norm_map["destination_port"] >= 0:
        dp_est = int(round(norm_map["destination_port"]))
        if 0 < dp_est <= 65535:
            dst_port = dp_est

    proto = _normalize_protocol(item.protocol, dst_port)

    return {
        "src_ip": item.src_ip or "unspecified",
        "dst_ip": item.dst_ip or "monitored-target",
        "src_port": item.src_port,
        "dst_port": dst_port,
        "protocol": proto,
        "timestamp": item.timestamp or datetime.utcnow().isoformat(),
        "packets": packets,
        "bytes": nbytes,
        "valid_for_model": len(missing) == 0 and len(non_numeric) == 0,
        "missing_features": missing,
        "non_numeric_features": non_numeric,
        "ordered_vec": ordered_vec,
    }


def _run_sstg_on_buffer(dataset: str, flow_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run existing trained SSTGModel + OpenSetDetector + gradient attribution without changing model outputs."""
    meta = _load_meta(dataset)
    feature_names = meta["feature_names"]
    edge_feature_names = meta["edge_feature_names"]
    scaler = meta["scaler"]

    X_raw = np.array([r["ordered_vec"] for r in flow_records], dtype=np.float32)
    is_preprocessed = float(X_raw.min()) < 0.0 and abs(float(X_raw.mean())) < 3.0 and float(X_raw.max()) < 30.0
    X_scaled = X_raw if is_preprocessed else scaler.transform(X_raw)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
    df_scaled["_src_node"] = [
        _node_proxy_id(rec.get("src_ip"), idx // 4, offset=1000) for idx, rec in enumerate(flow_records)
    ]
    df_scaled["_dst_node"] = [
        port_to_node(rec["dst_port"])
        if rec.get("dst_port") is not None
        else _node_proxy_id(rec.get("dst_ip"), 80, offset=0)
        for rec in flow_records
    ]

    n_rows = len(df_scaled)
    n_wins = min(8, n_rows) if n_rows >= 8 else max(1, n_rows)
    chunks = np.array_split(np.arange(n_rows), n_wins)
    seq_graphs: List[Data] = []
    for chunk_idx in chunks:
        sub = df_scaled.iloc[chunk_idx].reset_index(drop=True)
        x_t, node_index = build_node_features(sub, feature_names)
        edge_index, edge_attr = build_edge_index_and_attr(sub, node_index, edge_feature_names)
        if edge_index is None:
            continue
        seq_graphs.append(Data(x=x_t, edge_index=edge_index, edge_attr=edge_attr))

    if not seq_graphs:
        raise HTTPException(422, "Could not construct graph edges from validated telemetry.")

    model, ckpt, detector = _load_sstg_and_detector(dataset)
    label_names = [n.replace("\ufffd", "-") for n in ckpt["label_names"]]

    t0 = time.perf_counter()
    step_embs = []
    with torch.no_grad():
        for g in seq_graphs[:-1]:
            b = Batch.from_data_list([g])
            emb, _ = model.encoder(b.x, b.edge_index, b.edge_attr, b.batch)
            step_embs.append(emb)

    last_g = seq_graphs[-1].clone()
    last_x = last_g.x.clone().detach().requires_grad_(True)
    last_batch = Batch(
        x=last_x,
        edge_index=last_g.edge_index,
        edge_attr=last_g.edge_attr,
        batch=torch.zeros(last_g.num_nodes, dtype=torch.long),
    )
    last_emb, _ = model.encoder(last_batch.x, last_batch.edge_index, last_batch.edge_attr, last_batch.batch)
    sequences = torch.stack(step_embs + [last_emb], dim=1)

    temporal_emb, _ = model.temporal(sequences)
    h_fused = model.fusion(last_emb, temporal_emb)
    logits, features = model.head(h_fused)

    probs = torch.softmax(logits, dim=-1).squeeze(0)
    pred_idx = int(probs.argmax().item())
    conf = float(probs[pred_idx].item())
    pred_class = label_names[pred_idx] if pred_idx < len(label_names) else f"Class {pred_idx}"

    model.zero_grad()
    logits[0, pred_idx].backward()
    grad = last_x.grad.detach() if last_x.grad is not None else torch.zeros_like(last_x)
    feat_attr = (grad * last_x.detach()).abs().mean(dim=0).numpy()
    top_f_idx = np.argsort(feat_attr)[::-1][:6]
    top_attributions = [
        {
            "feature": feature_names[i],
            "label": friendly_feature_name(feature_names[i]),
            "importance": round(float(feat_attr[i]), 5),
        }
        for i in top_f_idx
        if i < len(feature_names)
    ]

    with torch.no_grad():
        s_proj = model.fusion.proj_spatial(last_emb.detach())
        t_proj = model.fusion.proj_temporal(temporal_emb.detach())
        gate_spatial = float(model.fusion.gate(torch.cat([s_proj, t_proj], dim=1)).mean().item())

    is_unknown = False
    novelty_ratio = round(1.0 - conf, 4)
    os_dist = None
    os_thresh = None
    if detector is not None and getattr(detector, "fitted", False):
        os_out = detector(features.detach(), logits.detach())
        is_unknown = bool(os_out["is_unknown"][0].item())
        novelty_ratio = round(float(os_out["novelty_score"][0].item()), 4)
        os_dist = round(float(detector.compute_distances(features.detach())[0].item()), 4)
        os_thresh = round(float(detector.threshold), 4)

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "predicted_class": "UNKNOWN" if is_unknown else pred_class,
        "raw_model_class": pred_class,
        "confidence": round(conf, 4),
        "is_unknown": is_unknown,
        "novelty_score": novelty_ratio,
        "novelty_ratio": novelty_ratio,
        "open_set_distance": os_dist,
        "open_set_threshold": os_thresh,
        "novelty_formula": "Normalized prototype distance ratio = distance / threshold (<= 1.00 known boundary, > 1.00 unfamiliar)",
        "gate_spatial": round(gate_spatial, 4),
        "top_attributions": top_attributions,
        "inference_time_ms": ms,
        "windows_analyzed": len(seq_graphs),
    }


def _record_stream_flows(
    target: Dict[str, Any],
    raw_flows: List[TelemetryFlowItem],
    source_name: str,
    source_type: Literal["LIVE TELEMETRY", "TEST DATASET"],
    strict: bool,
) -> Dict[str, Any]:
    """Process telemetry into either live_stats or test_stats without mixing streams."""
    meta = _load_meta(target["dataset"])
    expected_features = meta["feature_names"]
    parsed_items = [_validate_and_extract_flow(f, expected_features, meta) for f in raw_flows]

    incomplete = [p for p in parsed_items if not p["valid_for_model"]]
    if strict and incomplete:
        sample_missing = incomplete[0]["missing_features"]
        raise HTTPException(
            422,
            f"Telemetry flow is missing {len(sample_missing)} required {target['dataset'].upper()} model features: "
            f"{', '.join(sample_missing[:6])}{'...' if len(sample_missing) > 6 else ''}",
        )

    valid_items = [p for p in parsed_items if p["valid_for_model"]]
    stats = target["live_stats"] if source_type == "LIVE TELEMETRY" else target["test_stats"]

    known_pkts = [p["packets"] for p in parsed_items if p["packets"] is not None]
    known_bytes = [p["bytes"] for p in parsed_items if p["bytes"] is not None]
    batch_packets: Optional[int] = sum(known_pkts) if known_pkts else None
    batch_bytes: Optional[int] = sum(known_bytes) if known_bytes else None

    if batch_packets is not None:
        stats["total_packets"] += batch_packets
        stats["packets_available"] = True
    if batch_bytes is not None:
        stats["total_bytes"] += batch_bytes
        stats["bytes_available"] = True

    stats["total_flows"] += len(parsed_items)
    stats["validated_flows"] += len(valid_items)
    stats["incomplete_flows"] += len(incomplete)

    for p in parsed_items:
        proto = p["protocol"]
        stats["protocol_distribution"][proto] = stats["protocol_distribution"].get(proto, 0) + 1
        src_key = p["src_ip"] if p["src_ip"] != "unspecified" else source_name
        stats["source_distribution"][src_key] = stats["source_distribution"].get(src_key, 0) + 1

    now_iso = datetime.utcnow().isoformat()
    if source_type == "LIVE TELEMETRY":
        target["last_telemetry_at"] = now_iso
        target["last_live_source"] = source_name
        target["status"] = "active"
    else:
        target["last_test_at"] = now_iso

    for p in reversed(parsed_items[-10:]):
        stats["recent_flows"].insert(
            0,
            {
                "timestamp": p["timestamp"],
                "source_type": source_type,
                "src_ip": p["src_ip"],
                "dst_ip": p["dst_ip"],
                "dst_port": p["dst_port"],
                "protocol": p["protocol"],
                "packets": p["packets"],
                "bytes": p["bytes"],
                "feature_status": "valid" if p["valid_for_model"] else "incomplete_features",
            },
        )
    stats["recent_flows"] = stats["recent_flows"][:25]

    if not valid_items:
        sample_missing = incomplete[0]["missing_features"] if incomplete else []
        stats["trend"].append({
            "time": datetime.utcnow().strftime("%H:%M:%S"),
            "benign": 0,
            "malicious": 0,
            "unknown": 0,
            "flows": len(parsed_items),
            "packets": batch_packets,
            "bytes": batch_bytes,
            "kb": round(batch_bytes / 1024.0, 2) if batch_bytes is not None else None,
        })
        stats["trend"] = stats["trend"][-24:]
        return {
            "inference_status": "incomplete_features",
            "source_type": source_type,
            "message": (
                f"Collected connection metadata from {source_name}, but skipped SSTG-OSXAI prediction because "
                f"{len(sample_missing)} required {target['dataset'].upper()} flow features were unavailable. "
                f"Missing features are never filled with artificial zeros."
            ),
            "missing_feature_count": len(sample_missing),
            "missing_features_sample": sample_missing[:10],
            "target": _serialize_target(target),
        }

    if source_type == "LIVE TELEMETRY":
        buf = target.setdefault("_live_buffer", [])
        buf.extend(valid_items)
        if len(buf) > 400:
            del buf[: len(buf) - 400]

    pred = _run_sstg_on_buffer(target["dataset"], valid_items)
    is_unknown = pred["is_unknown"]
    pred_class = pred["predicted_class"]
    is_benign = (not is_unknown) and pred_class.lower() in ("benign", "normal")

    n_valid = len(valid_items)
    if is_unknown:
        stats["unknown_flows"] += n_valid
    elif is_benign:
        stats["benign_flows"] += n_valid
    else:
        stats["malicious_flows"] += n_valid

    stats["attack_category_distribution"][pred_class] = (
        stats["attack_category_distribution"].get(pred_class, 0) + n_valid
    )

    time_label = datetime.utcnow().strftime("%H:%M:%S")
    stats["trend"].append({
        "time": time_label,
        "benign": n_valid if is_benign else 0,
        "malicious": n_valid if (not is_benign and not is_unknown) else 0,
        "unknown": n_valid if is_unknown else 0,
        "flows": len(parsed_items),
        "packets": batch_packets,
        "bytes": batch_bytes,
        "kb": round(batch_bytes / 1024.0, 2) if batch_bytes is not None else None,
    })
    stats["trend"] = stats["trend"][-24:]

    stats["detection_timeline"].insert(0, {
        "timestamp": now_iso,
        "time": time_label,
        "source_type": source_type,
        "source_name": source_name,
        "predicted_class": pred_class,
        "confidence": pred["confidence"],
        "novelty_ratio": pred["novelty_ratio"],
        "is_unknown": is_unknown,
        "flows": n_valid,
        "packets": batch_packets,
        "bytes": batch_bytes,
    })
    stats["detection_timeline"] = stats["detection_timeline"][:30]

    sample_port = next((p["dst_port"] for p in valid_items if p.get("dst_port") is not None), None)
    sample_src = valid_items[0]["src_ip"]
    sample_proto = valid_items[0]["protocol"]
    valid_pkts = [p["packets"] for p in valid_items if p["packets"] is not None]
    total_valid_pkts = sum(valid_pkts) if valid_pkts else None

    explanation = _build_plain_ai_explanation(
        pred_class=pred["raw_model_class"],
        conf=pred["confidence"],
        novelty_ratio=pred["novelty_ratio"],
        is_unknown=is_unknown,
        os_dist=pred["open_set_distance"],
        os_thresh=pred["open_set_threshold"],
        gate_spatial=pred["gate_spatial"],
        top_attributions=pred["top_attributions"],
        flow_count=n_valid,
        total_packets=total_valid_pkts,
        dst_port=sample_port,
        source_type=source_type,
    )

    prediction_record = {
        **pred,
        "source_type": source_type,
        "source_name": source_name,
        "model": "SSTG-OSXAI",
        "dataset": target["dataset"],
        "flows_evaluated": n_valid,
        "packets_evaluated": total_valid_pkts,
        "bytes_evaluated": batch_bytes,
        "timestamp": now_iso,
        "explanation": explanation,
    }
    if source_type == "LIVE TELEMETRY":
        target["latest_live_prediction"] = prediction_record
    else:
        target["latest_test_prediction"] = prediction_record

    created_alert = None
    if is_unknown or not is_benign:
        severity = "CRITICAL" if is_unknown or pred["confidence"] >= 0.90 else "HIGH"
        created_alert = {
            "id": len(_MONITOR_ALERTS) + 1,
            "timestamp": now_iso,
            "source_type": source_type,
            "target_id": target["target_id"],
            "target_name": (
                f"{target['name']} (Test CSV Validation)"
                if source_type == "TEST DATASET"
                else target["name"]
            ),
            "target_type": target["target_type"],
            "target_url": target.get("url") or target.get("app_identifier"),
            "attack_category": "UNKNOWN" if is_unknown else pred_class,
            "raw_model_class": pred["raw_model_class"],
            "severity": severity,
            "is_unknown": is_unknown,
            "confidence": pred["confidence"],
            "novelty_score": pred["novelty_ratio"],
            "novelty_ratio": pred["novelty_ratio"],
            "open_set_distance": pred["open_set_distance"],
            "open_set_threshold": pred["open_set_threshold"],
            "source_info": f"[{source_type}] {sample_src} ({source_name})",
            "protocol": sample_proto,
            "dst_port": sample_port,
            "explanation": explanation,
            "recommended_actions": explanation["what_to_do"],
        }
        _MONITOR_ALERTS.append(created_alert)
        if len(_MONITOR_ALERTS) > 500:
            del _MONITOR_ALERTS[: len(_MONITOR_ALERTS) - 500]

        # Only push genuine LIVE TELEMETRY intrusions to global Command Center / Alerts page
        if source_type == "LIVE TELEMETRY":
            add_alert(
                traffic_type=created_alert["attack_category"],
                is_zero_day=is_unknown,
                novelty_score=pred["novelty_ratio"],
                source=f"LiveMonitor:{target['name']}",
                confidence=pred["confidence"],
                dst_port=sample_port,
            )

    if source_type == "LIVE TELEMETRY":
        add_history({
            "timestamp": now_iso,
            "predicted_class": pred_class,
            "confidence": pred["confidence"],
            "is_unknown": is_unknown,
            "model": "sstg-osxai-live-monitor",
            "dataset": target["dataset"],
        })

    return {
        "inference_status": "evaluated",
        "source_type": source_type,
        "prediction": prediction_record,
        "alert": created_alert,
        "target": _serialize_target(target),
    }


@router.post("/monitoring/telemetry")
async def ingest_authorized_telemetry(req: TelemetryIngestRequest):
    """Receive genuine authorized live network telemetry (marked LIVE TELEMETRY)."""
    target = _TARGETS.get(req.target_id)
    if not target:
        raise HTTPException(404, f"Monitoring target not found: {req.target_id}")
    if target["status"] in ("paused", "stopped", "inactive"):
        raise HTTPException(
            409,
            f"Target '{target['name']}' is '{_monitoring_status_label(target['status'])}'. Start monitoring before sending telemetry.",
        )

    return _record_stream_flows(
        target,
        req.flows,
        source_name=req.source_name,
        source_type="LIVE TELEMETRY",
        strict=req.strict,
    )


@router.post("/monitoring/targets/{target_id}/test-telemetry")
async def send_authorized_test_telemetry(target_id: str, req: ReplayTestRequest):
    """
    Evaluate an authorized TEST DATASET CSV capture separately from real website monitoring.
    Does not mark the website telemetry collector as connected or raise live site attack alerts.
    """
    target = _TARGETS.get(target_id)
    if not target:
        raise HTTPException(404, f"Monitoring target not found: {target_id}")

    ds = target["dataset"]
    meta = _load_meta(ds)
    feature_names = meta["feature_names"]
    scaler = meta["scaler"]

    if ds == "cic":
        file_map = {
            "benign": CFG.data_samples / "sample_benign.csv",
            "dos_hulk": CFG.data_samples / "sample_dos_hulk.csv",
            "unknown": CFG.data_samples / "sample_zeroday_bot.csv",
        }
        csv_path = file_map[req.scenario]
        if not csv_path.exists():
            csv_path = (
                CFG.cic_processed / "zeroday_held_out.csv"
                if req.scenario == "unknown"
                else CFG.cic_processed / "test.csv"
            )
    else:
        csv_path = CFG.data_samples / "sample_unsw_exploits.csv"
        if not csv_path.exists():
            csv_path = CFG.unsw_processed / "test.csv"

    if not csv_path.exists():
        raise HTTPException(404, f"Authorized test CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, nrows=64)
    df.columns = [_norm_key(c) for c in df.columns]
    if "label" in df.columns and ds == "cic" and req.scenario == "benign":
        sub = df[df["label"].astype(str).str.lower() == "benign"]
        if len(sub) >= 16:
            df = sub
    df = df.head(24).reset_index(drop=True)

    # Recover genuine physical packet/byte values if test CSV stores StandardScaler z-scores
    X_mat = df[feature_names].to_numpy(dtype=np.float32)
    is_scaled = float(X_mat.min()) < 0.0 and abs(float(X_mat.mean())) < 3.0 and float(X_mat.max()) < 30.0
    if is_scaled:
        try:
            inv_mat = scaler.inverse_transform(X_mat)
            df_phys = pd.DataFrame(inv_mat, columns=feature_names)
        except Exception:
            df_phys = df
    else:
        df_phys = df

    flows: List[TelemetryFlowItem] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        phys = df_phys.iloc[idx]
        feat_dict = {col: float(row[col]) for col in feature_names if col in df.columns}
        if ds == "cic":
            dst_p = int(round(float(phys.get("destination_port", 443))))
            fwd_p = max(0.0, float(phys.get("total_fwd_packets", 0.0)))
            bwd_p = max(0.0, float(phys.get("total_backward_packets", 0.0)))
            fwd_b = max(0.0, float(phys.get("total_length_of_fwd_packets", 0.0)))
            bwd_b = max(0.0, float(phys.get("total_length_of_bwd_packets", 0.0)))
            dur_v = max(0.0, float(phys.get("flow_duration", 0.0)))
        else:
            dst_p = 80
            fwd_p = max(0.0, float(phys.get("spkts", 0.0)))
            bwd_p = max(0.0, float(phys.get("dpkts", 0.0)))
            fwd_b = max(0.0, float(phys.get("sbytes", 0.0)))
            bwd_b = max(0.0, float(phys.get("dbytes", 0.0)))
            dur_v = max(0.0, float(phys.get("dur", 0.0)))

        if dst_p <= 0 or dst_p > 65535:
            dst_p = 443

        flows.append(
            TelemetryFlowItem(
                src_ip=f"test-csv-host-{1 + (idx % 4)}",
                dst_ip="test-dataset-sandbox",
                src_port=50000 + idx,
                dst_port=dst_p,
                protocol="HTTPS/TCP" if dst_p == 443 else "HTTP/TCP",
                flow_duration=dur_v,
                total_fwd_packets=fwd_p,
                total_backward_packets=bwd_p,
                total_length_of_fwd_packets=fwd_b,
                total_length_of_bwd_packets=bwd_b,
                features=feat_dict,
            )
        )

    res = _record_stream_flows(
        target,
        flows,
        source_name=f"test-csv:{csv_path.name}",
        source_type="TEST DATASET",
        strict=True,
    )
    res["test_source_file"] = str(csv_path.name)
    return res


@router.get("/monitoring/alerts")
async def get_monitoring_alerts(
    target_id: Optional[str] = None,
    severity: Optional[str] = None,
    source_type: Optional[str] = None,
    only_unknown: bool = False,
    limit: int = 100,
):
    """Return monitoring alerts with optional filters (including LIVE TELEMETRY vs TEST DATASET)."""
    items = _MONITOR_ALERTS[-limit:]
    if target_id:
        items = [a for a in items if a["target_id"] == target_id]
    if severity and severity.upper() != "ALL":
        items = [a for a in items if a["severity"] == severity.upper()]
    if source_type and source_type.upper() != "ALL":
        items = [a for a in items if a.get("source_type") == source_type.upper()]
    if only_unknown:
        items = [a for a in items if a["is_unknown"]]
    items = list(reversed(items))
    return {"alerts": items, "total": len(items)}
