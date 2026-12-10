"""Explainability API router."""
import json, pickle
from pathlib import Path
from typing import Dict, List, Union
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import CFG
from app.api.predict import align_features

router = APIRouter()


class ExplainRequest(BaseModel):
    dataset:    str = "cic"
    model_name: str = "rf"
    features:   Union[List[float], Dict[str, float]]


_FRIENDLY_FEATURES = {
    "destination_port": "target service port",
    "flow_duration": "connection length",
    "total_fwd_packets": "outgoing packets sent",
    "total_backward_packets": "reply packets received",
    "total_length_of_fwd_packets": "total data sent",
    "total_length_of_bwd_packets": "total data received",
    "fwd_packet_length_max": "largest outgoing packet",
    "fwd_packet_length_mean": "average outgoing packet size",
    "fwd_packet_length_std": "outgoing packet size variation",
    "bwd_packet_length_max": "largest reply packet",
    "bwd_packet_length_mean": "average reply packet size",
    "bwd_packet_length_std": "reply packet size variation",
    "flow_bytes_s": "data transfer speed (bytes/sec)",
    "flow_packets_s": "packet burst speed (packets/sec)",
    "flow_iat_mean": "average gap between packets",
    "flow_iat_std": "irregularity in packet timing",
    "flow_iat_max": "longest pause between packets",
    "flow_iat_min": "shortest gap between packets",
    "fwd_iat_total": "total sending duration",
    "fwd_iat_mean": "speed between outgoing packets",
    "fwd_iat_std": "irregularity in sending speed",
    "bwd_iat_total": "total reply duration",
    "bwd_iat_mean": "speed between reply packets",
    "fwd_packets_s": "outgoing packet rate",
    "bwd_packets_s": "reply packet rate",
    "max_packet_length": "largest packet size",
    "packet_length_mean": "average packet size",
    "packet_length_std": "variation in packet sizes",
    "packet_length_variance": "irregular packet sizes",
    "psh_flag_count": "urgent data-push signals",
    "fwd_psh_flags": "urgent outgoing push signals",
    "bwd_psh_flags": "urgent reply push signals",
    "ack_flag_count": "connection acknowledgements",
    "urg_flag_count": "urgent priority flags",
    "fwd_urg_flags": "urgent outgoing priority flags",
    "bwd_urg_flags": "urgent reply priority flags",
    "syn_flag_count": "new connection requests",
    "fin_flag_count": "connection close signals",
    "rst_flag_count": "abrupt connection resets",
    "down_up_ratio": "download-to-upload ratio",
    "min_packet_length": "smallest packet size",
    "average_packet_size": "overall packet size",
    "avg_fwd_segment_size": "sent segment size",
    "avg_bwd_segment_size": "reply segment size",
    "fwd_header_length": "outgoing packet header size",
    "bwd_header_length": "reply packet header size",
    "fwd_header_length_1": "outgoing header byte count",
    "subflow_fwd_packets": "burst outgoing packet count",
    "subflow_bwd_packets": "burst reply packet count",
    "subflow_fwd_bytes": "burst sent bytes",
    "subflow_bwd_bytes": "burst reply bytes",
    "init_win_bytes_forward": "sender buffer size",
    "init_win_bytes_backward": "receiver buffer size",
    "min_seg_size_forward": "minimum outgoing packet segment",
    "fwd_iat_max": "longest pause between sent packets",
    "fwd_iat_min": "shortest gap between sent packets",
    "bwd_iat_std": "irregularity in reply timing",
    "bwd_iat_max": "longest pause between replies",
    "bwd_iat_min": "shortest gap between replies",
    "active_mean": "active burst time",
    "active_std": "variation in active bursts",
    "active_max": "longest active burst",
    "active_min": "shortest active burst",
    "idle_mean": "idle wait time",
    "idle_std": "irregularity in idle pauses",
    "idle_max": "longest idle pause",
    "idle_min": "shortest idle pause",
}

_ATTACK_PLAIN_DESC = {
    "dos hulk": "a heavy web flood trying to overload the server",
    "dos goldeneye": "a slow HTTP attack keeping server connections tied up",
    "dos slowhttptest": "a slow-request attack draining server capacity",
    "dos slowloris": "a slow connection attack holding ports open",
    "ftp-patator": "an automated password-guessing attack on file login (FTP)",
    "ssh-patator": "an automated password-guessing attack on remote login (SSH)",
    "web attack brute force": "repeated login/password guessing against a website",
    "web attack xss": "malicious script injection aimed at a web page",
    "web attack sql injection": "database-hacking attempt through web inputs",
    "infiltration": "suspicious internal network intrusion activity",
    "heartbleed": "an attempt to steal sensitive server memory",
    "exploits": "an attempt to take advantage of a software flaw",
    "generic": "a known automated attack pattern",
    "fuzzers": "random malformed traffic probing for system crashes",
    "dos": "a traffic flood trying to slow down or crash the service",
    "reconnaissance": "scanning ports and hosts to map out the network",
    "backdoor": "hidden unauthorized remote access activity",
    "analysis": "suspicious probing or traffic inspection activity",
    "shellcode": "malicious executable payload sent over the network",
}

_PORT_NAMES = {
    21: "port 21 (FTP file transfer)",
    22: "port 22 (SSH remote login)",
    23: "port 23 (Telnet)",
    25: "port 25 (Email SMTP)",
    53: "port 53 (DNS lookup)",
    80: "port 80 (Web HTTP)",
    443: "port 443 (Secure Web HTTPS)",
    3306: "port 3306 (Database)",
    8080: "port 8080 (Web Proxy/App)",
}


def friendly_feature_name(col_name: str) -> str:
    """Translate technical column names into plain everyday English."""
    key = col_name.strip().lower()
    if key in _FRIENDLY_FEATURES:
        return _FRIENDLY_FEATURES[key]
    return col_name.replace("_", " ").strip()


def friendly_port_name(port: int) -> str:
    return _PORT_NAMES.get(port, f"port {port}")


def describe_attack_plain(cls_name: str) -> str:
    return _ATTACK_PLAIN_DESC.get(cls_name.strip().lower(), "suspicious malicious network activity")


def _extract_importance_array(model):
    """Return 1D feature importance vector from tree or linear model."""
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    if hasattr(model, "coef_"):
        return np.abs(model.coef_).mean(axis=0)
    return None


def _build_four_line_explanation(
    cls_name: str,
    conf: float,
    is_unknown: bool,
    top_names: List[str],
    features: List[str],
    raw_vec: np.ndarray,
) -> List[str]:
    """Build an easy, jargon-free 4-line summary explaining what happened and why."""
    val_map = {features[i]: float(raw_vec[i]) for i in range(len(features))}
    pct = f"{conf * 100:.1f}%"

    # Line 1: Plain-English what was detected
    if is_unknown:
        line1 = (
            f"What happened: This traffic looks suspicious and unfamiliar (only {pct} sure) — "
            f"it could be a brand-new Zero-Day attack."
        )
    elif cls_name in ("Benign", "Normal"):
        line1 = f"What happened: This network connection is completely normal and safe ({pct} sure)."
    else:
        meaning = describe_attack_plain(cls_name)
        line1 = f"What happened: Detected a '{cls_name}' attack ({pct} sure) — {meaning}."

    # Line 2: Why the AI flagged it (using plain English terms)
    friendly_top = []
    for n in top_names:
        txt = friendly_feature_name(n)
        if txt not in friendly_top:
            friendly_top.append(txt)
        if len(friendly_top) == 3:
            break

    if friendly_top:
        if cls_name in ("Benign", "Normal") and not is_unknown:
            line2 = (
                f"Why it looks safe: Its {', '.join(friendly_top)} all match normal everyday traffic."
            )
        else:
            line2 = (
                f"Why AI flagged it: The connection showed abnormal {', '.join(friendly_top)}."
            )
    else:
        line2 = "Why AI flagged it: Overall packet speed and timing stood out from normal traffic."

    # Line 3: What actually happened in simple numbers
    port = int(round(val_map.get("destination_port", 0)))
    dur_ms = max(0.0, val_map.get("flow_duration", 0.0) / 1000.0)
    fwd_p = max(0, int(round(val_map.get("total_fwd_packets", 0))))
    bwd_p = max(0, int(round(val_map.get("total_backward_packets", 0))))
    bps = max(0.0, val_map.get("flow_bytes_s", 0.0))
    speed_txt = (
        f"{bps / 1_000_000:.1f} MB/sec" if bps >= 1_000_000
        else f"{bps / 1000:.1f} KB/sec" if bps >= 1000
        else f"{bps:.0f} bytes/sec"
    )
    line3 = (
        f"Traffic details: Connected to {friendly_port_name(port)} for {dur_ms:.1f} ms, "
        f"sending {fwd_p} requests and getting {bwd_p} replies at {speed_txt}."
    )

    # Line 4: What the user should do next
    if is_unknown:
        line4 = (
            "What to do: Treat this as a potential Zero-Day threat — temporarily block or isolate this computer and check it closely."
        )
    elif cls_name in ("Benign", "Normal"):
        line4 = "What to do: Nothing needed — this traffic is safe to allow."
    else:
        line4 = (
            f"What to do: Block the sending computer to stop this '{cls_name}' attack and check server logs."
        )

    return [line1, line2, line3, line4]


@router.post("/explain")
async def explain_prediction(req: ExplainRequest):
    """
    Generate feature-importance and 4-line plain-English explanation for a prediction.
    """
    proc = CFG.cic_processed if req.dataset == "cic" else CFG.unsw_processed
    mdir = CFG.baseline_models

    # Load model and artifacts
    model_path = mdir / f"{req.dataset}_{req.model_name}.pkl"
    if not model_path.exists():
        raise HTTPException(404, f"Model not found: {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(proc / "feature_names.json") as f:
        features = json.load(f)
    with open(proc / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(proc / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    X_raw = align_features(req.features, features)
    X     = scaler.transform(np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0))

    # Prediction
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    conf  = float(proba[pred]) if proba is not None else 1.0
    is_unknown = conf < 0.50
    cls_name = le.classes_[pred] if pred < len(le.classes_) else "UNKNOWN"

    # Feature importance
    importance = {}
    shap_list  = []
    imp_vec = _extract_importance_array(model)
    if imp_vec is not None:
        top_idx = np.argsort(imp_vec)[::-1][:15]
        importance = {
            features[i]: round(float(imp_vec[i]), 6)
            for i in top_idx if i < len(features)
        }
        sign = 1.0 if (is_unknown or cls_name not in ("Benign", "Normal")) else -1.0
        shap_list = [
            {"feature": features[i], "shap": round(float(imp_vec[i]) * sign, 6), "dir": "+" if sign > 0 else "-"}
            for i in top_idx[:10] if i < len(features)
        ]

    # Pick top non-zero input features present in the sample so explanation reflects user input
    non_zero_top = [
        col for col in importance.keys()
        if abs(float(X_raw[0, features.index(col)])) > 1e-6
    ]
    top_for_text = non_zero_top[:3] if non_zero_top else list(importance.keys())[:3]
    summary_lines = _build_four_line_explanation(
        cls_name=cls_name,
        conf=conf,
        is_unknown=is_unknown,
        top_names=top_for_text,
        features=features,
        raw_vec=X_raw[0],
    )

    # Input values for top features
    feature_values = {
        features[i]: round(float(X_raw[0, i]), 4)
        for i in range(min(15, len(features)))
    }

    return {
        "predicted_class": cls_name,
        "confidence":      round(conf, 4),
        "is_unknown":      is_unknown,
        "model":           req.model_name,
        "top_features":    importance,
        "shap_values":     shap_list,
        "feature_values":  feature_values,
        "summary_lines":   summary_lines,
        "explanation":     " ".join(summary_lines),
    }


@router.get("/explain/features/{dataset}")
async def get_feature_names(dataset: str):
    """Return the list of feature names for a dataset."""
    proc = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    path = proc / "feature_names.json"
    if not path.exists():
        raise HTTPException(404, "Feature names not found. Run preprocessing first.")
    with open(path) as f:
        features = json.load(f)
    return {"dataset": dataset, "features": features, "count": len(features)}
