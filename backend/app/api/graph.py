"""
GraphShield-Zero — Graph Topology & Temporal Sequence API Router
=================================================================
Additive router powering the interactive Traffic Intelligence Graph Workstation.
Reads real PyTorch Geometric graph windows from data/graphs/{cic,unsw}/ and runs
real SSTGModel + OpenSetDetector + gradient attribution inference on demand.
"""

import io
import json
import pickle
import re
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from torch_geometric.data import Batch, Data

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import CFG
from app.api.alerts import add_alert, add_history
from app.api.explain import describe_attack_plain, friendly_feature_name
from app.graph.graph_builder import (
    build_edge_index_and_attr,
    build_node_features,
    port_to_node,
)

log = logging.getLogger(__name__)
router = APIRouter()

# Lazy in-memory caches (never block startup)
_GRAPH_CACHE: Dict[Tuple[str, str], list] = {}
_META_CACHE: Dict[str, dict] = {}
_MODEL_CACHE: Dict[str, tuple] = {}
# Store user-uploaded CSV graph sequences: key -> {"graphs": [...], "filename": str, "dataset": str, "ground_truth": str}
_UPLOADED_SEQUENCES: Dict[str, dict] = {}
_UPLOAD_COUNTER = 0

SEQ_LEN = 8
GRAPHS_ROOT = Path(__file__).resolve().parents[3] / "data" / "graphs"


def _validate_dataset(dataset: str):
    if dataset not in ("cic", "unsw"):
        raise HTTPException(400, "dataset must be 'cic' or 'unsw'")


def _load_meta(dataset: str) -> dict:
    """Load feature names, label encoder, and scaler for a dataset."""
    _validate_dataset(dataset)
    if dataset in _META_CACHE:
        return _META_CACHE[dataset]

    proc = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    with open(proc / "feature_names.json") as f:
        feature_names = json.load(f)
    with open(proc / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open(proc / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    edge_dim = 10 if dataset == "cic" else 8
    meta = {
        "feature_names": feature_names,
        "edge_feature_names": feature_names[:edge_dim],
        "label_names": list(le.classes_),
        "scaler": scaler,
    }
    _META_CACHE[dataset] = meta
    return meta


def _load_split_graphs(dataset: str, split: str) -> list:
    """Lazy-load a saved PyG graph list from data/graphs/{dataset}/{split}_graphs.pt."""
    _validate_dataset(dataset)
    if split not in ("train", "val", "test", "zeroday"):
        raise HTTPException(400, "split must be train, val, test, or zeroday")

    key = (dataset, split)
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key]

    path = GRAPHS_ROOT / dataset / f"{split}_graphs.pt"
    if not path.exists():
        raise HTTPException(404, f"Graph file not found: {path}")

    graphs = torch.load(path, map_location="cpu", weights_only=False)
    _GRAPH_CACHE[key] = graphs
    return graphs


def _load_sstg_and_detector(dataset: str):
    """Load real trained SSTGModel and calibrated OpenSetDetector."""
    if dataset in _MODEL_CACHE:
        return _MODEL_CACHE[dataset]

    from app.models.ec_gat import EdgeConditionedGAT
    from app.models.gated_fusion import SSTGModel

    ckpt_path = CFG.gs_models / f"{dataset}_graphshield.pt"
    det_path = CFG.gs_models / f"{dataset}_openset_detector.pkl"
    if not ckpt_path.exists():
        raise HTTPException(503, f"Trained SSTG model not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = EdgeConditionedGAT(
        in_channels=ckpt["node_feat_dim"],
        edge_dim=ckpt["edge_feat_dim"],
        hidden_dim=ckpt["hidden_dim"],
        out_dim=ckpt["hidden_dim"],
        num_heads=4,
        num_layers=2,
        dropout=0.2,
    )
    model = SSTGModel(
        encoder=encoder,
        d_model=ckpt["hidden_dim"],
        n_heads=4,
        n_layers=2,
        d_ff=ckpt["hidden_dim"] * 4,
        max_seq=ckpt["seq_len"],
        fusion_dim=ckpt["hidden_dim"],
        n_classes=ckpt["num_classes"],
        dropout=0.2,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    detector = None
    if det_path.exists():
        with open(det_path, "rb") as f:
            detector = pickle.load(f)

    _MODEL_CACHE[dataset] = (model, ckpt, detector)
    return _MODEL_CACHE[dataset]


def _norm_col(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", name.strip().lower())).strip("_")


def build_uploaded_sequence(df_raw: pd.DataFrame, filename: str, dataset: str = "cic") -> str:
    """
    Convert an uploaded DataFrame of network traffic flows into an 8-window
    PyTorch Geometric graph sequence and register it in _UPLOADED_SEQUENCES.
    Returns the sequence_key (e.g. 'cic:uploaded:1').
    """
    global _UPLOAD_COUNTER
    _validate_dataset(dataset)
    meta = _load_meta(dataset)
    feature_names = meta["feature_names"]
    edge_dim = len(meta["edge_feature_names"])
    scaler = meta["scaler"]

    # Normalize incoming column names so both raw CIC headers and snake_case work
    df = df_raw.copy()
    df.columns = [_norm_col(c) for c in df.columns]
    matched = [c for c in feature_names if c in df.columns]
    if not matched:
        raise HTTPException(
            400,
            f"Uploaded CSV has no matching {dataset.upper()} feature columns.",
        )

    # Align feature matrix (fill any missing optional columns with 0)
    aligned = pd.DataFrame(0.0, index=np.arange(len(df)), columns=feature_names, dtype=np.float32)
    for col in matched:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        aligned[col] = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

    # Detect whether CSV is already standardized (like processed CSVs) or raw unscaled
    is_preprocessed = "label_encoded" in df.columns or (
        abs(float(aligned.to_numpy().mean())) < 3.0 and float(aligned.to_numpy().max()) < 30.0
    )
    if not is_preprocessed:
        raw_port = aligned["destination_port"].to_numpy().copy() if "destination_port" in aligned.columns else None
        scaled_mat = scaler.transform(aligned.to_numpy(dtype=np.float32))
        aligned = pd.DataFrame(scaled_mat, columns=feature_names, dtype=np.float32)
    else:
        try:
            inv = scaler.inverse_transform(aligned.to_numpy(dtype=np.float32))
            raw_port = inv[:, feature_names.index("destination_port")] if "destination_port" in feature_names else None
        except Exception:
            raw_port = None

    # Node proxy matching graph_builder.py
    if dataset == "cic":
        aligned["_src_node"] = (np.arange(len(aligned)) // 10) % 100
        if raw_port is not None:
            aligned["_dst_node"] = [port_to_node(p) for p in raw_port]
        else:
            aligned["_dst_node"] = 200
    else:
        aligned["_src_node"] = (np.arange(len(aligned)) // 5) % 50
        aligned["_dst_node"] = 50 + (np.arange(len(aligned)) % 20)

    # Ensure at least SEQ_LEN rows by cycling cleanly if a tiny CSV (<8 rows) is uploaded
    if len(aligned) < SEQ_LEN:
        repeats = int(np.ceil(SEQ_LEN / len(aligned)))
        aligned = pd.concat([aligned] * repeats, ignore_index=True)

    # Partition flows evenly into SEQ_LEN (8) temporal windows
    indices = np.array_split(np.arange(len(aligned)), SEQ_LEN)
    edge_cols = feature_names[:edge_dim]
    graphs = []
    for win_idx_arr in indices:
        win_df = aligned.iloc[win_idx_arr].reset_index(drop=True)
        node_x, node_index = build_node_features(win_df, feature_names)
        edge_index, edge_attr = build_edge_index_and_attr(win_df, node_index, edge_cols)
        if edge_index is None:
            continue
        graphs.append(
            Data(
                x=node_x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.tensor([-1], dtype=torch.long),
                num_nodes=node_x.shape[0],
            )
        )

    if len(graphs) < SEQ_LEN:
        while len(graphs) < SEQ_LEN and len(graphs) > 0:
            graphs.append(graphs[-1].clone())

    # Preserve ground truth string if label column exists in uploaded CSV
    gt_text = f"Uploaded CSV ({filename})"
    for lbl_col in ("label", "attack_cat"):
        if lbl_col in df.columns and df[lbl_col].notna().any():
            top_lbl = str(df[lbl_col].mode().iloc[0]).strip()
            if top_lbl:
                gt_text = f"CSV Label: {top_lbl}"
                break

    _UPLOAD_COUNTER += 1
    up_idx = _UPLOAD_COUNTER
    key = f"{dataset}:uploaded:{up_idx}"
    _UPLOADED_SEQUENCES[key] = {
        "graphs": graphs[:SEQ_LEN],
        "filename": filename,
        "dataset": dataset,
        "ground_truth": gt_text,
        "total_flows": len(df_raw),
        "start_idx": up_idx,
    }
    return key


def _resolve_ground_truth(y_val: int, dataset: str, split: str, label_names: List[str], uploaded_meta: dict = None) -> str:
    """Human-readable ground truth label for a graph window."""
    if split == "uploaded" and uploaded_meta:
        return uploaded_meta.get("ground_truth", "Uploaded Traffic CSV")
    if split == "zeroday":
        return "Bot (Zero-Day Held-Out)" if dataset == "cic" else "Worms (Zero-Day)"
    if y_val < 0:
        return "Unseen Friday Attack (DDoS / PortScan)" if dataset == "cic" else "Unseen Class"
    if 0 <= y_val < len(label_names):
        return label_names[y_val].replace("\ufffd", "-")
    return f"Class {y_val}"


def _sequence_summary_entry(
    dataset: str,
    split: str,
    start_idx: int,
    graphs: list,
    label_names: List[str],
    tag: str,
) -> dict:
    seq = graphs[start_idx : start_idx + SEQ_LEN]
    last_y = int(seq[-1].y.item()) if seq[-1].y is not None else -1
    gt = _resolve_ground_truth(last_y, dataset, split, label_names)
    total_nodes = int(sum(int(g.num_nodes) for g in seq))
    total_edges = int(sum(int(g.edge_index.shape[1]) for g in seq))
    return {
        "sequence_key": f"{dataset}:{split}:{start_idx}",
        "dataset": dataset,
        "split": split,
        "start_idx": start_idx,
        "seq_len": len(seq),
        "title": f"Seq #{start_idx} — {gt} ({split.upper()})",
        "tag": tag,
        "ground_truth": gt,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "source_file": f"data/graphs/{dataset}/{split}_graphs.pt",
    }


@router.get("/graph/sequences")
async def list_graph_sequences(dataset: str = "cic"):
    """Discover curated real 8-window sequences across splits for visualization."""
    _validate_dataset(dataset)
    meta = _load_meta(dataset)
    label_names = meta["label_names"]
    sequences = []

    # Prepend user-uploaded CSV graph sequences first so they appear at the top
    uploaded_items = [
        (k, v) for k, v in _UPLOADED_SEQUENCES.items() if v["dataset"] == dataset
    ]
    for _key, up in reversed(uploaded_items):
        graphs = up["graphs"]
        sequences.append({
            "sequence_key": _key,
            "dataset": dataset,
            "split": "uploaded",
            "start_idx": up["start_idx"],
            "seq_len": len(graphs),
            "title": f"Uploaded #{up['start_idx']} — {up['filename']} ({up['ground_truth']})",
            "tag": "UPLOADED CSV",
            "ground_truth": up["ground_truth"],
            "total_nodes": int(sum(int(g.num_nodes) for g in graphs)),
            "total_edges": int(sum(int(g.edge_index.shape[1]) for g in graphs)),
            "source_file": f"uploaded://{up['filename']}",
        })

    if dataset == "cic":
        candidates = [
            ("zeroday", None, "ZERO-DAY (BOT)"),
            ("test", 0, "BENIGN -> FRIDAY"),
            ("test", 2, "UNSEEN FRIDAY"),
            ("val", 0, "BENIGN BASELINE"),
            ("train", None, "ATTACK WINDOW"),
        ]
        # Discover first window for distinct known attack classes in train
        train_graphs = _load_split_graphs("cic", "train")
        seen_y = {0}
        attack_starts = []
        for idx in range(0, len(train_graphs) - SEQ_LEN + 1):
            y_last = int(train_graphs[idx + SEQ_LEN - 1].y.item())
            if y_last > 0 and y_last not in seen_y:
                seen_y.add(y_last)
                attack_starts.append((idx, _resolve_ground_truth(y_last, "cic", "train", label_names)))

        for split, fixed_idx, tag in candidates:
            try:
                graphs = _load_split_graphs("cic", split)
            except HTTPException:
                continue
            if len(graphs) < SEQ_LEN:
                continue
            if split == "train":
                for a_idx, a_name in attack_starts[:4]:
                    sequences.append(
                        _sequence_summary_entry("cic", "train", a_idx, graphs, label_names, a_name.upper())
                    )
            else:
                idx = min(fixed_idx or 0, len(graphs) - SEQ_LEN)
                sequences.append(
                    _sequence_summary_entry("cic", split, idx, graphs, label_names, tag)
                )
                if split == "zeroday" and len(graphs) >= SEQ_LEN + 15:
                    sequences.append(
                        _sequence_summary_entry("cic", "zeroday", 15, graphs, label_names, "ZERO-DAY (BOT #2)")
                    )
    else:
        test_graphs = _load_split_graphs("unsw", "test")
        if len(test_graphs) >= SEQ_LEN:
            entry0 = _sequence_summary_entry("unsw", "test", 0, test_graphs, label_names, "NORMAL -> EXPLOITS")
            sequences.append(entry0)
            seen_keys = {entry0["sequence_key"]}
            seen_y = {int(test_graphs[SEQ_LEN - 1].y.item())}
            for idx in range(1, len(test_graphs) - SEQ_LEN + 1):
                y_last = int(test_graphs[idx + SEQ_LEN - 1].y.item())
                if y_last not in seen_y:
                    seen_y.add(y_last)
                    gt = _resolve_ground_truth(y_last, "unsw", "test", label_names)
                    entry = _sequence_summary_entry("unsw", "test", idx, test_graphs, label_names, gt.upper())
                    if entry["sequence_key"] not in seen_keys:
                        seen_keys.add(entry["sequence_key"])
                        sequences.append(entry)
                if len(sequences) >= 7:
                    break

    return {
        "dataset": dataset,
        "seq_len": SEQ_LEN,
        "sequences": sequences,
    }


def _compute_node_delta(prev_x: Optional[torch.Tensor], curr_x: torch.Tensor) -> Tuple[List[bool], int, int]:
    """
    Compare consecutive window node feature matrices via cosine similarity.
    Returns (is_new_flags, new_count, disappeared_count).
    """
    n_curr = curr_x.shape[0]
    if prev_x is None or prev_x.shape[0] == 0:
        return [False] * n_curr, 0, 0

    prev_norm = torch.nn.functional.normalize(prev_x, p=2, dim=1)
    curr_norm = torch.nn.functional.normalize(curr_x, p=2, dim=1)
    sim = torch.mm(curr_norm, prev_norm.T).numpy()  # [n_curr, n_prev]

    matched_prev = set()
    is_new = [True] * n_curr
    # Greedy matching in descending similarity order
    pairs = []
    for i in range(n_curr):
        j = int(np.argmax(sim[i]))
        pairs.append((float(sim[i, j]), i, j))
    pairs.sort(reverse=True)

    for score, i, j in pairs:
        if score >= 0.88 and j not in matched_prev and is_new[i]:
            is_new[i] = False
            matched_prev.add(j)

    new_cnt = sum(1 for flag in is_new if flag)
    gone_cnt = max(0, prev_x.shape[0] - len(matched_prev))
    return is_new, new_cnt, gone_cnt


def _serialize_window(
    window_idx: int,
    graph_idx: int,
    g,
    prev_g,
    dataset: str,
    split: str,
    meta: dict,
    uploaded_meta: dict = None,
) -> dict:
    """Convert one PyG Data window into graph topology JSON with real features & telemetry."""
    feature_names = meta["feature_names"]
    edge_feature_names = meta["edge_feature_names"]
    label_names = meta["label_names"]
    scaler = meta["scaler"]

    n_nodes = int(g.num_nodes)
    edge_index = g.edge_index.numpy()
    raw_edges = int(edge_index.shape[1])
    edge_attr = g.edge_attr.numpy() if g.edge_attr is not None else np.zeros((raw_edges, len(edge_feature_names)))

    x_scaled = g.x.numpy()
    try:
        x_unscaled = scaler.inverse_transform(x_scaled)
    except Exception:
        x_unscaled = x_scaled

    in_deg = np.zeros(n_nodes, dtype=int)
    out_deg = np.zeros(n_nodes, dtype=int)
    for src, dst in zip(edge_index[0], edge_index[1]):
        if 0 <= src < n_nodes:
            out_deg[src] += 1
        if 0 <= dst < n_nodes:
            in_deg[dst] += 1

    prev_x = prev_g.x if prev_g is not None else None
    is_new_flags, new_cnt, gone_cnt = _compute_node_delta(prev_x, g.x)

    y_val = int(g.y.item()) if g.y is not None else -1
    gt_label = _resolve_ground_truth(y_val, dataset, split, label_names, uploaded_meta=uploaded_meta)
    gt_low = gt_label.lower()
    if split == "uploaded":
        is_zd_window = "bot" in gt_low or "zero-day" in gt_low or "unknown" in gt_low
        is_attack_window = (not is_zd_window) and ("benign" not in gt_low and "normal" not in gt_low and "uploaded csv" not in gt_low)
    else:
        is_zd_window = split == "zeroday" or y_val < 0
        is_attack_window = y_val > 0 and gt_low not in ("benign", "normal")

    # Build node objects
    port_idx = feature_names.index("destination_port") if "destination_port" in feature_names else None
    nodes = []
    max_deg = int(max((in_deg + out_deg).max(), 1))

    for u in range(n_nodes):
        tot_d = int(in_deg[u] + out_deg[u])
        if out_deg[u] > in_deg[u] * 1.2:
            role = "Source Host Cluster"
        elif in_deg[u] > out_deg[u] * 1.2:
            role = "Service Endpoint"
        else:
            role = "Hub / Relay Node"

        label = f"Host #{u}"
        if port_idx is not None and role == "Service Endpoint":
            port_est = int(round(float(x_unscaled[u, port_idx])))
            if 0 < port_est <= 65535:
                label = f"Svc :{port_est}"

        # Top salient feature dimensions (largest absolute z-score in scaled space)
        abs_z = np.abs(x_scaled[u])
        top_dims = np.argsort(abs_z)[::-1][:16]
        features_list = [
            {
                "name": feature_names[d],
                "value": round(float(x_unscaled[u, d]), 3),
                "z_score": round(float(x_scaled[u, d]), 3),
            }
            for d in top_dims
        ]

        if is_zd_window:
            base_status = "unknown"
        elif is_attack_window and tot_d >= max(2, int(max_deg * 0.35)):
            base_status = "suspicious"
        elif tot_d >= max(4, int(max_deg * 0.65)):
            base_status = "hub"
        else:
            base_status = "benign"

        nodes.append({
            "id": u,
            "label": label,
            "role": role,
            "degree": tot_d,
            "in_degree": int(in_deg[u]),
            "out_degree": int(out_deg[u]),
            "is_new": bool(is_new_flags[u]),
            "status": base_status,
            "feature_norm": round(float(np.linalg.norm(x_scaled[u])), 3),
            "features": features_list,
        })

    # Group parallel directed edges (src, dst) for sharp topology rendering
    grouped: Dict[Tuple[int, int], List[int]] = {}
    for e_i, (s, d) in enumerate(zip(edge_index[0], edge_index[1])):
        grouped.setdefault((int(s), int(d)), []).append(e_i)

    edges = []
    for (s, d), e_indices in grouped.items():
        attrs_mean = edge_attr[e_indices].mean(axis=0)
        attr_list = [
            {
                "name": edge_feature_names[k],
                "z_score": round(float(attrs_mean[k]), 4),
            }
            for k in range(len(edge_feature_names))
        ]
        edges.append({
            "id": f"e_{s}_{d}",
            "source": s,
            "target": d,
            "flow_count": len(e_indices),
            "category": "zero_day" if is_zd_window else ("attack" if is_attack_window else "benign"),
            "attributes": attr_list,
        })

    # Compute graph telemetry
    possible_directed = n_nodes * (n_nodes - 1)
    density = float(len(edges) / possible_directed) if possible_directed > 0 else 0.0
    degrees = in_deg + out_deg
    avg_degree = float(degrees.mean()) if n_nodes > 0 else 0.0
    max_degree = int(degrees.max()) if n_nodes > 0 else 0

    prev_edges = int(prev_g.edge_index.shape[1]) if prev_g is not None else raw_edges
    edge_delta = raw_edges - prev_edges if prev_g is not None else 0

    return {
        "window_id": f"W{window_idx + 1}",
        "graph_index": graph_idx,
        "ground_truth": gt_label,
        "nodes": nodes,
        "edges": edges,
        "telemetry": {
            "num_nodes": n_nodes,
            "raw_edges": raw_edges,
            "unique_links": len(edges),
            "density": round(density, 4),
            "avg_degree": round(avg_degree, 2),
            "max_degree": max_degree,
            "new_nodes_count": new_cnt,
            "disappeared_nodes_count": gone_cnt,
            "edge_delta": edge_delta,
        },
    }


def _resolve_sequence_source(dataset: str, split: str, start_idx: int, seq_len: int):
    """Fetch graph slice and source metadata from either saved splits or uploaded CSV store."""
    if split == "uploaded":
        key = f"{dataset}:uploaded:{start_idx}"
        up = _UPLOADED_SEQUENCES.get(key)
        if not up:
            raise HTTPException(404, f"Uploaded sequence not found: {key}")
        return up["graphs"], f"uploaded://{up['filename']}", up, 0

    graphs = _load_split_graphs(dataset, split)
    if start_idx < 0 or start_idx + seq_len > len(graphs):
        raise HTTPException(
            404,
            f"Sequence [{start_idx}:{start_idx + seq_len}] out of bounds (available: {len(graphs)})",
        )
    seq = graphs[start_idx : start_idx + seq_len]
    return seq, f"data/graphs/{dataset}/{split}_graphs.pt", None, start_idx


def _build_sequence_explanation(
    verdict_label: str,
    pred_class: str,
    conf: float,
    is_unknown: bool,
    os_distance: Optional[float],
    os_threshold: Optional[float],
    gate_spatial: float,
    top_attributions: List[dict],
    seq: list,
    temporal_weights: List[float],
) -> List[str]:
    """Generate an easy, everyday-English 4-line explanation of what the graph shows."""
    pct = f"{conf * 100:.1f}%"
    total_flows = int(sum(int(g.edge_index.shape[1]) for g in seq))
    avg_hosts = int(round(sum(int(g.num_nodes) for g in seq) / max(len(seq), 1)))
    peak_win = int(np.argmax(temporal_weights)) + 1 if temporal_weights else len(seq)
    is_benign = not is_unknown and pred_class.lower() in ("benign", "normal")

    # Line 1: Plain-English verdict
    if is_unknown:
        if os_distance is not None and os_threshold and os_threshold > 0:
            ratio = os_distance / os_threshold
            dist_txt = f"it looks {ratio:.1f}x more unusual than normal traffic"
        else:
            dist_txt = f"the AI confidence was uncertain ({pct})"
        line1 = (
            f"What happened: Warning! This looks like an unseen Zero-Day attack — "
            f"{dist_txt} and does not match any known pattern."
        )
    elif is_benign:
        line1 = (
            f"What happened: This network activity is normal and safe ('{pred_class}', {pct} sure) — "
            f"no attack was found."
        )
    else:
        meaning = describe_attack_plain(pred_class)
        line1 = f"What happened: Detected a '{pred_class}' attack ({pct} sure) — {meaning}."

    # Line 2: Plain-English reasons (no ML jargon)
    friendly_top = []
    for a in top_attributions:
        txt = friendly_feature_name(a["feature"])
        if txt not in friendly_top:
            friendly_top.append(txt)
        if len(friendly_top) == 3:
            break
    top_txt = ", ".join(friendly_top) if friendly_top else "packet speed and timing"
    focus_txt = (
        "both who connected to whom and how traffic changed over time"
        if 0.35 <= gate_spatial <= 0.65
        else "which computers were overloaded"
        if gate_spatial > 0.65
        else "how traffic escalated over time"
    )
    if is_benign:
        line2 = f"Why it looks safe: Its {top_txt}, along with {focus_txt}, all look steady and normal."
    else:
        line2 = f"Why AI flagged it: Unusual {top_txt}, plus {focus_txt}, strongly pointed to suspicious activity."

    # Line 3: What happened across the 8 time windows
    line3 = (
        f"Traffic pattern: Checked {total_flows:,} connections across {len(seq)} time snapshots "
        f"(about {avg_hosts} active hosts per snapshot), with the biggest activity spike in window W{peak_win}."
    )

    # Line 4: Clear action for the user
    if is_unknown:
        line4 = (
            "What to do: Disconnect or inspect the highlighted purple hosts right away — "
            "this behaviour has never been seen before."
        )
    elif is_benign:
        line4 = "What to do: No action needed — traffic is clean and safe to allow."
    else:
        line4 = (
            f"What to do: Block the highlighted red attacking hosts and protect the targeted port "
            f"to stop this '{pred_class}' attack."
        )

    return [line1, line2, line3, line4]


@router.get("/graph/sequence/{dataset}/{split}/{start_idx}")
async def get_graph_sequence(dataset: str, split: str, start_idx: int, seq_len: int = SEQ_LEN):
    """Return full temporal sequence (W1..W8) of real graph topologies & telemetry."""
    _validate_dataset(dataset)
    meta = _load_meta(dataset)
    seq, source_file, uploaded_meta, idx_offset = _resolve_sequence_source(dataset, split, start_idx, seq_len)

    windows = []
    for i, g in enumerate(seq):
        prev_g = seq[i - 1] if i > 0 else None
        win_obj = _serialize_window(i, idx_offset + i, g, prev_g, dataset, split, meta, uploaded_meta=uploaded_meta)
        windows.append(win_obj)

    return {
        "dataset": dataset,
        "split": split,
        "start_idx": start_idx,
        "seq_len": len(seq),
        "total_nodes": sum(w["telemetry"]["num_nodes"] for w in windows),
        "total_edges": sum(w["telemetry"]["raw_edges"] for w in windows),
        "ground_truth": windows[-1]["ground_truth"],
        "source_file": source_file,
        "node_feature_dim": len(meta["feature_names"]),
        "edge_feature_dim": len(meta["edge_feature_names"]),
        "windows": windows,
    }


class AnalyzeSequenceRequest(BaseModel):
    dataset: str = "cic"
    split: str = "test"
    start_idx: int = 0
    seq_len: int = SEQ_LEN
    log_alert: bool = True


@router.post("/graph/analyze")
async def analyze_graph_sequence(req: AnalyzeSequenceRequest):
    """
    Execute real SSTG-OSXAI + OpenSetDetector inference + gradient saliency
    on an 8-window graph sequence.
    """
    _validate_dataset(req.dataset)
    meta = _load_meta(req.dataset)
    seq, _src, _up_meta, _offset = _resolve_sequence_source(req.dataset, req.split, req.start_idx, req.seq_len)

    model, ckpt, detector = _load_sstg_and_detector(req.dataset)
    label_names = [n.replace("\ufffd", "-") for n in ckpt["label_names"]]

    t0 = time.perf_counter()

    # Encode T steps; track per-window embedding norms for temporal insight
    step_embs = []
    with torch.no_grad():
        for g in seq[:-1]:
            b = Batch.from_data_list([g])
            emb, _ = model.encoder(b.x, b.edge_index, b.edge_attr, b.batch)
            step_embs.append(emb)

    # Last step requires grad on x for real node + feature gradient attribution (M8)
    last_g = seq[-1].clone()
    last_x = last_g.x.clone().detach().requires_grad_(True)
    last_batch = Batch(
        x=last_x,
        edge_index=last_g.edge_index,
        edge_attr=last_g.edge_attr,
        batch=torch.zeros(last_g.num_nodes, dtype=torch.long),
    )

    last_emb, _ = model.encoder(last_batch.x, last_batch.edge_index, last_batch.edge_attr, last_batch.batch)
    sequences = torch.stack(step_embs + [last_emb], dim=1)  # [1, T, d_model]

    # Run temporal + fusion + classifier heads
    temporal_emb, seq_out = model.temporal(sequences)
    h_fused = model.fusion(last_emb, temporal_emb)
    logits, features = model.head(h_fused)

    probs = torch.softmax(logits, dim=-1).squeeze(0)
    pred_idx = int(probs.argmax().item())
    conf = float(probs[pred_idx].item())
    pred_class = label_names[pred_idx] if pred_idx < len(label_names) else f"Class {pred_idx}"

    # Real gradient x input attribution on the final graph nodes
    model.zero_grad()
    logits[0, pred_idx].backward()
    grad = last_x.grad.detach() if last_x.grad is not None else torch.zeros_like(last_x)
    node_saliency = (grad * last_x.detach()).abs().sum(dim=1)
    if float(node_saliency.max()) > 0:
        node_saliency = node_saliency / node_saliency.max()
    node_scores = [round(float(v), 4) for v in node_saliency.numpy()]

    feat_attr = (grad * last_x.detach()).abs().mean(dim=0).numpy()
    top_f_idx = np.argsort(feat_attr)[::-1][:8]
    feature_names = meta["feature_names"]
    top_attributions = [
        {"feature": feature_names[i], "importance": round(float(feat_attr[i]), 5)}
        for i in top_f_idx
        if i < len(feature_names)
    ]

    # Temporal window contribution scores from Transformer output norms
    win_norms = seq_out.detach().squeeze(0).norm(dim=1).numpy()
    win_max = float(win_norms.max()) if float(win_norms.max()) > 0 else 1.0
    temporal_weights = [round(float(w / win_max), 4) for w in win_norms]

    # Gate activation balance (spatial vs temporal weight in M5)
    with torch.no_grad():
        s_proj = model.fusion.proj_spatial(last_emb.detach())
        t_proj = model.fusion.proj_temporal(temporal_emb.detach())
        gate = model.fusion.gate(torch.cat([s_proj, t_proj], dim=1)).mean().item()

    # M7 Open-Set Prototype Detection
    is_unknown = False
    novelty_score = round(1.0 - conf, 4)
    os_distance = None
    os_threshold = None
    if detector is not None and getattr(detector, "fitted", False):
        os_out = detector(features.detach(), logits.detach())
        is_unknown = bool(os_out["is_unknown"][0].item())
        novelty_score = round(float(os_out["novelty_score"][0].item()), 4)
        os_distance = round(float(detector.compute_distances(features.detach())[0].item()), 4)
        os_threshold = round(float(detector.threshold), 4)

    ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Top-3 class probabilities
    top3_idx = torch.topk(probs, k=min(3, len(label_names))).indices.tolist()
    top_classes = [
        {"class": label_names[i], "probability": round(float(probs[i].item()), 4)}
        for i in top3_idx
    ]

    verdict_label = "UNKNOWN (ZERO-DAY)" if is_unknown else pred_class
    if req.log_alert and (is_unknown or pred_class.lower() not in ("benign", "normal")):
        add_alert(
            traffic_type=verdict_label,
            is_zero_day=is_unknown,
            novelty_score=novelty_score,
            source=f"SSTG-OSXAI/{req.dataset.upper()}",
            confidence=round(conf, 4),
        )
    if req.log_alert:
        add_history({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "predicted_class": verdict_label,
            "confidence": round(conf, 4),
            "is_unknown": is_unknown,
            "model": "sstg-osxai",
            "dataset": req.dataset,
        })

    summary_lines = _build_sequence_explanation(
        verdict_label=verdict_label,
        pred_class=pred_class,
        conf=conf,
        is_unknown=is_unknown,
        os_distance=os_distance,
        os_threshold=os_threshold,
        gate_spatial=float(gate),
        top_attributions=top_attributions,
        seq=seq,
        temporal_weights=temporal_weights,
    )

    return {
        "dataset": req.dataset,
        "split": req.split,
        "start_idx": req.start_idx,
        "predicted_class": pred_class,
        "verdict": verdict_label,
        "confidence": round(conf, 4),
        "is_unknown": is_unknown,
        "novelty_score": novelty_score,
        "open_set_distance": os_distance,
        "open_set_threshold": os_threshold,
        "spatial_gate_weight": round(float(gate), 4),
        "temporal_gate_weight": round(1.0 - float(gate), 4),
        "temporal_window_weights": temporal_weights,
        "node_saliency": node_scores,
        "top_attributions": top_attributions,
        "top_classes": top_classes,
        "summary_lines": summary_lines,
        "inference_time_ms": ms,
        "pipeline_trace": [
            {"stage": "Traffic Graph Construction", "module": "M1", "status": "DONE", "detail": f"{len(seq)} windows"},
            {"stage": "Spatial Analysis", "module": "M2 EC-GAT", "status": "DONE", "detail": f"{seq[-1].num_nodes} nodes"},
            {"stage": "Temporal Analysis", "module": "M4 Transformer", "status": "DONE", "detail": f"T={len(seq)} seq"},
            {"stage": "Decision Fusion", "module": "M5 Gate", "status": "DONE", "detail": f"g={gate:.2f}"},
            {"stage": "Threat Classification", "module": "M6 Head", "status": "DONE", "detail": pred_class},
            {"stage": "Novelty Detection", "module": "M7 Open-Set", "status": "DONE", "detail": f"d={os_distance}"},
            {"stage": "Explainability", "module": "M8 Attribution", "status": "DONE", "detail": f"{len(top_attributions)} feats"},
        ],
    }


@router.post("/graph/upload")
async def upload_csv_to_graph(file: UploadFile = File(...), dataset: str = "cic"):
    """
    Upload any traffic CSV file, convert it into 8 temporal PyG graph windows,
    run real SSTG-OSXAI + OpenSetDetector analysis, and return topology + explanation.
    """
    _validate_dataset(dataset)
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    if len(df) == 0:
        raise HTTPException(400, "Uploaded CSV is empty")

    seq_key = build_uploaded_sequence(df, file.filename, dataset=dataset)
    _, split, idx_str = seq_key.split(":")
    idx = int(idx_str)

    seq_resp = await get_graph_sequence(dataset=dataset, split=split, start_idx=idx, seq_len=SEQ_LEN)
    analysis_resp = await analyze_graph_sequence(
        AnalyzeSequenceRequest(dataset=dataset, split=split, start_idx=idx, seq_len=SEQ_LEN, log_alert=True)
    )
    return {
        "sequence_key": seq_key,
        "sequence": seq_resp,
        "analysis": analysis_resp,
    }
