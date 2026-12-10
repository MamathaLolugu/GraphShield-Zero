"""
GraphShield-Zero — Module M1: Graph Builder
============================================
Converts preprocessed network flow records into PyTorch Geometric
Data objects (graphs) using sliding time windows.

Beginner Explanation
--------------------
Think of network traffic as a series of conversations between computers.
Each computer is a NODE in our graph.
Each flow (connection) between two computers is an EDGE.
We group flows into time windows (e.g. 500 flows at a time) and build
one graph per window. The model then looks at multiple consecutive graphs
to understand how the network behaves over time.

CIC-IDS2017 Node Proxy
-----------------------
The ML CSV files don't contain raw IP addresses. Instead we use:
  - Destination Port (binned into service categories) as the "destination node"
  - A flow cluster ID derived from similar feature patterns as the "source node"
This gives a consistent, reproducible graph structure without IP addresses.

UNSW-NB15 Node Proxy
---------------------
Uses proto + service string as a node identifier.
Both src and dst are encoded as categorical node types.
"""

import sys
import json
import logging
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

log = logging.getLogger(__name__)

# ── Port → service category mapping ─────────────────────────────────────────
PORT_BINS = [0, 1023, 49151, 65535]
PORT_LABELS = [0, 1, 2]   # well-known, registered, dynamic


def port_to_node(port: float) -> int:
    """Map a destination port number to a service category node ID."""
    if pd.isna(port) or port < 0:
        return 0
    p = int(port)
    if p <= 1023:
        return p % 100          # well-known ports → 0..99
    elif p <= 49151:
        return 100 + (p % 100)  # registered ports → 100..199
    else:
        return 200              # ephemeral/dynamic → node 200


def build_node_features(df_window: pd.DataFrame, feature_cols: List[str]) -> Tuple[torch.Tensor, dict]:
    """
    Aggregate flow features per unique node.
    Each node's feature vector = mean of all flow features where that node appears.

    Returns: Tensor of shape [num_nodes, num_features], node_index dict
    """
    src_vals = df_window["_src_node"].to_numpy()
    dst_vals = df_window["_dst_node"].to_numpy()
    node_ids = sorted(set(np.unique(src_vals).tolist() + np.unique(dst_vals).tolist()))
    node_index = {n: i for i, n in enumerate(node_ids)}

    num_nodes = len(node_ids)
    num_feats = len(feature_cols)
    node_feat = np.zeros((num_nodes, num_feats), dtype=np.float32)
    node_cnt  = np.zeros(num_nodes, dtype=np.float32)

    src_idx = np.array([node_index[n] for n in src_vals], dtype=np.int64)
    dst_idx = np.array([node_index[n] for n in dst_vals], dtype=np.int64)
    feats   = df_window[feature_cols].to_numpy(dtype=np.float32)

    # Accumulate source and destination node features identically to row-wise iteration
    np.add.at(node_feat, src_idx, feats)
    np.add.at(node_cnt,  src_idx, 1.0)
    np.add.at(node_feat, dst_idx, feats)
    np.add.at(node_cnt,  dst_idx, 1.0)

    # Avoid division by zero
    node_cnt = np.maximum(node_cnt, 1.0)
    node_feat = node_feat / node_cnt[:, None]

    return torch.tensor(node_feat, dtype=torch.float32), node_index


def build_edge_index_and_attr(
    df_window: pd.DataFrame,
    node_index: dict,
    edge_feature_cols: List[str],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Build edge_index (COO format) and edge_attr from flows.

    edge_index: shape [2, num_edges]  — (src_nodes, dst_nodes)
    edge_attr:  shape [num_edges, num_edge_features]
    """
    src_vals = df_window["_src_node"].to_numpy()
    dst_vals = df_window["_dst_node"].to_numpy()
    src_list = [node_index.get(n) for n in src_vals]
    dst_list = [node_index.get(n) for n in dst_vals]
    valid_mask = np.array([(s is not None and d is not None) for s, d in zip(src_list, dst_list)], dtype=bool)

    if not valid_mask.any():
        return None, None

    src_arr = np.array([s for s, m in zip(src_list, valid_mask) if m], dtype=np.int64)
    dst_arr = np.array([d for d, m in zip(dst_list, valid_mask) if m], dtype=np.int64)
    attr_arr = df_window[edge_feature_cols].to_numpy(dtype=np.float32)[valid_mask]

    edge_index = torch.from_numpy(np.stack([src_arr, dst_arr], axis=0))
    edge_attr  = torch.from_numpy(np.ascontiguousarray(attr_arr))

    return edge_index, edge_attr


def majority_label(df_window: pd.DataFrame, label_col: str = "label_encoded") -> int:
    """Return the most common label in the window (used as window-level label)."""
    if label_col not in df_window.columns:
        return -1
    counts = df_window[label_col].value_counts()
    return int(counts.index[0])


# ── Main builder: CIC-IDS2017 ────────────────────────────────────────────────
def build_cicids_graphs(
    csv_path: Path,
    feature_names_path: Path,
    window_size: int = 500,
    min_edges: int = 5,
    max_graphs: Optional[int] = None,
) -> List[Data]:
    """
    Load a preprocessed CIC-IDS2017 CSV and convert into a list of
    PyTorch Geometric Data objects (one per time window).

    Args:
        csv_path:           Path to train.csv / val.csv / test.csv
        feature_names_path: Path to feature_names.json
        window_size:        Number of flows per graph window
        min_edges:          Skip windows with fewer edges than this
        max_graphs:         Limit total graphs (for quick testing)

    Returns:
        List of torch_geometric.data.Data objects
    """
    log.info(f"Building CIC-IDS2017 graphs from {csv_path.name}  ...")

    df = pd.read_csv(csv_path, low_memory=False)
    with open(feature_names_path) as f:
        feature_cols = json.load(f)

    # Only keep cols present in this CSV
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Edge attribute cols = first 10 features (flow statistics)
    edge_feature_cols = feature_cols[:10]

    # Assign source & destination node proxies
    # src_node: row index bin (simulates "source host cluster")
    # dst_node: destination port bucket (simulates "service endpoint")
    df["_src_node"] = (df.index // 10) % 100     # 100 source clusters
    if "destination_port" in df.columns:
        df["_dst_node"] = df["destination_port"].apply(port_to_node)
    else:
        df["_dst_node"] = 200   # fallback: single destination bucket

    graphs = []
    num_windows = len(df) // window_size

    for i in range(num_windows):
        if max_graphs and len(graphs) >= max_graphs:
            break

        start = i * window_size
        end   = start + window_size
        window_df = df.iloc[start:end].copy()

        # Build node features
        node_x, node_index = build_node_features(window_df, feature_cols)

        # Build edges
        edge_index, edge_attr = build_edge_index_and_attr(
            window_df, node_index, edge_feature_cols
        )

        if edge_index is None or edge_index.shape[1] < min_edges:
            continue

        # Window-level label
        y = majority_label(window_df)

        graph = Data(
            x          = node_x,
            edge_index = edge_index,
            edge_attr  = edge_attr,
            y          = torch.tensor([y], dtype=torch.long),
            num_nodes  = node_x.shape[0],
        )
        graphs.append(graph)

    log.info(f"  Built {len(graphs)} graphs from {len(df):,} flows  "
             f"(window={window_size}, min_edges={min_edges})")
    return graphs


# ── Main builder: UNSW-NB15 ──────────────────────────────────────────────────
def build_unsw_graphs(
    csv_path: Path,
    feature_names_path: Path,
    window_size: int = 200,
    min_edges: int = 3,
    max_graphs: Optional[int] = None,
) -> List[Data]:
    """
    Load a preprocessed UNSW-NB15 CSV and convert to graphs.
    Uses row-index bins as node proxies (similar to CIC approach).
    """
    log.info(f"Building UNSW-NB15 graphs from {csv_path.name}  ...")

    df = pd.read_csv(csv_path, low_memory=False)
    with open(feature_names_path) as f:
        feature_cols = json.load(f)
    feature_cols    = [c for c in feature_cols if c in df.columns]
    edge_feature_cols = feature_cols[:8]

    # Node proxy: protocol type encoded as a node category
    df["_src_node"] = (df.index // 5)  % 50       # 50 source clusters
    df["_dst_node"] = 50 + (df.index % 20)        # 20 service clusters

    graphs = []
    num_windows = len(df) // window_size

    for i in range(num_windows):
        if max_graphs and len(graphs) >= max_graphs:
            break

        start    = i * window_size
        window_df = df.iloc[start : start + window_size].copy()

        node_x, node_index = build_node_features(window_df, feature_cols)
        edge_index, edge_attr = build_edge_index_and_attr(
            window_df, node_index, edge_feature_cols
        )

        if edge_index is None or edge_index.shape[1] < min_edges:
            continue

        y = majority_label(window_df)

        graph = Data(
            x          = node_x,
            edge_index = edge_index,
            edge_attr  = edge_attr,
            y          = torch.tensor([y], dtype=torch.long),
            num_nodes  = node_x.shape[0],
        )
        graphs.append(graph)

    log.info(f"  Built {len(graphs)} graphs from {len(df):,} flows  "
             f"(window={window_size}, min_edges={min_edges})")
    return graphs


# ── Save / Load helpers ──────────────────────────────────────────────────────
def save_graphs(graphs: List[Data], save_path: Path) -> None:
    """Save a list of PyG Data objects using torch.save."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, save_path)
    log.info(f"Saved {len(graphs)} graphs → {save_path}")


def load_graphs(load_path: Path) -> List[Data]:
    """Load previously saved graphs."""
    graphs = torch.load(load_path, weights_only=False)
    log.info(f"Loaded {len(graphs)} graphs from {load_path}")
    return graphs
