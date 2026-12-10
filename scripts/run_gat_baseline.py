"""
GraphShield-Zero — Phase 5B: Standalone EC-GAT Baseline
========================================================
Trains the Edge-Conditioned Graph Attention Network (EC-GAT) alone —
without the temporal transformer or contrastive pretraining.

This gives us a "graph-only" baseline to compare with the full SSTG-OSXAI model.

Beginner Explanation
--------------------
Before we build our fancy full model (which has 8 modules), we first train
just the graph part (EC-GAT). This tells us:
  "How much does the temporal transformer / contrastive pretraining ADD?"
If EC-GAT gets F1=0.90, and the full model gets F1=0.95, the extra modules
are justified.

Usage:
    conda activate graphshield
    python scripts/run_gat_baseline.py --dataset cic --epochs 30
    python scripts/run_gat_baseline.py --dataset unsw --epochs 30
"""

import sys
import json
import time
import pickle
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as GeoDataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG
from app.models.ec_gat import EdgeConditionedGAT, ECGAT
from app.graph.graph_builder import load_graphs

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

RESULTS_DIR = ROOT / "experiments" / "baselines"
MODELS_DIR  = CFG.baseline_models
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Simple classifier head on top of EC-GAT ──────────────────────────────────

class GATClassifier(nn.Module):
    """
    EC-GAT encoder + linear classification head.

    Beginner Explanation: EC-GAT reads the graph and produces a single
    vector (embedding) for the whole graph. This vector then goes into
    a linear layer to predict the attack class.
    """
    def __init__(self, node_features: int, edge_features: int,
                 hidden_dim: int, num_classes: int):
        super().__init__()
        self.gat = ECGAT(
            node_in_dim   = node_features,
            edge_in_dim   = edge_features,
            hidden_dim    = hidden_dim,
            out_dim       = hidden_dim,
            num_heads     = 4,
            num_layers    = 2,
            dropout       = 0.2,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, data):
        graph_emb = self.gat(data)   # shape: [batch_size, hidden_dim] via ECGAT wrapper
        return self.classifier(graph_emb)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        # Skip windows where the label is -1 (unknown / unencodable)
        if batch.y.min() < 0:
            mask = batch.y >= 0
            if mask.sum() == 0:
                continue
        optimizer.zero_grad()
        logits = model(batch)
        # Only compute loss for valid labels
        valid = batch.y >= 0
        loss = loss_fn(logits[valid], batch.y[valid])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        preds  = logits.argmax(dim=-1).cpu().numpy()
        labels = batch.y.cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    # Filter unknown labels
    valid = y_true >= 0
    return y_true[valid], y_pred[valid]


# ── Main ──────────────────────────────────────────────────────────────────────

def run_gat_baseline(dataset: str = "cic", epochs: int = 30,
                     hidden_dim: int = 128, batch_size: int = 32):
    log.info(f"\n{'#'*60}")
    log.info(f"  PHASE 5B — EC-GAT Baseline  ({dataset.upper()})")
    log.info(f"{'#'*60}\n")

    device = torch.device("cpu")
    graphs_dir = ROOT / "data" / "graphs" / dataset

    # ── Load graphs ───────────────────────────────────────────────────────────
    log.info("Loading graph splits …")
    train_graphs = load_graphs(graphs_dir / "train_graphs.pt")
    val_graphs   = load_graphs(graphs_dir / "val_graphs.pt")
    test_graphs  = load_graphs(graphs_dir / "test_graphs.pt")
    log.info(f"  Train: {len(train_graphs)} graphs | Val: {len(val_graphs)} | Test: {len(test_graphs)}")

    if len(train_graphs) == 0:
        log.error("No graphs found! Run run_graph_builder.py first.")
        return

    # ── Determine feature dimensions from first graph ─────────────────────────
    sample = train_graphs[0]
    node_feat_dim = sample.x.shape[1]  if sample.x  is not None else 1
    edge_feat_dim = sample.edge_attr.shape[1] if sample.edge_attr is not None else 1
    log.info(f"  Node features: {node_feat_dim} | Edge features: {edge_feat_dim}")

    # ── Load label encoder ────────────────────────────────────────────────────
    if dataset == "cic":
        le_path = CFG.cic_processed / "label_encoder.pkl"
    else:
        le_path = CFG.unsw_processed / "label_encoder.pkl"

    with open(le_path, "rb") as f:
        le = pickle.load(f)
    num_classes = len(le.classes_)
    label_names = list(le.classes_)
    log.info(f"  Classes ({num_classes}): {label_names}")

    # ── Compute class weights for imbalanced data ─────────────────────────────
    all_labels = np.array([g.y.item() for g in train_graphs if g.y.item() >= 0])
    unique_labs, counts = np.unique(all_labels, return_counts=True)
    weights = np.ones(num_classes)
    for lab, cnt in zip(unique_labs, counts):
        weights[lab] = 1.0 / cnt
    weights = weights / weights.sum() * num_classes
    class_weights = torch.tensor(weights, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # ── Build data loaders ────────────────────────────────────────────────────
    train_loader = GeoDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader   = GeoDataLoader(val_graphs,   batch_size=batch_size, shuffle=False)
    test_loader  = GeoDataLoader(test_graphs,  batch_size=batch_size, shuffle=False)

    # ── Build model ───────────────────────────────────────────────────────────
    model = GATClassifier(
        node_features = node_feat_dim,
        edge_features = edge_feat_dim,
        hidden_dim    = hidden_dim,
        num_classes   = num_classes,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_f1   = 0.0
    best_ckpt     = MODELS_DIR / f"{dataset}_gat_best.pt"
    history       = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()

        y_true_v, y_pred_v = evaluate_loader(model, val_loader, device)
        val_f1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        val_acc = accuracy_score(y_true_v, y_pred_v)

        history.append({"epoch": epoch, "loss": round(loss, 4),
                        "val_macro_f1": round(val_f1, 4), "val_acc": round(val_acc, 4)})

        log.info(f"  Epoch {epoch:3d}/{epochs} | loss={loss:.4f} | "
                 f"val_macro_f1={val_f1:.4f} | val_acc={val_acc:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_ckpt)
            log.info(f"    ✅ New best val F1={val_f1:.4f} — checkpoint saved")

    train_time = time.time() - t_start

    # ── Test evaluation (best checkpoint) ─────────────────────────────────────
    log.info(f"\nLoading best checkpoint (val_F1={best_val_f1:.4f}) for test eval …")
    model.load_state_dict(torch.load(best_ckpt, map_location="cpu"))

    y_true_t, y_pred_t = evaluate_loader(model, test_loader, device)
    present_labels = sorted(np.unique(y_true_t).tolist())
    present_names  = [label_names[i] for i in present_labels]

    acc     = accuracy_score(y_true_t, y_pred_t)
    mac_f1  = f1_score(y_true_t, y_pred_t, average="macro",    zero_division=0, labels=present_labels)
    bal_acc = balanced_accuracy_score(y_true_t, y_pred_t)
    wt_f1   = f1_score(y_true_t, y_pred_t, average="weighted", zero_division=0, labels=present_labels)
    report  = classification_report(
        y_true_t, y_pred_t,
        labels=present_labels, target_names=present_names,
        zero_division=0, output_dict=True
    )

    result = {
        "model":             "EC-GAT (graph-only)",
        "dataset":           dataset,
        "accuracy":          round(acc,     4),
        "macro_f1":          round(mac_f1,  4),
        "balanced_accuracy": round(bal_acc, 4),
        "weighted_f1":       round(wt_f1,   4),
        "train_time_sec":    round(train_time, 2),
        "num_params":        n_params,
        "per_class_f1":      {k: round(v["f1-score"], 4)
                              for k, v in report.items()
                              if isinstance(v, dict) and "f1-score" in v},
        "training_history":  history,
    }

    log.info(f"\n{'='*55}")
    log.info(f"  EC-GAT BASELINE RESULTS ({dataset.upper()})")
    log.info(f"{'='*55}")
    log.info(f"  Accuracy         : {acc:.4f}")
    log.info(f"  Macro F1         : {mac_f1:.4f}  ← main metric")
    log.info(f"  Balanced Accuracy: {bal_acc:.4f}")
    log.info(f"  Weighted F1      : {wt_f1:.4f}")
    log.info(f"  Train time       : {train_time:.1f}s")
    log.info(f"{'='*55}")

    out_path = RESULTS_DIR / f"{dataset}_gat_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"Results saved → {out_path}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    choices=["cic", "unsw"], default="cic")
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    run_gat_baseline(
        dataset    = args.dataset,
        epochs     = args.epochs,
        hidden_dim = args.hidden_dim,
        batch_size = args.batch_size,
    )
