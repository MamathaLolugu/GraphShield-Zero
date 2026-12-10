"""
GraphShield-Zero — Phase 7: Full SSTG-OSXAI Training
======================================================
Trains the complete GraphShield-Zero model (M2+M3+M4+M5+M6) using the
existing SSTGModel defined in backend/app/models/gated_fusion.py.

Architecture flow:
  Graph sequence [t-7, t-6, ..., t]
      ↓ EC-GAT (M2) encodes EACH graph → [B, seq_len, d_model]
      ↓ Temporal Transformer (M4) → temporal_emb [B, d_model]
      ↓ Gated Fusion (M5) fuses graph + temporal → [B, fusion_dim]
      ↓ Classification Head (M6) → logits [B, num_classes]

Beginner Explanation
--------------------
We already trained the EC-GAT alone in Phase 5B (baseline).
Now we add the Temporal Transformer and Gated Fusion on top.

The key insight: instead of looking at ONE graph at a time, we look at a
SEQUENCE of 8 consecutive graphs. The Temporal Transformer learns patterns
like "first saw port-scanning, THEN saw brute-force" — the ORDER matters
and reveals multi-stage attacks that single-graph models miss.

Usage:
    conda activate graphshield
    python scripts/run_graphshield_training.py --dataset cic --epochs 40
    python scripts/run_graphshield_training.py --dataset cic --no_pretrain --epochs 40
"""

import sys
import json
import time
import pickle
import logging
import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG
from app.models.ec_gat import EdgeConditionedGAT
from app.models.temporal_transformer import TemporalTransformer
from app.models.gated_fusion import GatedFusion, ClassificationHead, SSTGModel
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

MODELS_DIR  = ROOT / "models" / "graphshield"
RESULTS_DIR = ROOT / "experiments"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Sequence dataset ──────────────────────────────────────────────────────────

class GraphSequenceDataset(torch.utils.data.Dataset):
    """
    Groups consecutive graphs into sliding-window sequences of length seq_len.

    For each sequence, we also keep the LAST graph as the "current" graph
    for the spatial encoder, and collect labels from that last graph.

    Example with seq_len=4:
      Sequence 1: graphs [0,1,2,3] → current=graph_3, label=graph_3.y
      Sequence 2: graphs [1,2,3,4] → current=graph_4, label=graph_4.y
    """
    def __init__(self, graphs: List[Data], seq_len: int = 8, stride: int = 1):
        self.graphs  = graphs
        self.seq_len = seq_len
        self.indices = list(range(0, len(graphs) - seq_len + 1, stride))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start  = self.indices[idx]
        seq    = self.graphs[start: start + self.seq_len]
        label  = seq[-1].y.item() if seq[-1].y is not None else -1
        return seq, label


def collate_fn(batch):
    """
    Custom collate: returns a list-of-batches (one per timestep) and labels.

    Returns:
        batched_steps: list of T PyG Batch objects, each containing B graphs
        labels:        [B] long tensor
    """
    seqs, labels = zip(*batch)
    T = len(seqs[0])
    batched_steps = []
    for t in range(T):
        step_graphs = [seqs[b][t] for b in range(len(seqs))]
        batched_steps.append(Batch.from_data_list(step_graphs))
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    return batched_steps, labels_tensor


# ── Build sequences tensor from batched steps ─────────────────────────────────

def encode_sequence(encoder: EdgeConditionedGAT,
                    batched_steps: List[Batch],
                    device: torch.device) -> tuple:
    """
    Run EC-GAT on each time-step batch and stack into sequence tensor.

    Args:
        encoder:       The EC-GAT encoder (M2)
        batched_steps: List of T PyG Batch objects, each shape [B graphs]
        device:        torch device

    Returns:
        sequences:     [B, T, d_model] — sequence of graph embeddings
        last_batch:    PyG Batch of the LAST time step (for spatial encoding)
    """
    embeddings = []
    for step_batch in batched_steps:
        step_batch = step_batch.to(device)
        graph_emb, _ = encoder(
            step_batch.x, step_batch.edge_index,
            step_batch.edge_attr, step_batch.batch
        )  # [B, d_model]
        embeddings.append(graph_emb)

    sequences  = torch.stack(embeddings, dim=1)   # [B, T, d_model]
    last_batch = batched_steps[-1].to(device)
    return sequences, last_batch


# ── Training / evaluation loops ───────────────────────────────────────────────

def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for batched_steps, labels in loader:
        labels = labels.to(device)
        valid  = labels >= 0
        if valid.sum() == 0 or labels.shape[0] < 2:
            continue

        sequences, last_batch = encode_sequence(model.encoder, batched_steps, device)
        logits, features, _, _ = model(last_batch, sequences)   # [B, C]

        loss = loss_fn(logits[valid], labels[valid])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    all_preds, all_labels, all_feats = [], [], []
    for batched_steps, labels in loader:
        labels   = labels.to(device)
        sequences, last_batch = encode_sequence(model.encoder, batched_steps, device)
        logits, features, _, _ = model(last_batch, sequences)
        preds = logits.argmax(dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_feats.append(features.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    feats  = np.vstack(all_feats)
    valid  = y_true >= 0
    return y_true[valid], y_pred[valid], feats[valid], y_true[valid]


# ── Main ──────────────────────────────────────────────────────────────────────

def run_training(dataset: str = "cic", epochs: int = 40,
                 hidden_dim: int = 128, seq_len: int = 8,
                 batch_size: int = 16, lr: float = 3e-4,
                 no_pretrain: bool = False, stride: int = 1):

    log.info(f"\n{'#'*65}")
    log.info(f"  PHASE 7 — Full SSTG-OSXAI Training  ({dataset.upper()})")
    log.info(f"{'#'*65}\n")

    device = torch.device("cpu")
    graphs_dir = ROOT / "data" / "graphs" / dataset

    # ── Load graphs ───────────────────────────────────────────────────────────
    for split in ("train", "val", "test"):
        p = graphs_dir / f"{split}_graphs.pt"
        if not p.exists():
            log.error(f"Missing: {p} — run run_graph_builder.py first.")
            return

    log.info("Loading graph splits …")
    train_graphs = load_graphs(graphs_dir / "train_graphs.pt")
    val_graphs   = load_graphs(graphs_dir / "val_graphs.pt")
    test_graphs  = load_graphs(graphs_dir / "test_graphs.pt")
    log.info(f"  Train: {len(train_graphs)} | Val: {len(val_graphs)} | Test: {len(test_graphs)}")

    # ── Feature dims ──────────────────────────────────────────────────────────
    sample = train_graphs[0]
    node_feat_dim = sample.x.shape[1]  if sample.x  is not None else 1
    edge_feat_dim = (sample.edge_attr.shape[1]
                     if sample.edge_attr is not None else 1)

    # ── Label info ────────────────────────────────────────────────────────────
    le_path = CFG.cic_processed / "label_encoder.pkl" if dataset == "cic" \
              else CFG.unsw_processed / "label_encoder.pkl"
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    num_classes = len(le.classes_)
    label_names = list(le.classes_)
    log.info(f"  Classes ({num_classes}): {label_names}")

    # ── Build encoder (EC-GAT / M2) ───────────────────────────────────────────
    encoder = EdgeConditionedGAT(
        in_channels = node_feat_dim,
        edge_dim    = edge_feat_dim,
        hidden_dim  = hidden_dim,
        out_dim     = hidden_dim,
        num_heads   = 4,
        num_layers  = 2,
        dropout     = 0.2,
    )

    # ── Load pretrained encoder weights ───────────────────────────────────────
    pretrain_ckpt = MODELS_DIR / f"{dataset}_pretrained_ecgat.pt"
    if not no_pretrain and pretrain_ckpt.exists():
        log.info(f"Loading pretrained EC-GAT encoder: {pretrain_ckpt}")
        state = torch.load(pretrain_ckpt, map_location="cpu")
        missing, unexpected = encoder.load_state_dict(state, strict=False)
        if missing:
            log.warning(f"  Missing keys: {missing[:5]}")
        log.info("  ✅ Pretrained encoder weights loaded")
    else:
        if not no_pretrain:
            log.warning("  Pretrained checkpoint not found — training from scratch.")
            log.warning("  Run run_pretraining.py first for best results.")
        else:
            log.info("  Training from scratch (--no_pretrain flag set)")

    # ── Build full SSTG model ─────────────────────────────────────────────────
    model = SSTGModel(
        encoder    = encoder,
        d_model    = hidden_dim,
        n_heads    = 4,
        n_layers   = 2,
        d_ff       = hidden_dim * 4,
        max_seq    = seq_len,
        fusion_dim = hidden_dim,
        n_classes  = num_classes,
        dropout    = 0.2,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  SSTG model parameters: {n_params:,}")

    # ── Class weights ─────────────────────────────────────────────────────────
    all_labs = np.array([g.y.item() for g in train_graphs
                         if g.y is not None and g.y.item() >= 0])
    unique_l, counts = np.unique(all_labs, return_counts=True)
    weights = np.ones(num_classes)
    for lab, cnt in zip(unique_l, counts):
        weights[lab] = 1.0 / cnt
    weights = weights / weights.sum() * num_classes
    class_weights = torch.tensor(weights, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # ── Build sequence datasets ────────────────────────────────────────────────
    train_ds = GraphSequenceDataset(train_graphs, seq_len=seq_len, stride=stride)
    val_ds   = GraphSequenceDataset(val_graphs,   seq_len=seq_len, stride=1)
    test_ds  = GraphSequenceDataset(test_graphs,  seq_len=seq_len, stride=1)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    log.info(f"  Sequences — Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # ── Optimizer (lower LR for pretrained encoder) ───────────────────────────
    encoder_params = list(model.encoder.parameters())
    new_params = (list(model.temporal.parameters()) +
                  list(model.fusion.parameters()) +
                  list(model.head.parameters()))
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": lr * 0.1},
        {"params": new_params,     "lr": lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_f1 = -1.0
    best_ckpt   = MODELS_DIR / f"{dataset}_graphshield.pt"
    history     = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()

        y_true_v, y_pred_v, _, _ = evaluate_loader(model, val_loader, device)
        val_f1  = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)
        val_acc = accuracy_score(y_true_v, y_pred_v)

        history.append({"epoch": epoch, "loss": round(loss, 4),
                        "val_macro_f1": round(val_f1, 4), "val_acc": round(val_acc, 4)})
        log.info(f"  Epoch {epoch:3d}/{epochs} | loss={loss:.4f} | "
                 f"val_macro_f1={val_f1:.4f} | val_acc={val_acc:.4f}")

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state":    model.state_dict(),
                "node_feat_dim":  node_feat_dim,
                "edge_feat_dim":  edge_feat_dim,
                "hidden_dim":     hidden_dim,
                "num_classes":    num_classes,
                "seq_len":        seq_len,
                "label_names":    label_names,
                "epoch":          epoch,
                "val_macro_f1":   val_f1,
            }, best_ckpt)
            log.info(f"    ✅ New best val F1={val_f1:.4f} — checkpoint saved")

    train_time = time.time() - t_start

    # ── Test evaluation ───────────────────────────────────────────────────────
    log.info(f"\nLoading best checkpoint for test evaluation …")
    ckpt = torch.load(best_ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])

    y_true_t, y_pred_t, train_embs_t, train_labs_t = evaluate_loader(
        model, test_loader, device
    )
    present_labels = sorted(np.unique(y_true_t).tolist())
    present_names  = [label_names[i] for i in present_labels]

    acc     = accuracy_score(y_true_t, y_pred_t)
    mac_f1  = f1_score(y_true_t, y_pred_t, average="macro",    zero_division=0, labels=present_labels)
    bal_acc = balanced_accuracy_score(y_true_t, y_pred_t)
    wt_f1   = f1_score(y_true_t, y_pred_t, average="weighted", zero_division=0, labels=present_labels)
    report  = classification_report(
        y_true_t, y_pred_t, labels=present_labels, target_names=present_names,
        zero_division=0, output_dict=True,
    )

    result = {
        "model":             "SSTG-OSXAI (full)",
        "dataset":           dataset,
        "pretrained":        not no_pretrain,
        "accuracy":          round(acc,     4),
        "macro_f1":          round(mac_f1,  4),
        "balanced_accuracy": round(bal_acc, 4),
        "weighted_f1":       round(wt_f1,   4),
        "train_time_sec":    round(train_time, 2),
        "num_params":        n_params,
        "best_val_macro_f1": round(best_val_f1, 4),
        "per_class_f1":      {k: round(v["f1-score"], 4)
                              for k, v in report.items()
                              if isinstance(v, dict) and "f1-score" in v},
        "training_history":  history,
    }

    log.info(f"\n{'='*55}")
    log.info(f"  SSTG-OSXAI RESULTS  ({dataset.upper()})")
    log.info(f"{'='*55}")
    log.info(f"  Accuracy         : {acc:.4f}")
    log.info(f"  Macro F1         : {mac_f1:.4f}  ← main metric")
    log.info(f"  Balanced Accuracy: {bal_acc:.4f}")
    log.info(f"  Weighted F1      : {wt_f1:.4f}")
    log.info(f"  Train time       : {train_time:.1f}s")
    log.info(f"{'='*55}\n")

    # ── Extract training embeddings for open-set prototype computation ─────────
    log.info("Extracting training embeddings for open-set calibration …")
    _, _, tr_embs, tr_labs = evaluate_loader(model, train_loader, device)
    emb_path = MODELS_DIR / f"{dataset}_train_embeddings.npz"
    np.savez(emb_path, embeddings=tr_embs, labels=tr_labs)
    log.info(f"  Embeddings saved → {emb_path}")

    out_path = RESULTS_DIR / f"{dataset}_graphshield_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"Results saved → {out_path}")
    log.info("\nNext step: Run scripts/run_openset_calibration.py !")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    choices=["cic", "unsw"], default="cic")
    parser.add_argument("--epochs",     type=int, default=40)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--seq_len",    type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--no_pretrain", action="store_true",
                        help="Train from scratch without pretrained encoder")
    parser.add_argument("--stride",      type=int, default=1,
                        help="Sliding window stride for training sequences")
    args = parser.parse_args()

    run_training(
        dataset     = args.dataset,
        epochs      = args.epochs,
        hidden_dim  = args.hidden_dim,
        seq_len     = args.seq_len,
        batch_size  = args.batch_size,
        lr          = args.lr,
        no_pretrain = args.no_pretrain,
        stride      = args.stride,
    )
