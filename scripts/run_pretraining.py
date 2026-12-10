"""
GraphShield-Zero — Phase 6: Contrastive Graph Learning Pretraining (M3)
========================================================================
Pretrain the EC-GAT encoder using self-supervised contrastive learning
BEFORE we have any labels.

Beginner Explanation — What is Contrastive Learning?
------------------------------------------------------
Imagine you're shown two photos of the same street, one taken in the morning
and one in the evening. Even without labels, you know they show the SAME street.

Contrastive learning works the same way:
1. Take a graph window of network traffic.
2. Create two "views" of it (slightly modified copies).
3. Train the model to recognize that both views came from the same window
   (make their embeddings SIMILAR) while making embeddings of DIFFERENT
   windows far apart.

Why do this BEFORE using labels?
- We have ~2M traffic flows but labels are expensive/noisy.
- Contrastive pretraining lets the model learn what "normal patterns" look like
  from the structure of the data itself.
- When we then fine-tune with labels, the model already understands network
  behaviour, so it needs far fewer labeled examples.

This is "M3 – CGL Pretrainer" from the SSTG-OSXAI architecture.

Usage:
    conda activate graphshield
    python scripts/run_pretraining.py --dataset cic --epochs 50 --max_graphs 1000
    python scripts/run_pretraining.py --dataset unsw --epochs 50
"""

import sys
import json
import time
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as GeoDataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG
from app.models.cgl_pretrainer import CGLPretrainer, augment_graph, NTXentLoss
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

MODELS_DIR = ROOT / "models" / "graphshield"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = ROOT / "experiments"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Contrastive training step ─────────────────────────────────────────────────

def pretrain_epoch(model, graphs, optimizer, device, batch_size=32):
    """
    One epoch of contrastive pretraining.

    CGLPretrainer.forward() handles augmentation + encoding + NT-Xent loss
    internally. We just need to pass batches of graphs to it.
    """
    model.train()
    # Shuffle graphs
    idx = torch.randperm(len(graphs)).tolist()
    graphs_shuffled = [graphs[i] for i in idx]

    total_loss = 0.0
    n_batches  = 0

    from torch_geometric.data import Batch
    for start in range(0, len(graphs_shuffled), batch_size):
        batch_g = graphs_shuffled[start:start + batch_size]
        if len(batch_g) < 2:
            continue

        batch = Batch.from_data_list(batch_g).to(device)

        # CGLPretrainer creates 2 augmented views internally and returns (loss, z_a)
        loss, _z = model(batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pretraining(dataset: str = "cic", epochs: int = 50,
                    hidden_dim: int = 128, proj_dim: int = 64,
                    batch_size: int = 32, lr: float = 1e-3,
                    max_graphs: int = None, temperature: float = 0.5):

    log.info(f"\n{'#'*65}")
    log.info(f"  PHASE 6 — Contrastive Graph Pretraining  ({dataset.upper()})")
    log.info(f"{'#'*65}\n")

    device = torch.device("cpu")
    graphs_dir = ROOT / "data" / "graphs" / dataset

    # ── Load training graphs ONLY (no labels used in contrastive learning!) ──
    train_path = graphs_dir / "train_graphs.pt"
    if not train_path.exists():
        log.error(f"Graph file not found: {train_path}")
        log.error("Run scripts/run_graph_builder.py first.")
        return

    log.info("Loading train graphs for pretraining …")
    train_graphs = load_graphs(train_path)

    if max_graphs and len(train_graphs) > max_graphs:
        idx = np.linspace(0, len(train_graphs) - 1, max_graphs, dtype=int)
        train_graphs = [train_graphs[i] for i in idx]
        log.info(f"  Uniformly sampled {max_graphs} graphs across timeline for speed")

    log.info(f"  Loaded {len(train_graphs)} graphs")

    if len(train_graphs) < 4:
        log.error("Too few graphs for contrastive learning (need ≥ 4).")
        return

    # ── Determine feature dimensions ──────────────────────────────────────────
    sample = train_graphs[0]
    node_feat_dim = sample.x.shape[1]  if sample.x  is not None else 1
    edge_feat_dim = sample.edge_attr.shape[1] if sample.edge_attr is not None else 1
    log.info(f"  Node features: {node_feat_dim} | Edge features: {edge_feat_dim}")

    # ── Build pretrainer model ─────────────────────────────────────────────────
    # First build the EC-GAT encoder
    encoder = EdgeConditionedGAT(
        in_channels = node_feat_dim,
        edge_dim    = edge_feat_dim,
        hidden_dim  = hidden_dim,
        out_dim     = hidden_dim,
        num_heads   = 4,
        num_layers  = 2,
        dropout     = 0.2,
    )

    # Wrap encoder in CGLPretrainer (adds projection head + NT-Xent loss)
    model = CGLPretrainer(
        encoder     = encoder,
        proj_dim    = proj_dim,
        temperature = temperature,
        feat_mask_p = 0.2,
        edge_drop_p = 0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  Pretrainer parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Pretraining loop ──────────────────────────────────────────────────────
    history    = []
    best_loss  = float("inf")
    best_ckpt  = MODELS_DIR / f"{dataset}_pretrained_ecgat.pt"

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        loss = pretrain_epoch(model, train_graphs, optimizer, device,
                              batch_size=batch_size)
        scheduler.step()

        history.append({"epoch": epoch, "contrastive_loss": round(loss, 5)})
        log.info(f"  Epoch {epoch:3d}/{epochs} | contrastive_loss={loss:.5f}")

        if loss < best_loss:
            best_loss = loss
            # Save ONLY the EC-GAT encoder (not projection head)
            torch.save(model.encoder.state_dict(), best_ckpt)
            log.info(f"    ✅ New best loss={loss:.5f} — encoder saved")

    train_time = time.time() - t_start

    # ── Save full pretrainer checkpoint ───────────────────────────────────────
    full_ckpt = MODELS_DIR / f"{dataset}_pretrained_full.pt"
    torch.save({
        "encoder_state":    model.encoder.state_dict(),
        "projector_state":  model.proj_head.state_dict(),
        "node_feat_dim":    node_feat_dim,
        "edge_feat_dim":    edge_feat_dim,
        "hidden_dim":       hidden_dim,
        "proj_dim":         proj_dim,
        "best_loss":        best_loss,
        "epochs":           epochs,
    }, full_ckpt)

    # ── Save training log ─────────────────────────────────────────────────────
    result = {
        "phase":           "contrastive_pretraining",
        "dataset":         dataset,
        "num_graphs":      len(train_graphs),
        "best_loss":       round(best_loss, 5),
        "train_time_sec":  round(train_time, 2),
        "num_params":      n_params,
        "config": {
            "epochs": epochs, "hidden_dim": hidden_dim,
            "proj_dim": proj_dim, "lr": lr,
            "temperature": temperature, "batch_size": batch_size,
        },
        "history": history,
    }

    out_path = RESULTS_DIR / f"{dataset}_pretraining_log.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    log.info(f"\n{'='*55}")
    log.info(f"  PRETRAINING COMPLETE  ({dataset.upper()})")
    log.info(f"  Best contrastive loss : {best_loss:.5f}")
    log.info(f"  Total training time   : {train_time:.1f}s")
    log.info(f"  Encoder checkpoint    → {best_ckpt}")
    log.info(f"  Training log          → {out_path}")
    log.info(f"{'='*55}\n")
    log.info("Next step: Run scripts/run_graphshield_training.py to fine-tune!")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    choices=["cic", "unsw"], default="cic")
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--proj_dim",   type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--max_graphs", type=int, default=None)
    parser.add_argument("--temperature",type=float, default=0.5)
    args = parser.parse_args()

    run_pretraining(
        dataset     = args.dataset,
        epochs      = args.epochs,
        hidden_dim  = args.hidden_dim,
        proj_dim    = args.proj_dim,
        batch_size  = args.batch_size,
        lr          = args.lr,
        max_graphs  = args.max_graphs,
        temperature = args.temperature,
    )
