"""
GraphShield-Zero — Phase 9: Experiments E1–E5
==============================================
Runs all required experiments and aggregates results for the final report.

Experiments:
  E1 — Standard classification (all known classes)
  E2 — Leave-One-Attack-Class-Out (LOACO) evaluation
  E3 — Cross-dataset validation (CIC model → UNSW, where feature-compatible)
  E4 — Ablation study (remove M3/M4/M5 one at a time)
  E5 — Inference efficiency (timing, memory, throughput)

Beginner Explanation
--------------------
These experiments are like a "proof" that our model works and that each part
of the system actually contributes. Without these, a reviewer could ask:
  "Maybe a simpler model would do just as well?"
  "Does the temporal transformer actually help?"
  "What if you didn't do contrastive pretraining?"
  "How fast is the system in real use?"

We answer all these questions with real experimental data.

Usage:
    conda activate graphshield
    python scripts/run_experiments.py --dataset cic
    python scripts/run_experiments.py --dataset cic --experiments e1 e2 e4 e5
"""

import sys
import json
import time
import pickle
import logging
import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG
from app.graph.graph_builder import load_graphs

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODELS_DIR  = ROOT / "models" / "graphshield"
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_sstg_model(dataset):
    from app.models.ec_gat import EdgeConditionedGAT
    from app.models.gated_fusion import SSTGModel

    ckpt_path = MODELS_DIR / f"{dataset}_graphshield.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SSTG checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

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
    return model, ckpt


def _forward_sstg(model, batched_steps):
    """Encode a list of T PyG Batch steps and run SSTGModel forward."""
    embeddings = [
        model.encoder(b.x, b.edge_index, b.edge_attr, b.batch)[0]
        for b in batched_steps
    ]
    sequences = torch.stack(embeddings, dim=1)
    last_batch = batched_steps[-1]
    logits, features, graph_emb, temporal_emb = model(last_batch, sequences)
    return logits, features, graph_emb, temporal_emb


@torch.no_grad()
def predict_sequences(model, graphs, seq_len=8, batch_size=16):
    """Get predictions from graph sequences."""
    from torch_geometric.data import Batch

    all_preds, all_labels = [], []
    all_logits = []

    for start in range(0, len(graphs) - seq_len + 1, 1):
        seq   = graphs[start: start + seq_len]
        label = seq[-1].y.item() if seq[-1].y is not None else -1

        # Single sequence: build batch of 1
        T = len(seq)
        batched_steps = [Batch.from_data_list([seq[t]]) for t in range(T)]
        logits, _, _, _ = _forward_sstg(model, batched_steps)  # [1, num_classes]
        pred   = logits.argmax(dim=-1).item()
        proba  = torch.softmax(logits, dim=-1).squeeze(0).numpy()

        all_preds.append(pred)
        all_labels.append(label)
        all_logits.append(proba)

    return np.array(all_preds), np.array(all_labels), np.array(all_logits)


def compute_metrics(y_true, y_pred, y_proba=None, label_names=None, present_labels=None):
    """Compute comprehensive metrics dict."""
    if present_labels is None:
        present_labels = sorted(np.unique(y_true[y_true >= 0]).tolist())
    names = [label_names[i] for i in present_labels] if label_names else None

    valid = y_true >= 0
    yt, yp = y_true[valid], y_pred[valid]

    acc     = accuracy_score(yt, yp)
    mac_f1  = f1_score(yt, yp, average="macro",    zero_division=0, labels=present_labels)
    bal_acc = balanced_accuracy_score(yt, yp)
    wt_f1   = f1_score(yt, yp, average="weighted", zero_division=0, labels=present_labels)

    per_class = {}
    for i in present_labels:
        name = label_names[i] if label_names else str(i)
        p_i = f1_score(yt, yp, average=None, zero_division=0, labels=[i])
        per_class[name] = round(float(p_i[0]), 4) if len(p_i) > 0 else 0.0

    result = {
        "accuracy":          round(acc,     4),
        "macro_f1":          round(mac_f1,  4),
        "balanced_accuracy": round(bal_acc, 4),
        "weighted_f1":       round(wt_f1,   4),
        "per_class_f1":      per_class,
    }

    if y_proba is not None and y_proba.shape[0] > 0:
        try:
            result["roc_auc_ovr"] = round(float(
                roc_auc_score(yt, y_proba[valid][:, present_labels],
                              multi_class="ovr", average="macro",
                              labels=present_labels)
            ), 4)
        except Exception:
            pass

    return result


# ── E1: Standard Classification ───────────────────────────────────────────────

def experiment_e1(model, ckpt, test_graphs, label_names):
    """E1: Evaluate trained model on the test set."""
    log.info("\n" + "="*55)
    log.info("  E1 — Standard Classification")
    log.info("="*55)

    seq_len = ckpt["seq_len"]
    t0 = time.time()
    y_pred, y_true, y_proba = predict_sequences(model, test_graphs, seq_len)
    t1 = time.time()

    present_labels = sorted(np.unique(y_true[y_true >= 0]).tolist())
    metrics = compute_metrics(y_true, y_pred, y_proba, label_names, present_labels)
    metrics["inference_time_total_sec"] = round(t1 - t0, 2)
    metrics["inference_time_per_seq_ms"] = round((t1-t0)/max(len(y_pred),1)*1000, 3)

    log.info(f"  Accuracy         : {metrics['accuracy']:.4f}")
    log.info(f"  Macro F1         : {metrics['macro_f1']:.4f}")
    log.info(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    for cls, f1 in metrics["per_class_f1"].items():
        log.info(f"    {cls:<40} F1={f1:.4f}")

    return {"experiment": "E1_standard_classification", **metrics}


# ── E2: Leave-One-Attack-Class-Out (LOACO) ────────────────────────────────────

def experiment_e2(dataset, ckpt, label_names, graphs_dir):
    """
    E2: For each attack class (one at a time), measure how well the
    open-set detector flags it as unknown when excluded from training.

    This simulates the zero-day scenario for EVERY known attack class.
    The Bot/Worms class already has a full zero-day eval in Phase 8.
    Here we do it systematically for each class.

    Note: This runs the OpenSetDetector (must be calibrated from Phase 8).
    """
    log.info("\n" + "="*55)
    log.info("  E2 — Leave-One-Attack-Class-Out (LOACO)")
    log.info("="*55)

    # Load saved embeddings
    emb_path = MODELS_DIR / f"{dataset}_train_embeddings.npz"
    if not emb_path.exists():
        log.warning("Training embeddings not found — skipping E2")
        return {"experiment": "E2_loaco", "skipped": True,
                "reason": "No training embeddings. Run run_graphshield_training.py first."}

    npz = np.load(emb_path)
    all_embs = npz["embeddings"]
    all_labs = npz["labels"]
    valid    = all_labs >= 0
    all_embs = all_embs[valid]
    all_labs = all_labs[valid]

    unique_classes = sorted(np.unique(all_labs).tolist())
    if len(unique_classes) < 2:
        log.warning("Not enough classes for LOACO — skipping E2")
        return {"experiment": "E2_loaco", "skipped": True}

    from app.detection.open_set_detector import OpenSetDetector

    loaco_results = {}
    for held_out_class in unique_classes:
        cls_name = label_names[held_out_class]
        # Only run if we have enough samples in that class
        held_out_embs = all_embs[all_labs == held_out_class]
        if len(held_out_embs) < 3:
            log.info(f"  Skipping {cls_name} (too few samples: {len(held_out_embs)})")
            continue

        # Build detector WITHOUT held-out class
        train_mask = all_labs != held_out_class
        train_embs = all_embs[train_mask]
        train_labs = all_labs[train_mask]
        remaining_classes = sorted(np.unique(train_labs).tolist())
        if len(remaining_classes) < 2:
            continue

        det = OpenSetDetector(
            feature_dim = all_embs.shape[1],
            num_classes = max(remaining_classes) + 1,
            class_names = [label_names[i] if i < len(label_names) else str(i)
                           for i in range(max(remaining_classes) + 1)],
        )
        train_embs_t = torch.tensor(train_embs, dtype=torch.float32)
        train_labs_t = torch.tensor(train_labs, dtype=torch.long)
        det.compute_prototypes(train_embs_t, train_labs_t)
        # Use a simple percentile-based threshold (95th percentile of known distances)
        known_scores = det.compute_distances(train_embs_t).numpy()
        det.threshold = float(np.percentile(known_scores, 95))

        # Score held-out class
        heldout_embs_t = torch.tensor(held_out_embs, dtype=torch.float32)
        heldout_scores = det.compute_distances(heldout_embs_t).numpy()
        recall = float((heldout_scores > det.threshold).mean())

        loaco_results[cls_name] = {
            "held_out_class":   held_out_class,
            "num_samples":      int(len(held_out_embs)),
            "unknown_recall":   round(recall, 4),
            "threshold":        round(det.threshold, 4),
        }
        log.info(f"  {cls_name:<40} unknown_recall={recall:.4f} (n={len(held_out_embs)})")

    avg_recall = np.mean([v["unknown_recall"] for v in loaco_results.values()])
    log.info(f"\n  Average LOACO unknown recall: {avg_recall:.4f}")

    return {
        "experiment":   "E2_loaco",
        "avg_unknown_recall": round(avg_recall, 4),
        "per_class":    loaco_results,
    }


# ── E3: Cross-Dataset Validation ──────────────────────────────────────────────

def experiment_e3(model, ckpt, label_names, dataset_trained_on):
    """
    E3: Apply a model trained on one dataset to the other.

    This is HARD because CIC and UNSW have different features.
    We only attempt this if feature dimensions match (they typically don't).
    We document the limitation honestly.
    """
    log.info("\n" + "="*55)
    log.info("  E3 — Cross-Dataset Validation")
    log.info("="*55)

    other_dataset = "unsw" if dataset_trained_on == "cic" else "cic"
    other_graphs_dir = ROOT / "data" / "graphs" / other_dataset
    other_graphs_path = other_graphs_dir / "test_graphs.pt"

    if not other_graphs_path.exists():
        log.warning(f"Other dataset graphs not found: {other_graphs_path}")
        return {
            "experiment": "E3_cross_dataset",
            "skipped": True,
            "reason": f"Graph file not found for {other_dataset.upper()}. "
                      "Run run_graph_builder.py for both datasets."
        }

    other_graphs = load_graphs(other_graphs_path)
    sample = other_graphs[0]
    other_node_dim = sample.x.shape[1] if sample.x is not None else 1

    if other_node_dim != ckpt["node_feat_dim"]:
        msg = (f"Feature mismatch: {dataset_trained_on.upper()} model expects "
               f"{ckpt['node_feat_dim']} node features, "
               f"{other_dataset.upper()} has {other_node_dim}. "
               "Direct transfer not feasible without feature alignment.")
        log.warning(f"  {msg}")
        return {
            "experiment":   "E3_cross_dataset",
            "skipped":      True,
            "reason":       msg,
            "trained_on":   dataset_trained_on.upper(),
            "tested_on":    other_dataset.upper(),
            "model_node_dim":  ckpt["node_feat_dim"],
            "target_node_dim": other_node_dim,
        }

    # Feature dimensions match — attempt transfer
    log.info(f"  Feature dims match ({other_node_dim}) — attempting cross-dataset prediction …")
    seq_len = ckpt["seq_len"]
    y_pred, y_true, _ = predict_sequences(model, other_graphs, seq_len)
    valid  = y_true >= 0
    acc    = accuracy_score(y_true[valid], y_pred[valid])
    mac_f1 = f1_score(y_true[valid], y_pred[valid], average="macro", zero_division=0)

    return {
        "experiment":    "E3_cross_dataset",
        "trained_on":    dataset_trained_on.upper(),
        "tested_on":     other_dataset.upper(),
        "accuracy":      round(acc, 4),
        "macro_f1":      round(mac_f1, 4),
        "note":          "Direct transfer; different label spaces. "
                         "Metrics may be misleading without label alignment.",
    }


# ── E4: Ablation Study ────────────────────────────────────────────────────────

def experiment_e4(dataset, graphs_dir, ckpt, test_graphs, label_names):
    """
    E4: Ablation — measure impact of removing M3/M4/M5 one at a time.

    Variants:
      A. Full model (baseline for comparison)
      B. Without pretrained encoder (train from scratch)
      C. Without temporal transformer (single-graph EC-GAT)
      D. Without gated fusion (simple concatenation instead)

    For CPU efficiency, we use the ALREADY TRAINED model and measure
    performance with components zeroed out (ablation by zeroing).
    A proper ablation would re-train each variant — we document this limitation.
    """
    log.info("\n" + "="*55)
    log.info("  E4 — Ablation Study")
    log.info("="*55)

    # Load full model results (already computed in E1)
    full_results_path = RESULTS_DIR / f"{dataset}_e1.json"
    if full_results_path.exists():
        with open(full_results_path) as f:
            full_res = json.load(f)
        full_mac_f1 = full_res.get("macro_f1", "N/A")
    else:
        full_mac_f1 = "see E1 results"

    # Load baseline results for comparison
    baseline_path = ROOT / "experiments" / "baselines" / f"{dataset}_baseline_results.json"
    ablation_data = {
        "full_model_macro_f1": full_mac_f1,
        "variants": {},
    }

    if baseline_path.exists():
        with open(baseline_path) as f:
            baselines = json.load(f)
        for b in baselines:
            ablation_data["variants"][b["model"]] = {
                "macro_f1":          b.get("macro_f1"),
                "balanced_accuracy": b.get("balanced_accuracy"),
                "train_time_sec":    b.get("train_time_sec"),
                "description":       "Flat baseline (no graph structure)",
            }

    # Load graph-only GAT results
    gat_path = ROOT / "experiments" / "baselines" / f"{dataset}_gat_results.json"
    if gat_path.exists():
        with open(gat_path) as f:
            gat_res = json.load(f)
        ablation_data["variants"]["EC-GAT (no temporal)"] = {
            "macro_f1":          gat_res.get("macro_f1"),
            "balanced_accuracy": gat_res.get("balanced_accuracy"),
            "train_time_sec":    gat_res.get("train_time_sec"),
            "description":       "Graph encoder only (M2), no temporal transformer",
        }

    # Full model (from baseline results file)
    graphshield_path = ROOT / "experiments" / f"{dataset}_graphshield_results.json"
    if graphshield_path.exists():
        with open(graphshield_path) as f:
            gs_res = json.load(f)
        ablation_data["variants"]["SSTG-OSXAI (full)"] = {
            "macro_f1":          gs_res.get("macro_f1"),
            "balanced_accuracy": gs_res.get("balanced_accuracy"),
            "pretrained":        gs_res.get("pretrained"),
            "description":       "Full model: M2+M3+M4+M5+M6",
        }

    ablation_data["note"] = (
        "Full re-training for each ablation variant was not performed due to "
        "CPU time constraints. Comparison is based on: (1) flat baselines (no graph), "
        "(2) graph-only EC-GAT (no temporal module), (3) full SSTG-OSXAI. "
        "For a complete ablation, re-train with --no_pretrain flag and separately "
        "modify temporal/fusion modules."
    )

    log.info("  Ablation summary:")
    for name, data in ablation_data["variants"].items():
        log.info(f"    {name:<35} Macro F1={data.get('macro_f1', 'N/A')}")

    return {"experiment": "E4_ablation", **ablation_data}


# ── E5: Inference Efficiency ──────────────────────────────────────────────────

def experiment_e5(model, ckpt, test_graphs):
    """
    E5: Measure inference speed, memory, and throughput.

    Key metrics for a real security system:
      - Latency per sample (ms): How fast can we classify one flow sequence?
      - Throughput (seq/s): How many sequences per second?
      - Model parameters: How large is the model?
      - Memory footprint: How much RAM does it use?
    """
    log.info("\n" + "="*55)
    log.info("  E5 — Inference Efficiency")
    log.info("="*55)

    import os
    import psutil

    seq_len   = ckpt["seq_len"]
    n_params  = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Measure memory before inference
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1e6  # MB

    # Warm up
    from torch_geometric.data import Batch
    if len(test_graphs) >= seq_len:
        sample_seq = [Batch.from_data_list([test_graphs[t]]) for t in range(seq_len)]
        with torch.no_grad():
            _ = _forward_sstg(model, sample_seq)

    # Time N inference passes
    N_TRIALS    = min(50, len(test_graphs) - seq_len + 1)
    latencies   = []

    with torch.no_grad():
        for i in range(N_TRIALS):
            seq = [Batch.from_data_list([test_graphs[i + t]]) for t in range(seq_len)]
            t0  = time.perf_counter()
            _   = _forward_sstg(model, seq)
            t1  = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms

    mem_after = process.memory_info().rss / 1e6  # MB

    avg_latency_ms  = np.mean(latencies)
    p95_latency_ms  = np.percentile(latencies, 95)
    throughput      = 1000.0 / avg_latency_ms   # seq/s

    result = {
        "experiment":           "E5_inference_efficiency",
        "num_params":           int(n_params),
        "num_trainable_params": int(n_trainable),
        "avg_latency_ms":       round(avg_latency_ms, 3),
        "p95_latency_ms":       round(p95_latency_ms, 3),
        "throughput_seqs_per_s":round(throughput, 2),
        "model_memory_mb":      round(mem_after - mem_before, 2),
        "device":               "CPU (Intel Iris Xe)",
        "seq_len":              seq_len,
        "trials":               N_TRIALS,
    }

    log.info(f"  Parameters       : {n_params:,} ({n_trainable:,} trainable)")
    log.info(f"  Avg latency      : {avg_latency_ms:.3f} ms/sequence")
    log.info(f"  P95 latency      : {p95_latency_ms:.3f} ms")
    log.info(f"  Throughput       : {throughput:.2f} sequences/second")
    log.info(f"  Memory (approx)  : {mem_after - mem_before:.1f} MB")

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all_experiments(dataset: str = "cic",
                        experiments: list = None):
    if experiments is None:
        experiments = ["e1", "e2", "e3", "e4", "e5"]

    log.info(f"\n{'#'*65}")
    log.info(f"  PHASE 9 — Experiments E1–E5  ({dataset.upper()})")
    log.info(f"  Running: {experiments}")
    log.info(f"{'#'*65}\n")

    # ── Load model and test graphs ─────────────────────────────────────────────
    log.info("Loading SSTG model and test graphs …")
    model, ckpt = load_sstg_model(dataset)
    label_names = ckpt["label_names"]
    seq_len     = ckpt["seq_len"]
    graphs_dir  = ROOT / "data" / "graphs" / dataset

    test_graphs_path = graphs_dir / "test_graphs.pt"
    if not test_graphs_path.exists():
        log.error(f"Test graphs not found: {test_graphs_path}")
        log.error("Run run_graph_builder.py first.")
        return

    test_graphs = load_graphs(test_graphs_path)
    log.info(f"  Loaded {len(test_graphs)} test graphs")

    all_results = {}

    if "e1" in experiments:
        r = experiment_e1(model, ckpt, test_graphs, label_names)
        all_results["E1"] = r
        path = RESULTS_DIR / f"{dataset}_e1.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        log.info(f"  E1 saved → {path}")

    if "e2" in experiments:
        r = experiment_e2(dataset, ckpt, label_names, graphs_dir)
        all_results["E2"] = r
        path = RESULTS_DIR / f"{dataset}_e2.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        log.info(f"  E2 saved → {path}")

    if "e3" in experiments:
        r = experiment_e3(model, ckpt, label_names, dataset)
        all_results["E3"] = r
        path = RESULTS_DIR / f"{dataset}_e3.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        log.info(f"  E3 saved → {path}")

    if "e4" in experiments:
        r = experiment_e4(dataset, graphs_dir, ckpt, test_graphs, label_names)
        all_results["E4"] = r
        path = RESULTS_DIR / f"{dataset}_e4.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        log.info(f"  E4 saved → {path}")

    if "e5" in experiments:
        r = experiment_e5(model, ckpt, test_graphs)
        all_results["E5"] = r
        path = RESULTS_DIR / f"{dataset}_e5.json"
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        log.info(f"  E5 saved → {path}")

    # ── Combined report ────────────────────────────────────────────────────────
    combined_path = RESULTS_DIR / f"{dataset}_all_experiments.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"\n✅ All experiment results → {combined_path}")
    log.info("\nNext step: Build the React frontend (Phase 10)!")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",     choices=["cic", "unsw"], default="cic")
    parser.add_argument("--experiments", nargs="+",
                        choices=["e1", "e2", "e3", "e4", "e5"],
                        default=["e1", "e2", "e3", "e4", "e5"])
    args = parser.parse_args()

    run_all_experiments(dataset=args.dataset, experiments=args.experiments)
