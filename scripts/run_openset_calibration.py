"""
GraphShield-Zero — Phase 8: Open-Set Detection Calibration (M7)
================================================================
Calibrates the open-set anomaly detector using VALIDATION data only.
Evaluates zero-day detection on the held-out Bot/Worms class.

Beginner Explanation — What is "Open-Set Detection"?
------------------------------------------------------
Standard classifiers only know the classes they were trained on.
If you train a model on 12 attack types and show it a 13th (unseen) attack,
it will confidently say "This is a DDoS!" — which is WRONG.

Open-Set Detection fixes this by asking:
  "Is this sample SIMILAR ENOUGH to any known class?"

How it works:
1. Compute "prototype" = average embedding of each known class (in feature space).
2. For a new sample, calculate the distance to the NEAREST prototype.
3. If that distance is LARGE → the sample is too different from known classes
   → flag it as UNKNOWN (possible zero-day attack).

The threshold for "too large" is calibrated using VALIDATION data:
  - We want very few false positives (known attacks flagged as unknown)
  - But we also want to catch real unknown attacks.

This is M7 — Open-Set Detection Head.

Usage:
    conda activate graphshield
    python scripts/run_openset_calibration.py --dataset cic
    python scripts/run_openset_calibration.py --dataset unsw
"""

import sys
import json
import pickle
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG
from app.detection.open_set_detector import OpenSetDetector
from app.graph.graph_builder import load_graphs

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODELS_DIR  = ROOT / "models" / "graphshield"
RESULTS_DIR = ROOT / "experiments"


# ── Load SSTG model ───────────────────────────────────────────────────────────

def load_sstg_model(dataset: str):
    """Load the trained SSTG model from checkpoint."""
    from app.models.ec_gat import EdgeConditionedGAT
    from app.models.gated_fusion import SSTGModel

    ckpt_path = MODELS_DIR / f"{dataset}_graphshield.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"SSTG checkpoint not found: {ckpt_path}\n"
            "Run scripts/run_graphshield_training.py first."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu")

    encoder = EdgeConditionedGAT(
        in_channels = ckpt["node_feat_dim"],
        edge_dim    = ckpt["edge_feat_dim"],
        hidden_dim  = ckpt["hidden_dim"],
        out_dim     = ckpt["hidden_dim"],
        num_heads   = 4,
        num_layers  = 2,
        dropout     = 0.2,
    )
    model = SSTGModel(
        encoder    = encoder,
        d_model    = ckpt["hidden_dim"],
        n_heads    = 4,
        n_layers   = 2,
        d_ff       = ckpt["hidden_dim"] * 4,
        max_seq    = ckpt["seq_len"],
        fusion_dim = ckpt["hidden_dim"],
        n_classes  = ckpt["num_classes"],
        dropout    = 0.2,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# ── Extract features (penultimate layer) from graph sequences ─────────────────

@torch.no_grad()
def extract_features(model, graphs, seq_len=8, batch_size=16):
    """
    Extract penultimate-layer features (before final classification) from
    graph sequences. Used for prototype computation.

    Returns:
        features: numpy [N, feature_dim]
        labels:   numpy [N]
    """
    from torch_geometric.data import Batch
    all_feats, all_labs = [], []

    for start in range(0, len(graphs) - seq_len + 1, 1):
        seq   = graphs[start: start + seq_len]
        label = seq[-1].y.item() if seq[-1].y is not None else -1

        # Build sequences tensor by encoding each step
        embeddings = []
        for t in range(seq_len):
            g = seq[t]
            b = Batch.from_data_list([g])
            graph_emb, _ = model.encoder(
                b.x, b.edge_index, b.edge_attr, b.batch
            )
            embeddings.append(graph_emb)

        sequences = torch.stack(embeddings, dim=1)   # [1, seq_len, d_model]
        last_batch = Batch.from_data_list([seq[-1]])

        _, features, _, _ = model(last_batch, sequences)   # features: [1, feature_dim]
        all_feats.append(features.squeeze(0).cpu().numpy())
        all_labs.append(label)

    if not all_feats:
        return np.array([]), np.array([])

    return np.vstack(all_feats), np.array(all_labs)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_openset_calibration(dataset: str = "cic", fp_percentile: float = 95.0):
    """
    Args:
        dataset        : "cic" or "unsw"
        fp_percentile  : Calibration percentile (default 95 = top 5% are unknown).
                         Lower = more sensitive to unknown attacks but more FPs.
    """
    log.info(f"\n{'#'*65}")
    log.info(f"  PHASE 8 — Open-Set Detection Calibration  ({dataset.upper()})")
    log.info(f"{'#'*65}\n")

    graphs_dir = ROOT / "data" / "graphs" / dataset

    # ── Load SSTG model ───────────────────────────────────────────────────────
    log.info("Loading trained SSTG model …")
    model, ckpt = load_sstg_model(dataset)
    seq_len     = ckpt["seq_len"]
    label_names = ckpt["label_names"]
    num_classes = ckpt["num_classes"]
    hidden_dim  = ckpt["hidden_dim"]
    log.info(f"  Loaded checkpoint: val_macro_f1={ckpt['val_macro_f1']:.4f}")

    # ── Try to load pre-extracted features (from run_graphshield_training.py) ─
    emb_path = MODELS_DIR / f"{dataset}_train_embeddings.npz"
    if emb_path.exists():
        log.info(f"Loading pre-extracted training features from {emb_path} …")
        npz = np.load(emb_path)
        train_feats = npz["embeddings"]
        train_labs  = npz["labels"]
        log.info(f"  Loaded {len(train_feats)} training feature vectors")
    else:
        log.info("Pre-extracted features not found — extracting from graphs …")
        train_graphs = load_graphs(graphs_dir / "train_graphs.pt")
        train_feats, train_labs = extract_features(model, train_graphs, seq_len=seq_len)
        log.info(f"  Extracted {len(train_feats)} training features")

    if len(train_feats) == 0:
        log.error("No training features! Check that graph files exist.")
        return

    feature_dim = train_feats.shape[1]

    # ── Build OpenSetDetector ─────────────────────────────────────────────────
    log.info(f"\nBuilding open-set detector (feature_dim={feature_dim}) …")
    detector = OpenSetDetector(
        feature_dim = feature_dim,
        num_classes = num_classes,
        class_names = label_names,
    )

    # Compute class prototypes from TRAINING features (filtered to known labels)
    valid_train = train_labs >= 0
    train_feats_t = torch.tensor(train_feats[valid_train], dtype=torch.float32)
    train_labs_t  = torch.tensor(train_labs[valid_train],  dtype=torch.long)
    detector.compute_prototypes(train_feats_t, train_labs_t)
    log.info(f"  ✅ Prototypes computed for {num_classes} classes")

    # ── Calibrate threshold using VALIDATION data only ────────────────────────
    log.info("\nLoading validation graphs for threshold calibration …")
    val_graphs_path = graphs_dir / "val_graphs.pt"
    if not val_graphs_path.exists():
        log.error(f"Val graphs not found: {val_graphs_path}")
        return

    val_graphs = load_graphs(val_graphs_path)
    val_feats, val_labs = extract_features(model, val_graphs, seq_len=seq_len)
    log.info(f"  Extracted {len(val_feats)} validation feature vectors")

    if len(val_feats) == 0:
        log.error("No validation features! Check graph files.")
        return

    # Calibrate threshold
    # fp_percentile=95 means: threshold = 95th percentile of known val distances
    # → top 5% of known distances are flagged as unknown (5% FPR on val)
    valid_val = val_labs >= 0
    val_feats_t = torch.tensor(val_feats[valid_val], dtype=torch.float32)
    val_labs_t  = torch.tensor(val_labs[valid_val],  dtype=torch.long)

    threshold = detector.calibrate_threshold(
        val_feats_t, val_labs_t,
        percentile = 100.0 - fp_percentile   # e.g. 5% → percentile=5 from the top
    )
    log.info(f"  ✅ Threshold calibrated: {threshold:.4f}")

    # ── Evaluate on zero-day held-out graphs ──────────────────────────────────
    openset_results = {}
    zd_path = graphs_dir / "zeroday_graphs.pt"

    if not zd_path.exists():
        log.warning(f"Zero-day graphs not found: {zd_path}")
        log.warning("Run run_graph_builder.py first (it also builds zeroday_graphs.pt).")
    else:
        log.info("\nLoading zero-day held-out graphs …")
        zd_graphs = load_graphs(zd_path)
        log.info(f"  Loaded {len(zd_graphs)} zero-day graphs")

        zd_feats, _ = extract_features(model, zd_graphs, seq_len=seq_len)
        log.info(f"  Extracted {len(zd_feats)} zero-day feature vectors")

        if len(zd_feats) > 0:
            zd_feats_t = torch.tensor(zd_feats, dtype=torch.float32)
            zd_dists   = detector.compute_distances(zd_feats_t).numpy()
            zd_flagged = (zd_dists > detector.threshold)
            zd_recall  = float(zd_flagged.mean())

            log.info(f"\n  Zero-Day Detection (held-out 'Bot'/'Worms'):")
            log.info(f"  Samples      : {len(zd_feats)}")
            log.info(f"  Flagged      : {zd_flagged.sum()}")
            log.info(f"  Recall       : {zd_recall:.4f}  (% of zero-days flagged)")

            # Score known test samples for FPR measurement
            test_graphs_path = graphs_dir / "test_graphs.pt"
            if test_graphs_path.exists():
                test_graphs = load_graphs(test_graphs_path)
                test_feats, test_labs = extract_features(model, test_graphs, seq_len=seq_len)
                known_test  = test_labs >= 0
                test_feats_t = torch.tensor(test_feats[known_test], dtype=torch.float32)
                test_dists   = detector.compute_distances(test_feats_t).numpy()
                fpr_test     = float((test_dists > detector.threshold).mean())
                log.info(f"  Known FPR (test): {fpr_test:.4f}")

                # ROC-AUC
                all_scores = np.concatenate([test_dists, zd_dists])
                all_is_zd  = np.array([0]*len(test_dists) + [1]*len(zd_dists))
                try:
                    auc = roc_auc_score(all_is_zd, all_scores)
                    ap  = average_precision_score(all_is_zd, all_scores)
                    log.info(f"  ROC-AUC      : {auc:.4f}")
                    log.info(f"  PR-AUC       : {ap:.4f}")
                except Exception as e:
                    auc, ap = None, None
                    log.warning(f"  Could not compute AUC: {e}")

                openset_results = {
                    "zero_day_recall":    round(zd_recall, 4),
                    "known_test_fpr":     round(fpr_test,  4),
                    "threshold":          round(float(detector.threshold), 6),
                    "zd_samples":         int(len(zd_feats)),
                    "zd_flagged":         int(zd_flagged.sum()),
                    "roc_auc":            round(float(auc), 4) if auc else None,
                    "pr_auc":             round(float(ap), 4)  if ap  else None,
                }
            else:
                openset_results = {"zero_day_recall": round(zd_recall, 4)}

    # ── Save calibrated detector ───────────────────────────────────────────────
    det_path = MODELS_DIR / f"{dataset}_openset_detector.pkl"
    with open(det_path, "wb") as f:
        pickle.dump(detector, f)
    log.info(f"\n  ✅ Calibrated detector saved → {det_path}")

    # ── Save results ───────────────────────────────────────────────────────────
    result = {
        "phase":           "open_set_calibration",
        "dataset":         dataset,
        "threshold":       round(float(detector.threshold), 6),
        "fp_percentile":   fp_percentile,
        "openset_eval":    openset_results,
        "num_classes":     num_classes,
        "label_names":     label_names,
    }

    out_path = RESULTS_DIR / f"{dataset}_openset_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"  Results saved → {out_path}")
    log.info("\nNext step: Run scripts/run_experiments.py for E1–E5 evaluation!")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",       choices=["cic", "unsw"], default="cic")
    parser.add_argument("--fp_percentile", type=float, default=95.0,
                        help="Calibration percentile (95 → 5%% FPR, default=95)")
    args = parser.parse_args()

    run_openset_calibration(dataset=args.dataset, fp_percentile=args.fp_percentile)
