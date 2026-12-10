"""
GraphShield-Zero — Phase 4A: Baseline Models Training
======================================================
Trains and evaluates 6 baseline models on the CIC-IDS2017 preprocessed data.

Baselines:
  1. Logistic Regression
  2. Random Forest
  3. XGBoost
  4. LightGBM
  5. MLP (Multi-Layer Perceptron, scikit-learn)
  6. 1D-CNN (PyTorch)

Why do we need baselines?
  Baselines answer the question: "Does our fancy Graph Transformer actually
  add value, or could a simple model do just as well?"
  If GraphShield-Zero scores F1=0.97 but Random Forest gets F1=0.96,
  we need to explain the extra complexity.
  Honest research requires comparing against strong baselines.

Evaluation metrics used:
  - Accuracy          : Overall % correct (unreliable on imbalanced data)
  - Macro F1          : Average F1 across ALL classes equally (better)
  - Balanced Accuracy : Average recall across classes (best for imbalance)
  - Per-class F1      : Shows which attack types are hard to detect

Usage:
    conda activate graphshield
    python scripts/run_baseline_training.py
    python scripts/run_baseline_training.py --sample 100000  # faster test
"""

import sys
import json
import time
import pickle
import logging
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    classification_report, confusion_matrix
)
from sklearn.exceptions import ConvergenceWarning
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import CFG

logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

RESULTS_DIR = ROOT / "experiments" / "baselines"
MODELS_DIR  = CFG.baseline_models
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── Load Data ────────────────────────────────────────────────────────────────

def load_split(dataset: str, split: str, sample_n: int = None):
    """Load a preprocessed CSV split and return X, y arrays."""
    if dataset == "cic":
        proc_dir = CFG.cic_processed
    else:
        proc_dir = CFG.unsw_processed

    path = proc_dir / f"{split}.csv"
    log.info(f"Loading {dataset.upper()} {split}: {path.name}")
    df = pd.read_csv(path, low_memory=False)

    # Optional sampling for speed
    if sample_n and len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=SEED)
        log.info(f"  Sampled to {sample_n:,} rows")

    # Separate features from label
    drop_cols = ["label", "label_encoded", "attack_cat"]
    feat_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label_encoded"].values.astype(np.int64)

    # Replace any remaining NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    log.info(f"  Shape: X={X.shape}, y={y.shape}, classes={np.unique(y)}")
    return X, y


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(name: str, y_true, y_pred, label_names=None, timing=None) -> dict:
    """Compute all evaluation metrics and return as dict."""
    # Remove unknown labels (-1) from evaluation
    valid_mask = (y_true >= 0) & (y_pred >= 0)
    y_true_v   = y_true[valid_mask]
    y_pred_v   = y_pred[valid_mask]

    # Only keep label indices that actually appear in y_true
    present_labels = sorted(np.unique(y_true_v).tolist())
    present_names  = [label_names[i] for i in present_labels] if label_names else None

    acc     = accuracy_score(y_true_v, y_pred_v)
    macro_f1= f1_score(y_true_v, y_pred_v, average="macro",    zero_division=0,
                       labels=present_labels)
    bal_acc = balanced_accuracy_score(y_true_v, y_pred_v)
    weighted_f1 = f1_score(y_true_v, y_pred_v, average="weighted", zero_division=0,
                           labels=present_labels)

    report  = classification_report(
        y_true_v, y_pred_v,
        labels       = present_labels,
        target_names = present_names,
        zero_division= 0,
        output_dict  = True,
    )
    y_true, y_pred = y_true_v, y_pred_v   # use clean versions below

    result = {
        "model":            name,
        "accuracy":         round(acc,      4),
        "macro_f1":         round(macro_f1, 4),
        "balanced_accuracy":round(bal_acc,  4),
        "weighted_f1":      round(weighted_f1, 4),
        "per_class_f1":     {k: round(v["f1-score"], 4)
                             for k, v in report.items()
                             if isinstance(v, dict) and "f1-score" in v},
        "train_time_sec":   round(timing, 2) if timing else None,
    }

    log.info(f"\n{'='*50}")
    log.info(f"  Model         : {name}")
    log.info(f"  Accuracy      : {acc:.4f}")
    log.info(f"  Macro F1      : {macro_f1:.4f}  ← main metric")
    log.info(f"  Balanced Acc  : {bal_acc:.4f}")
    log.info(f"  Weighted F1   : {weighted_f1:.4f}")
    if timing:
        log.info(f"  Train time    : {timing:.1f}s")
    log.info(f"{'='*50}")

    return result


# ── 1D-CNN (PyTorch) ─────────────────────────────────────────────────────────

class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network for tabular/sequential features.

    Treats each row of network flow features as a 1D signal and applies
    convolutional filters to detect local patterns. Used as a DL baseline
    before our full graph + transformer approach.
    """
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Unflatten(1, (1, in_features)),          # [B, 1, F]
            nn.Conv1d(1,  32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),                   # [B, 64, 16]
            nn.Flatten(),                               # [B, 64*16]
            nn.Linear(64 * 16, 128),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_cnn(X_train, y_train, X_val, y_val, num_classes, epochs=10, batch_size=512):
    """Train the 1D-CNN and return predictions on val set."""
    device = torch.device("cpu")

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_v  = torch.tensor(X_val,   dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=batch_size, shuffle=True
    )

    model = CNN1D(X_train.shape[1], num_classes).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        log.info(f"  CNN Epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_v), batch_size):
            xb = X_v[i:i+batch_size].to(device)
            preds = model(xb).argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
    return np.concatenate(all_preds), model


# ── Main Training Pipeline ────────────────────────────────────────────────────

def run_baselines(dataset: str = "cic", sample_n: int = None) -> list:
    log.info(f"\n{'#'*60}")
    log.info(f"  PHASE 4A — Baseline Training on {dataset.upper()}")
    log.info(f"{'#'*60}\n")

    # Load label names
    if dataset == "cic":
        le_path = CFG.cic_processed / "label_encoder.pkl"
    else:
        le_path = CFG.unsw_processed / "label_encoder.pkl"

    with open(le_path, "rb") as f:
        le = pickle.load(f)
    label_names = list(le.classes_)
    num_classes = len(label_names)
    log.info(f"Classes ({num_classes}): {label_names}")

    # Load splits
    X_train, y_train = load_split(dataset, "train", sample_n)
    X_val,   y_val   = load_split(dataset, "val",   sample_n)
    X_test,  y_test  = load_split(dataset, "test",  sample_n)

    all_results = []

    # ── 1. Logistic Regression ───────────────────────────────────────────────
    log.info("\n[1/6] Training Logistic Regression ...")
    t0  = time.time()
    lr  = LogisticRegression(
        max_iter=200, C=1.0, solver="saga",
        n_jobs=-1, random_state=SEED,
        class_weight="balanced"
    )
    lr.fit(X_train, y_train)
    t1  = time.time()
    pred_lr = lr.predict(X_test)
    res = evaluate("Logistic Regression", y_test, pred_lr, label_names, t1 - t0)
    all_results.append(res)
    with open(MODELS_DIR / f"{dataset}_lr.pkl", "wb") as f:
        pickle.dump(lr, f)

    # ── 2. Random Forest ─────────────────────────────────────────────────────
    log.info("\n[2/6] Training Random Forest ...")
    t0  = time.time()
    rf  = RandomForestClassifier(
        n_estimators=200, max_depth=20,
        class_weight="balanced", n_jobs=-1,
        random_state=SEED, min_samples_leaf=2
    )
    rf.fit(X_train, y_train)
    t1  = time.time()
    pred_rf = rf.predict(X_test)
    res = evaluate("Random Forest", y_test, pred_rf, label_names, t1 - t0)
    all_results.append(res)
    with open(MODELS_DIR / f"{dataset}_rf.pkl", "wb") as f:
        pickle.dump(rf, f)

    # ── 3. XGBoost ───────────────────────────────────────────────────────────
    log.info("\n[3/6] Training XGBoost ...")
    t0   = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=8,
        learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss", tree_method="hist",
        n_jobs=-1, random_state=SEED,
        verbosity=0,
    )
    # Filter -1 (unknown) labels from eval_set — XGBoost requires labels in [0, num_class)
    val_known = y_val >= 0
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val[val_known], y_val[val_known])],
        verbose=False,
    )
    t1   = time.time()
    pred_xgb = xgb_model.predict(X_test)
    res  = evaluate("XGBoost", y_test, pred_xgb, label_names, t1 - t0)
    all_results.append(res)
    xgb_model.save_model(str(MODELS_DIR / f"{dataset}_xgb.json"))

    # ── 4. LightGBM ──────────────────────────────────────────────────────────
    log.info("\n[4/6] Training LightGBM ...")
    t0  = time.time()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=8,
        learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, class_weight="balanced",
        n_jobs=-1, random_state=SEED,
        verbose=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val[val_known], y_val[val_known])],
    )
    t1  = time.time()
    pred_lgb = lgb_model.predict(X_test)
    res = evaluate("LightGBM", y_test, pred_lgb, label_names, t1 - t0)
    all_results.append(res)
    lgb_model.booster_.save_model(str(MODELS_DIR / f"{dataset}_lgbm.txt"))

    # ── 5. MLP (scikit-learn) ─────────────────────────────────────────────────
    log.info("\n[5/6] Training MLP ...")
    t0  = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu", solver="adam",
        max_iter=50, batch_size=512,
        learning_rate_init=1e-3,
        early_stopping=True, validation_fraction=0.1,
        random_state=SEED, verbose=False,
    )
    mlp.fit(X_train, y_train)
    t1  = time.time()
    pred_mlp = mlp.predict(X_test)
    res = evaluate("MLP", y_test, pred_mlp, label_names, t1 - t0)
    all_results.append(res)
    with open(MODELS_DIR / f"{dataset}_mlp.pkl", "wb") as f:
        pickle.dump(mlp, f)

    # ── 6. 1D-CNN (PyTorch) ───────────────────────────────────────────────────
    log.info("\n[6/6] Training 1D-CNN ...")
    t0 = time.time()
    pred_cnn, cnn_model = train_cnn(
        X_train, y_train, X_test, y_test,
        num_classes=num_classes, epochs=15, batch_size=512
    )
    t1 = time.time()
    res = evaluate("1D-CNN", y_test, pred_cnn, label_names, t1 - t0)
    all_results.append(res)
    torch.save(cnn_model.state_dict(), MODELS_DIR / f"{dataset}_cnn.pt")

    # ── Summary Table ─────────────────────────────────────────────────────────
    log.info(f"\n\n{'='*65}")
    log.info(f"  BASELINE COMPARISON SUMMARY  ({dataset.upper()})")
    log.info(f"{'='*65}")
    log.info(f"  {'Model':<22} {'Acc':>7} {'MacroF1':>9} {'BalAcc':>8} {'Time(s)':>9}")
    log.info(f"  {'-'*60}")
    for r in sorted(all_results, key=lambda x: x["macro_f1"], reverse=True):
        log.info(
            f"  {r['model']:<22} "
            f"{r['accuracy']:>7.4f} "
            f"{r['macro_f1']:>9.4f} "
            f"{r['balanced_accuracy']:>8.4f} "
            f"{str(r['train_time_sec']):>9}"
        )
    log.info(f"{'='*65}\n")

    # Save results JSON
    out_path = RESULTS_DIR / f"{dataset}_baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Results saved → {out_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cic", "unsw", "both"],
                        default="cic")
    parser.add_argument("--sample",  type=int, default=None,
                        help="Max rows per split (e.g. 100000 for speed)")
    args = parser.parse_args()

    if args.dataset in ("cic", "both"):
        run_baselines("cic", sample_n=args.sample)
    if args.dataset in ("unsw", "both"):
        run_baselines("unsw", sample_n=args.sample)
