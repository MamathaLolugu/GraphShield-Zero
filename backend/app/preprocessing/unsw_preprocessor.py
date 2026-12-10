"""
GraphShield-Zero — Phase 3: UNSW-NB15 Preprocessor
====================================================
Loads, cleans, normalizes and splits the UNSW-NB15 dataset.

Key differences from CIC-IDS2017:
 - Has pre-made train/test CSV splits (we create val from the train split).
 - Has both numeric and categorical columns (proto, service, state).
 - Target column is 'attack_cat' (category) and 'label' (0/1 binary).
 - We use 'attack_cat' for multi-class training.
 - Has actual src/dst IP columns (we use proto+service as node types instead).
"""

import os
import sys
import json
import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.utils.class_weight import compute_class_weight

# ── Path setup ──────────────────────────────────────────────────────────────
# backend/app/preprocessing/unsw_preprocessor.py → parents[3] = project root
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

try:
    from app.config import CFG
    RAW_DIR  = CFG.unsw_raw
    PROC_DIR = CFG.unsw_processed
except Exception:
    RAW_DIR  = ROOT / "data/raw/UNSW-NB15"
    PROC_DIR = ROOT / "data/processed/unsw"

PROC_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LABEL_COL    = "attack_cat"
BINARY_COL   = "label"       # 0=benign, 1=attack
SEED         = 42
VAL_RATIO    = 0.15          # fraction of train split to use as validation

# Categorical columns that need encoding
CATEGORICAL_COLS = ["proto", "service", "state"]

# Columns to drop (IPs leak label; id cols not useful for ML)
COLS_TO_DROP = [
    "srcip", "dstip", "sport", "dsport",
    "stime", "ltime",
    "id",
]


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9_]", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return df


def load_unsw(raw_dir: Path):
    """
    Load UNSW-NB15 train and test CSV files.
    Returns (df_train_raw, df_test_raw).
    """
    files = sorted(raw_dir.glob("*.csv"))
    log.info(f"Found {len(files)} CSV files in {raw_dir}")
    for f in files:
        log.info(f"  {f.name}")

    # Identify train / test files
    train_files = [f for f in files if "train" in f.name.lower() or "UNSW_NB15_training" in f.name]
    test_files  = [f for f in files if "test"  in f.name.lower() or "UNSW_NB15_testing"  in f.name]
    all_files   = [f for f in files if f not in train_files and f not in test_files]

    if train_files and test_files:
        log.info("Found explicit train/test split files.")
        df_train = pd.concat([pd.read_csv(f, low_memory=False) for f in train_files], ignore_index=True)
        df_test  = pd.concat([pd.read_csv(f, low_memory=False) for f in test_files],  ignore_index=True)
    else:
        # All files together — split manually
        log.info("No explicit train/test files. Using all files, splitting manually.")
        df_all   = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
        n_train  = int(len(df_all) * 0.70)
        df_train = df_all.iloc[:n_train]
        df_test  = df_all.iloc[n_train:]

    df_train = clean_columns(df_train)
    df_test  = clean_columns(df_test)
    log.info(f"Train raw: {df_train.shape[0]:,} rows | Test raw: {df_test.shape[0]:,} rows")
    return df_train, df_test


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Normalize attack_cat
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].fillna("Normal").str.strip().str.title()
        # Benign rows in UNSW-NB15 often have empty attack_cat → map to 'Normal'
        df[LABEL_COL] = df[LABEL_COL].replace({"": "Normal", "nan": "Normal"})

    df.dropna(subset=[LABEL_COL], inplace=True)
    df.drop_duplicates(inplace=True)
    return df


def encode_categoricals(df_train, df_val, df_test, cat_cols):
    """
    Fit OrdinalEncoder on training data only.
    Maps unseen categories in val/test to 0 (unknown bucket).
    """
    # Only encode cols that actually exist
    cat_cols = [c for c in cat_cols if c in df_train.columns]
    if not cat_cols:
        return df_train, df_val, df_test, None, []

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df_train = df_train.copy()
    df_val   = df_val.copy()
    df_test  = df_test.copy()

    df_train[cat_cols] = enc.fit_transform(df_train[cat_cols].astype(str))
    df_val[cat_cols]   = enc.transform(df_val[cat_cols].astype(str))
    df_test[cat_cols]  = enc.transform(df_test[cat_cols].astype(str))

    log.info(f"Encoded categorical columns: {cat_cols}")
    return df_train, df_val, df_test, enc, cat_cols


def run_unsw_preprocessing(
    raw_dir: Path   = RAW_DIR,
    proc_dir: Path  = PROC_DIR,
    max_rows: int   = None,
    seed: int       = SEED,
) -> dict:
    """Full UNSW-NB15 preprocessing pipeline."""
    np.random.seed(seed)
    report = {}

    log.info("=" * 60)
    log.info("STEP 1: Loading UNSW-NB15 CSV files")
    log.info("=" * 60)
    df_train_raw, df_test_raw = load_unsw(raw_dir)
    report["raw_train_rows"] = len(df_train_raw)
    report["raw_test_rows"]  = len(df_test_raw)

    # Row limit for quick testing
    if max_rows:
        half = max_rows // 2
        if len(df_train_raw) > half:
            df_train_raw = df_train_raw.sample(half, random_state=seed)
        if len(df_test_raw) > half:
            df_test_raw  = df_test_raw.sample(half, random_state=seed)

    log.info("\nSTEP 2: Cleaning data")
    df_train_raw = clean_data(df_train_raw)
    df_test_raw  = clean_data(df_test_raw)

    # Drop unwanted columns
    for col in COLS_TO_DROP:
        for df in [df_train_raw, df_test_raw]:
            if col in df.columns:
                df.drop(columns=[col], inplace=True)

    # Drop binary label col (we use attack_cat for multiclass)
    for df in [df_train_raw, df_test_raw]:
        if BINARY_COL in df.columns:
            df.drop(columns=[BINARY_COL], inplace=True)

    # Class distribution
    class_dist = df_train_raw[LABEL_COL].value_counts().to_dict()
    report["class_distribution"] = class_dist
    log.info("\nClass distribution (train):")
    for cls, cnt in class_dist.items():
        log.info(f"  {cls:<30} {cnt:>8,}")

    # Carve validation from train
    n_val    = int(len(df_train_raw) * VAL_RATIO)
    df_val   = df_train_raw.iloc[-n_val:].copy()
    df_train = df_train_raw.iloc[:-n_val].copy()
    df_test  = df_test_raw.copy()
    log.info(f"\nSplit → Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")

    # Identify feature columns
    meta_cols   = [LABEL_COL]
    all_num_cols = [c for c in df_train.columns
                    if c not in meta_cols and c not in CATEGORICAL_COLS
                    and pd.api.types.is_numeric_dtype(df_train[c])]
    feature_cols = all_num_cols + [c for c in CATEGORICAL_COLS if c in df_train.columns]
    report["n_features"] = len(feature_cols)
    report["n_classes"]  = df_train[LABEL_COL].nunique()

    # Encode categoricals
    df_train, df_val, df_test, cat_enc, cat_cols_used = encode_categoricals(
        df_train, df_val, df_test, CATEGORICAL_COLS
    )

    # Encode labels
    le = LabelEncoder()
    le.fit(df_train[LABEL_COL])
    y_train = le.transform(df_train[LABEL_COL])

    def safe_transform(arr):
        result = np.full(len(arr), -1, dtype=int)
        known = set(le.classes_)
        for i, lbl in enumerate(arr):
            if lbl in known:
                result[i] = le.transform([lbl])[0]
        return result

    y_val  = safe_transform(df_val[LABEL_COL].values)
    y_test = safe_transform(df_test[LABEL_COL].values)
    report["class_names"] = list(le.classes_)
    log.info(f"\nLabel classes ({len(le.classes_)}): {list(le.classes_)}")

    # Feature matrices
    X_train = df_train[feature_cols].values.astype(np.float32)
    X_val   = df_val[feature_cols].values.astype(np.float32)
    X_test  = df_test[feature_cols].values.astype(np.float32)

    # Handle remaining NaNs
    for X in [X_train, X_val, X_test]:
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale features
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    # Class weights
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    report["class_weights"] = {int(c): float(w) for c, w in zip(np.unique(y_train), cw)}

    # Save splits
    log.info("\nSTEP 3: Saving processed data")
    for split, X_sc, y, df_sp in [
        ("train", X_train_sc, y_train, df_train),
        ("val",   X_val_sc,   y_val,   df_val),
        ("test",  X_test_sc,  y_test,  df_test),
    ]:
        out_df = pd.DataFrame(X_sc, columns=feature_cols)
        out_df[LABEL_COL]       = df_sp[LABEL_COL].values
        out_df["label_encoded"] = y
        out_path = proc_dir / f"{split}.csv"
        out_df.to_csv(out_path, index=False)
        log.info(f"  Saved {split}.csv ({len(out_df):,} rows) → {out_path}")
        report[f"{split}_rows"] = len(out_df)
        report[f"{split}_path"] = str(out_path)

    # Save artifacts
    for name, obj in [
        ("scaler.pkl",          scaler),
        ("label_encoder.pkl",   le),
        ("cat_encoder.pkl",     cat_enc),
    ]:
        if obj is not None:
            with open(proc_dir / name, "wb") as f:
                pickle.dump(obj, f)
            log.info(f"  Saved {name}")

    with open(proc_dir / "feature_names.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    report_path = proc_dir / "preprocessing_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    log.info("\n" + "=" * 60)
    log.info("UNSW-NB15 preprocessing COMPLETE")
    log.info("=" * 60)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_rows", type=int, default=None)
    args = parser.parse_args()
    summary = run_unsw_preprocessing(max_rows=args.max_rows)
    print("\nSummary:")
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
