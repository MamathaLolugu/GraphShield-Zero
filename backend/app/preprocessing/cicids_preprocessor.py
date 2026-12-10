"""
GraphShield-Zero — Phase 3: CIC-IDS2017 Preprocessor
======================================================
Loads, cleans, normalizes and splits the CIC-IDS2017 dataset.

What this module does (beginner explanation):
 1. Loads all CSV files from the CIC-IDS2017 folder.
 2. Cleans column names (removes spaces / special chars).
 3. Drops duplicate rows and rows with infinite / NaN values.
 4. Encodes the label column (attack class → integer).
 5. Removes the held-out zero-day class ('Bot') from training.
 6. Splits data chronologically: train 70% | val 15% | test 15%.
 7. Fits StandardScaler ONLY on train split → applies to val/test.
 8. Saves processed CSVs + the fitted scaler + label encoder.

Anti-leakage rules:
 - Scaler fitted on TRAIN only.
 - Threshold for open-set detection will be set on VAL only.
 - 'Bot' class never seen during training (zero-day simulation).
"""

import os
import sys
import json
import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# ── Path setup ──────────────────────────────────────────────────────────────
# backend/app/preprocessing/cicids_preprocessor.py → parents[3] = project root
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

try:
    from app.config import CFG
    RAW_DIR       = CFG.cic_raw
    PROC_DIR      = CFG.cic_processed
    ZERODAY_CLASS = CFG.cic_zero_day
except Exception:
    RAW_DIR       = ROOT / "data/raw/CIC-IDS2017/MachineLearningCSV/MachineLearningCVE"
    PROC_DIR      = ROOT / "data/processed/cicids"
    ZERODAY_CLASS = "Bot"

PROC_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Columns to drop (mostly constant or leak-prone) ─────────────────────────
COLS_TO_DROP = [
    "flow_id", "source_ip", "source_port",
    "destination_ip", "destination_port",
    "timestamp",
    # duplicates found in Phase 1
]

# Target label column (after name cleaning)
LABEL_COL = "label"

# Random seed for reproducibility
SEED = 42


# ── Helper: clean column names ───────────────────────────────────────────────
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing spaces from column names, lowercase everything."""
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9_]", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return df


# ── Helper: load all CSV files ───────────────────────────────────────────────
def load_all_csvs(raw_dir: Path) -> pd.DataFrame:
    """
    Load every CSV inside raw_dir and stack them vertically.
    Files are sorted in TRUE chronological order (Mon→Tue→Wed→Thu→Fri)
    NOT alphabetically, because alphabetical puts Friday before Monday.
    """
    # Day-of-week ordering prefix for sorting
    DAY_ORDER = {
        "monday": 0, "tuesday": 1, "wednesday": 2,
        "thursday": 3, "friday": 4,
    }
    # Within Thursday/Friday: morning before afternoon
    TIME_ORDER = {"morning": 0, "afternoon": 1}

    def sort_key(p: Path) -> tuple:
        name  = p.name.lower()
        day   = next((v for k, v in DAY_ORDER.items() if k in name), 9)
        time  = next((v for k, v in TIME_ORDER.items() if k in name), 0)
        # Further disambiguate Friday afternoon files by name length
        return (day, time, p.name)

    csv_files = sorted(raw_dir.glob("*.csv"), key=sort_key)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames = []
    for f in csv_files:
        log.info(f"Loading {f.name}  ...")
        df = pd.read_csv(f, low_memory=False)
        df = clean_columns(df)
        df["_source_file"] = f.name   # keep file name as time proxy
        frames.append(df)
        log.info(f"  → {len(df):,} rows, {df.shape[1]} cols")

    combined = pd.concat(frames, ignore_index=True)
    log.info(f"Combined dataset: {combined.shape[0]:,} rows × {combined.shape[1]} cols")
    return combined


# ── Helper: clean data ───────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Replace infinite values with NaN then drop.
    2. Drop fully duplicate rows.
    3. Standardize label text.
    """
    n_before = len(df)

    # Replace inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows where label is NaN (can't train without labels)
    df.dropna(subset=[LABEL_COL], inplace=True)

    # Drop rows with any remaining NaN in feature columns
    df.dropna(inplace=True)

    # Drop exact duplicates
    df.drop_duplicates(inplace=True)

    n_after = len(df)
    log.info(f"Rows after cleaning: {n_after:,}  (removed {n_before - n_after:,})")

    # Standardize label strings
    df[LABEL_COL] = (
        df[LABEL_COL]
        .str.strip()
        .str.title()   # e.g. "web attack – xss" → "Web Attack – Xss"
    )
    # Normalize known variations
    label_map = {
        "Web Attack \x96 Brute Force": "Web Attack Brute Force",
        "Web Attack \x96 Xss":          "Web Attack Xss",
        "Web Attack \x96 Sql Injection": "Web Attack Sql Injection",
        "Web Attack  Brute Force":      "Web Attack Brute Force",
        "Web Attack  Xss":              "Web Attack Xss",
        "Web Attack  Sql Injection":    "Web Attack Sql Injection",
    }
    df[LABEL_COL] = df[LABEL_COL].replace(label_map)

    return df


# ── Helper: separate zero-day class ─────────────────────────────────────────
def separate_zeroday(df: pd.DataFrame, zeroday_class: str):
    """
    Remove the held-out zero-day class from the main dataframe.
    Returns (df_known, df_zeroday).
    """
    mask_zd   = df[LABEL_COL] == zeroday_class
    df_zeroday = df[mask_zd].copy()
    df_known   = df[~mask_zd].copy()
    log.info(f"Zero-day class '{zeroday_class}': {len(df_zeroday):,} rows held out.")
    log.info(f"Known-class rows for training/eval: {len(df_known):,}")
    return df_known, df_zeroday


# ── Helper: drop unwanted columns ───────────────────────────────────────────
def drop_unwanted_cols(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Keep only specified feature columns + label + source file."""
    keep = [c for c in feature_cols if c in df.columns] + [LABEL_COL, "_source_file"]
    return df[keep].copy()


# ── Helper: chronological split ─────────────────────────────────────────────
def chronological_split(df: pd.DataFrame, train_ratio=0.70, val_ratio=0.15):
    """
    Split preserving file (day) order:
      - train: first 70% of rows
      - val:   next 15%
      - test:  final 15%
    No shuffling across days to prevent data leakage.
    """
    n = len(df)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    df_train = df.iloc[:n_train].copy()
    df_val   = df.iloc[n_train : n_train + n_val].copy()
    df_test  = df.iloc[n_train + n_val :].copy()

    log.info(f"Split → Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")
    return df_train, df_val, df_test


# ── Helper: encode labels ────────────────────────────────────────────────────
def encode_labels(df_train, df_val, df_test):
    """
    Fit LabelEncoder on training labels only.
    Returns encoded arrays + the fitted encoder.
    """
    le = LabelEncoder()
    le.fit(df_train[LABEL_COL])

    y_train = le.transform(df_train[LABEL_COL])
    # Val/test may have unseen labels (shouldn't happen for known classes, but guard anyway)
    def safe_transform(arr):
        result = np.zeros(len(arr), dtype=int)
        for i, lbl in enumerate(arr):
            if lbl in le.classes_:
                result[i] = le.transform([lbl])[0]
            else:
                result[i] = -1   # unknown
        return result

    y_val  = safe_transform(df_val[LABEL_COL].values)
    y_test = safe_transform(df_test[LABEL_COL].values)

    log.info(f"Label classes ({len(le.classes_)}): {list(le.classes_)}")
    return y_train, y_val, y_test, le


# ── Helper: scale features ───────────────────────────────────────────────────
def scale_features(X_train, X_val, X_test):
    """
    Fit StandardScaler on X_train ONLY.
    Apply (transform) to val and test.
    This prevents data leakage.
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_val_sc, X_test_sc, scaler


# ── Main preprocessing function ──────────────────────────────────────────────
def run_cicids_preprocessing(
    raw_dir: Path   = RAW_DIR,
    proc_dir: Path  = PROC_DIR,
    zeroday_class: str = ZERODAY_CLASS,
    max_rows: int   = None,   # set for quick testing (e.g. max_rows=50000)
    seed: int       = SEED,
) -> dict:
    """
    Full CIC-IDS2017 preprocessing pipeline.
    Returns a summary dict with paths and statistics.
    """
    np.random.seed(seed)
    report = {}

    # 1. Load
    log.info("=" * 60)
    log.info("STEP 1: Loading CIC-IDS2017 CSV files")
    log.info("=" * 60)
    df = load_all_csvs(raw_dir)
    report["raw_rows"] = len(df)
    report["raw_cols"] = df.shape[1]

    # Optional row limit for quick testing
    if max_rows and len(df) > max_rows:
        log.warning(f"Sampling {max_rows:,} rows for quick test mode.")
        df = df.sample(n=max_rows, random_state=seed)

    # 2. Clean
    log.info("\nSTEP 2: Cleaning data")
    df = clean_data(df)
    report["clean_rows"] = len(df)

    # 3. Identify feature columns (all numeric columns except label + meta)
    meta_cols = [LABEL_COL, "_source_file"]
    feature_cols = [c for c in df.columns if c not in meta_cols
                    and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    report["n_features"] = len(feature_cols)
    log.info(f"Feature columns: {len(feature_cols)}")

    # 4. Class distribution
    class_dist = df[LABEL_COL].value_counts().to_dict()
    report["class_distribution_before_split"] = class_dist
    log.info("\nClass distribution (before split):")
    for cls, cnt in class_dist.items():
        log.info(f"  {cls:<45} {cnt:>8,}")

    # 5. Separate zero-day
    log.info(f"\nSTEP 3: Separating zero-day class: '{zeroday_class}'")
    df_known, df_zeroday = separate_zeroday(df, zeroday_class)
    report["zeroday_class"]     = zeroday_class
    report["zeroday_rows"]      = len(df_zeroday)
    report["known_class_rows"]  = len(df_known)

    # 6. Chronological split
    log.info("\nSTEP 4: Chronological train/val/test split")
    df_train, df_val, df_test = chronological_split(df_known)

    # 7. Encode labels
    log.info("\nSTEP 5: Encoding labels")
    y_train, y_val, y_test, le = encode_labels(df_train, df_val, df_test)
    report["n_classes"] = len(le.classes_)
    report["class_names"] = list(le.classes_)

    # 8. Extract feature matrices
    X_train = df_train[feature_cols].values.astype(np.float32)
    X_val   = df_val[feature_cols].values.astype(np.float32)
    X_test  = df_test[feature_cols].values.astype(np.float32)

    # Prepare zero-day features (use same feature_cols)
    df_zeroday_feat = df_zeroday[feature_cols].copy()
    df_zeroday_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_zeroday_feat.fillna(0.0, inplace=True)
    X_zeroday = df_zeroday_feat.values.astype(np.float32)

    # 9. Scale features (fit ONLY on train)
    log.info("\nSTEP 6: Scaling features (fit on train only)")
    X_train_sc, X_val_sc, X_test_sc, scaler = scale_features(X_train, X_val, X_test)
    X_zeroday_sc = scaler.transform(X_zeroday)   # apply train scaler

    # 10. Compute class weights for imbalanced training
    classes_array = np.unique(y_train)
    class_weights = compute_class_weight("balanced", classes=classes_array, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_array, class_weights)}
    report["class_weights"] = class_weight_dict

    # 11. Save processed data
    log.info("\nSTEP 7: Saving processed data")

    # Feature CSV files (with label)
    for split, X_sc, y, df_split in [
        ("train", X_train_sc, y_train, df_train),
        ("val",   X_val_sc,   y_val,   df_val),
        ("test",  X_test_sc,  y_test,  df_test),
    ]:
        out_df = pd.DataFrame(X_sc, columns=feature_cols)
        out_df[LABEL_COL]      = df_split[LABEL_COL].values
        out_df["label_encoded"] = y
        out_path = proc_dir / f"{split}.csv"
        out_df.to_csv(out_path, index=False)
        log.info(f"  Saved {split}.csv → {out_path} ({len(out_df):,} rows)")
        report[f"{split}_rows"] = len(out_df)
        report[f"{split}_path"] = str(out_path)

    # Zero-day CSV
    zd_df = pd.DataFrame(X_zeroday_sc, columns=feature_cols)
    zd_df[LABEL_COL] = df_zeroday[LABEL_COL].values
    zd_df["label_encoded"] = -1   # unknown during training
    zd_path = proc_dir / "zeroday_held_out.csv"
    zd_df.to_csv(zd_path, index=False)
    log.info(f"  Saved zeroday_held_out.csv → {zd_path} ({len(zd_df):,} rows)")
    report["zeroday_path"] = str(zd_path)

    # Scaler
    scaler_path = proc_dir / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    log.info(f"  Saved scaler → {scaler_path}")
    report["scaler_path"] = str(scaler_path)

    # Label encoder
    le_path = proc_dir / "label_encoder.pkl"
    with open(le_path, "wb") as f:
        pickle.dump(le, f)
    log.info(f"  Saved label encoder → {le_path}")
    report["label_encoder_path"] = str(le_path)

    # Feature names list
    feat_path = proc_dir / "feature_names.json"
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f, indent=2)
    log.info(f"  Saved feature_names.json → {feat_path}")
    report["feature_names_path"] = str(feat_path)

    # Summary report
    report_path = proc_dir / "preprocessing_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"\n  Preprocessing report → {report_path}")

    log.info("\n" + "=" * 60)
    log.info("CIC-IDS2017 preprocessing COMPLETE")
    log.info("=" * 60)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Limit rows for quick test (e.g. 50000)")
    args = parser.parse_args()
    summary = run_cicids_preprocessing(max_rows=args.max_rows)
    print("\nSummary:")
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
