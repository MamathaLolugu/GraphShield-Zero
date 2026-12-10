"""
GraphShield-Zero -- Phase 1: Dataset Inspection & Verification
==============================================================
Run from project root:
    python scripts/dataset_inspect.py

Checks both CIC-IDS2017 and UNSW-NB15 for:
  - File presence and sizes
  - Row/column counts
  - Missing, Inf, duplicate values
  - Label distributions
  - Zero-variance columns
  - Graph construction suitability

Output:
  - Console report (ASCII-safe for Windows)
  - experiments/phase1_dataset_report.json
"""

import os, sys, json, glob, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")

ROOT     = Path(__file__).resolve().parent.parent
CIC_DIR  = ROOT / "data/raw/CIC-IDS2017/MachineLearningCSV/MachineLearningCVE"
UNSW_DIR = ROOT / "data/raw/UNSW-NB15"
OUT_DIR  = ROOT / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT = {}
DIV = "=" * 70

def section(title):   print(f"\n{DIV}\n  {title}\n{DIV}")
def sub(title):       print(f"\n  >>> {title}")
def ok(msg):          print(f"  [OK]   {msg}")
def warn(msg):        print(f"  [WARN] {msg}")
def info(msg):        print(f"  [INFO] {msg}")


# ─────────────────────────────────────────────
# Core inspection function
# ─────────────────────────────────────────────
def inspect_df(df, name, label_col):
    r = {}
    r["name"]  = name
    r["rows"]  = df.shape[0]
    r["cols"]  = df.shape[1]

    num_df   = df.select_dtypes(include=[np.number])
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    r["categorical_columns"]    = obj_cols
    r["numeric_columns_count"]  = len(num_df.columns)

    # -- Missing values --
    missing      = df.isnull().sum()
    missing_cols = missing[missing > 0]
    r["missing_value_cols"] = {k: int(v) for k, v in missing_cols.items()}
    r["total_missing"]      = int(missing.sum())
    if r["total_missing"] == 0:
        ok("No missing values.")
    else:
        warn(f"{r['total_missing']:,} missing cells across {len(missing_cols)} columns.")
        for col, cnt in missing_cols.items():
            info(f"  {col}: {cnt:,} missing ({cnt/r['rows']*100:.2f}%)")

    # -- Infinite values --
    inf_mask   = np.isinf(num_df)
    inf_counts = inf_mask.sum()
    inf_cols   = inf_counts[inf_counts > 0]
    r["inf_value_cols"] = {k: int(v) for k, v in inf_cols.items()}
    r["total_inf"]      = int(inf_mask.sum().sum())
    if r["total_inf"] == 0:
        ok("No infinite values.")
    else:
        warn(f"{r['total_inf']:,} Inf values across {len(inf_cols)} columns.")
        for col, cnt in inf_cols.items():
            info(f"  {col}: {cnt:,}")

    # -- Duplicate rows --
    dups = df.duplicated().sum()
    r["duplicate_rows"] = int(dups)
    if dups == 0:
        ok("No duplicate rows.")
    else:
        warn(f"{dups:,} duplicate rows ({dups/r['rows']*100:.2f}%)")

    # -- Label distribution --
    if label_col and label_col in df.columns:
        vc = df[label_col].value_counts()
        r["label_column"]    = label_col
        r["num_classes"]     = int(df[label_col].nunique())
        r["class_dist"]      = {str(k): int(v) for k, v in vc.items()}
        r["imbalance_ratio"] = round(float(vc.max() / vc.min()), 2) if vc.min() > 0 else "inf"
        print(f"\n  Label column: '{label_col}' | {r['num_classes']} classes")
        for lbl, cnt in vc.items():
            pct = cnt / r["rows"] * 100
            bar = "#" * int(pct / 2)
            print(f"    {str(lbl):<35} {cnt:>9,}  ({pct:5.1f}%)  {bar}")
        info(f"Imbalance ratio: {r['imbalance_ratio']}x")

    # -- Zero-variance columns --
    std_df = num_df.std()
    zv     = std_df[std_df == 0].index.tolist()
    r["zero_variance_cols"] = zv
    if zv:
        warn(f"{len(zv)} zero-variance columns: {zv}")
    else:
        ok("No zero-variance columns.")

    # -- Columns with very large max values (outliers) --
    stats     = num_df.describe().T
    high_max  = stats[stats["max"] > 1e9]
    r["cols_with_extreme_max"] = list(high_max.index)
    if len(high_max):
        warn(f"{len(high_max)} columns have max > 1 billion (likely require log-scaling).")

    # -- Negative values --
    neg_cols = [c for c in num_df.columns if (num_df[c].dropna() < 0).any()]
    r["negative_value_cols"] = neg_cols[:20]
    info(f"Columns with negative values: {len(neg_cols)}")

    return r


# ─────────────────────────────────────────────
# SECTION 1 — CIC-IDS2017
# ─────────────────────────────────────────────
section("SECTION 1: CIC-IDS2017 Dataset Inspection")

cic_files = sorted(glob.glob(str(CIC_DIR / "*.csv")))
info(f"Found {len(cic_files)} CSV files in: {CIC_DIR}")

REPORT["CIC_IDS2017"] = {"files": {}, "num_files": len(cic_files)}
all_labels = defaultdict(int)
all_cols   = None
agg        = {"rows": 0, "missing": 0, "inf": 0, "dups": 0}

for fp in cic_files:
    fname    = os.path.basename(fp)
    size_mb  = os.path.getsize(fp) / 1024**2
    sub(f"{fname}  ({size_mb:.1f} MB)")

    df = pd.read_csv(fp, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    label_col = "Label" if "Label" in df.columns else None

    fr = inspect_df(df, fname, label_col)
    fr["size_mb"] = round(size_mb, 2)
    REPORT["CIC_IDS2017"]["files"][fname] = fr

    agg["rows"]    += fr["rows"]
    agg["missing"] += fr["total_missing"]
    agg["inf"]     += fr["total_inf"]
    agg["dups"]    += fr["duplicate_rows"]

    if label_col and label_col in df.columns:
        for lbl, cnt in df[label_col].value_counts().items():
            all_labels[lbl] += cnt
    if all_cols is None:
        all_cols = list(df.columns)
    del df

# Aggregate summary
section("CIC-IDS2017 AGGREGATE SUMMARY")
info(f"Total files    : {len(cic_files)}")
info(f"Total rows     : {agg['rows']:,}")
info(f"Total missing  : {agg['missing']:,}")
info(f"Total Inf      : {agg['inf']:,}")
info(f"Total dups     : {agg['dups']:,}")
info(f"Total features : {len(all_cols) if all_cols else 0}")

print("\n  All columns:")
for i, col in enumerate(all_cols or []):
    print(f"    [{i:02d}] {col}")

print("\n  Combined Label Distribution:")
total = sum(all_labels.values())
for lbl, cnt in sorted(all_labels.items(), key=lambda x: -x[1]):
    pct = cnt / total * 100
    bar = "#" * int(pct / 2)
    print(f"    {str(lbl):<35} {cnt:>9,}  ({pct:5.1f}%)  {bar}")

REPORT["CIC_IDS2017"]["aggregate"] = {
    **agg,
    "num_features": len(all_cols) if all_cols else 0,
    "columns": all_cols,
    "combined_label_dist": {str(k): int(v) for k, v in sorted(all_labels.items(), key=lambda x: -x[1])}
}

print("\n  Graph Construction Notes (CIC-IDS2017):")
print("    - Destination Port  -> proxy for node identifier (port groups)")
print("    - Flow Duration     -> temporal edge attribute")
print("    - 78 numerical features -> edge attributes")
print("    - Label             -> supervised target")
print("    - No raw IP columns in ML CSV -> port-based node proxy")
print("    - No timestamp column -> file-day ordering as chronological proxy")


# ─────────────────────────────────────────────
# SECTION 2 — UNSW-NB15
# ─────────────────────────────────────────────
section("SECTION 2: UNSW-NB15 Dataset Inspection")

REPORT["UNSW_NB15"] = {"files": {}}

for split, fn in [("train", "UNSW_NB15_training-set.csv"), ("test", "UNSW_NB15_testing-set.csv")]:
    fp = UNSW_DIR / fn
    if not fp.exists():
        warn(f"File not found: {fp}")
        continue

    size_mb = os.path.getsize(fp) / 1024**2
    sub(f"{fn}  ({size_mb:.1f} MB)  [{split}]")

    df = pd.read_csv(fp, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()

    fr = inspect_df(df, fn, "attack_cat")
    fr["size_mb"] = round(size_mb, 2)
    fr["split"]   = split
    fr["columns"] = list(df.columns)

    if "label" in df.columns:
        binary = df["label"].value_counts().to_dict()
        fr["binary_label_dist"] = {str(k): int(v) for k, v in binary.items()}
        info(f"Binary label: {binary}")

    REPORT["UNSW_NB15"]["files"][fn] = fr
    del df

print("\n  Graph Construction Notes (UNSW-NB15):")
print("    - proto   -> categorical protocol (tcp/udp/icmp) -> edge type")
print("    - service -> application service -> edge feature")
print("    - state   -> connection state -> edge feature")
print("    - spkts/dpkts/sbytes/dbytes -> flow volume -> edge weight")
print("    - dur     -> duration -> temporal signal")
print("    - attack_cat -> multi-class target | label -> binary target")

REPORT["UNSW_NB15"]["graph_node_proxy"] = "proto + service combination"


# ─────────────────────────────────────────────
# SECTION 3 — Cross-Dataset Compatibility
# ─────────────────────────────────────────────
section("SECTION 3: Cross-Dataset Compatibility (Experiment E3)")
print("""
  CIC-IDS2017  : 79 features, 10 classes (8 attack types + BENIGN)
  UNSW-NB15    : 45 features, 10 classes (9 attack types + Normal)

  Direct feature-level transfer: NOT possible (different column sets).
  Label remapping for E3 (4-class common scheme):
    CIC BENIGN                             -> BENIGN
    CIC DoS Hulk/GoldenEye/slowloris/etc   -> DoS
    CIC PortScan                           -> Scan
    CIC DDoS/FTP-Patator/SSH-Patator/Bot   -> OTHER

    UNSW Normal                            -> BENIGN
    UNSW DoS                               -> DoS
    UNSW Reconnaissance                    -> Scan
    UNSW Generic/Exploits/Fuzzers/etc      -> OTHER

  E3 Plan: Train on CIC; evaluate open-set score on UNSW remapped classes.
""")

REPORT["cross_dataset"] = {
    "cic_features": len(all_cols) if all_cols else 0,
    "unsw_features": 45,
    "direct_transfer": False,
    "remap_scheme": "BENIGN / DoS / Scan / OTHER",
    "E3_plan": "CIC-trained model open-set evaluated on UNSW"
}


# ─────────────────────────────────────────────
# SECTION 4 — Preprocessing Requirements
# ─────────────────────────────────────────────
section("SECTION 4: Preprocessing Requirements Summary (Phase 3 Preview)")
print("""
  Steps required for BOTH datasets:
    1. Strip whitespace from column names          (already needed -- confirmed)
    2. Remove exact duplicate rows                 (CIC has duplicates)
    3. Replace Inf with NaN; impute or drop        (CIC has Inf values)
    4. Drop/impute remaining NaN                   (check per-column)
    5. Encode categorical features (proto/service) (UNSW only)
    6. Remove zero-variance columns                (drop -- no information)
    7. StandardScaler normalization (TRAIN only)   (apply to val/test)
    8. LabelEncoder for target labels              (both datasets)
    9. Stratified train/val/test split             (preserve time order)
   10. Save to data/processed/

  Anti-leakage rules:
    - Scaler fitted on TRAIN data only
    - Applied identically to VAL and TEST
    - Open-set threshold chosen using VAL only
    - No shuffling across chronological time-window boundaries (CIC)

  Zero-day held-out experiment (E2):
    - Hold out 'Bot' class from CIC supervised training
    - Evaluate as UNKNOWN class using open-set head
    - Document class split clearly
""")

REPORT["preprocessing_steps"] = 10
REPORT["zero_day_held_out"]   = "Bot (CIC-IDS2017) or Worms (UNSW-NB15)"


# ─────────────────────────────────────────────
# Save full JSON report
# ─────────────────────────────────────────────
rp = OUT_DIR / "phase1_dataset_report.json"
with open(rp, "w", encoding="utf-8") as f:
    json.dump(REPORT, f, indent=2, default=str)

section("Phase 1 COMPLETE")
print(f"  Full report saved to: {rp}")
print("  Next step: Approve Phase 1 --> Start Phase 2 (Environment Setup)")
