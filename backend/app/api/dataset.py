"""Dataset information and upload API router."""
import io, json, pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import CFG

router = APIRouter()


class DatasetInfo(BaseModel):
    dataset: str
    split: str
    rows: int
    features: int
    classes: int
    class_names: list
    class_distribution: dict


@router.get("/dataset/info/{dataset}")
async def get_dataset_summary(dataset: str):
    """Return high-level summary metadata for a preprocessed dataset."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(404, "dataset must be 'cic' or 'unsw'")

    proc_dir = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    report_path = proc_dir / "preprocessing_report.json"
    if not report_path.exists():
        raise HTTPException(404, f"Preprocessing report not found for {dataset}")

    with open(report_path) as f:
        rep = json.load(f)

    total_rows = rep.get("raw_rows") or (
        rep.get("raw_train_rows", 0) + rep.get("raw_test_rows", 0)
    )
    return {
        "dataset":      dataset,
        "name":         "CIC-IDS2017" if dataset == "cic" else "UNSW-NB15",
        "total_rows":   f"{total_rows:,}",
        "num_features": rep.get("n_features", 0),
        "train_rows":   f"{rep.get('train_rows', 0):,}",
        "val_rows":     f"{rep.get('val_rows', 0):,}",
        "test_rows":    f"{rep.get('test_rows', 0):,}",
        "num_classes":  f"{rep.get('n_classes', 0)} known",
        "class_names":  rep.get("class_names", []),
        "zeroday_class": rep.get("zeroday_class", "Bot" if dataset == "cic" else "Worms"),
    }


@router.get("/dataset/stats/{dataset}")
async def get_dataset_stats(dataset: str):
    """Return class distribution statistics for a preprocessed dataset."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(404, "dataset must be 'cic' or 'unsw'")

    proc_dir = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    report_path = proc_dir / "preprocessing_report.json"
    if not report_path.exists():
        raise HTTPException(404, f"Preprocessing report not found for {dataset}")

    with open(report_path) as f:
        rep = json.load(f)

    raw_dist = (
        rep.get("class_distribution_before_split")
        or rep.get("class_distribution")
        or {}
    )
    zd = rep.get("zeroday_class", "Bot" if dataset == "cic" else "Worms")
    dist_list = []
    for cls, cnt in sorted(raw_dist.items(), key=lambda kv: kv[1], reverse=True):
        label = f"{cls} (held-out)" if cls == zd else cls
        dist_list.append([label, int(cnt)])

    return {
        "dataset": dataset,
        "class_distribution": dist_list,
    }


@router.get("/dataset/preview/{dataset}")
async def preview_dataset_default(dataset: str, n: int = 10):
    """Return first n rows of the train split for a dataset."""
    return await preview_dataset(dataset=dataset, split="train", n=n)


@router.get("/dataset/{dataset}/{split}", response_model=DatasetInfo)
async def get_dataset_info(dataset: str, split: str):
    """Return information about a preprocessed dataset split."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(400, "dataset must be 'cic' or 'unsw'")
    if split not in ("train", "val", "test"):
        raise HTTPException(400, "split must be 'train', 'val', or 'test'")

    proc_dir = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    csv_path = proc_dir / f"{split}.csv"
    le_path  = proc_dir / "label_encoder.pkl"

    if not csv_path.exists():
        raise HTTPException(404, f"Preprocessed file not found: {csv_path}")

    df = pd.read_csv(csv_path, nrows=5)
    n_rows = sum(1 for _ in open(csv_path)) - 1  # fast row count
    drop   = ["label", "label_encoded", "attack_cat"]
    n_feat = len([c for c in df.columns if c not in drop])

    class_names, class_dist = [], {}
    if le_path.exists():
        with open(le_path, "rb") as f:
            le = pickle.load(f)
        class_names = list(le.classes_)

    # Load label distribution
    df_full = pd.read_csv(csv_path, usecols=["label_encoded"])
    class_dist = df_full["label_encoded"].value_counts().to_dict()
    class_dist = {str(k): int(v) for k, v in class_dist.items()}

    return DatasetInfo(
        dataset            = dataset,
        split              = split,
        rows               = n_rows,
        features           = n_feat,
        classes            = len(class_names),
        class_names        = class_names,
        class_distribution = class_dist,
    )


@router.get("/dataset/{dataset}/{split}/preview")
async def preview_dataset(dataset: str, split: str, n: int = 10):
    """Return first n rows of a dataset split as JSON."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(400, "dataset must be 'cic' or 'unsw'")
    proc_dir = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    csv_path = proc_dir / f"{split}.csv"
    if not csv_path.exists():
        raise HTTPException(404, "File not found")
    df = pd.read_csv(csv_path, nrows=n)
    return {"rows": df.to_dict(orient="records")}


@router.post("/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a custom CSV file for prediction.
    Validates column count and returns a preview.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    # Load expected feature names
    feat_path = CFG.cic_processed / "feature_names.json"
    if feat_path.exists():
        with open(feat_path) as f:
            expected = json.load(f)
        missing = [c for c in expected if c not in df.columns]
        if missing:
            return {
                "status":  "warning",
                "message": f"Missing {len(missing)} expected columns",
                "missing": missing[:10],
                "rows":    len(df),
                "cols":    len(df.columns),
            }

    # Save temporarily
    tmp_path = CFG.data_samples / "uploaded.csv"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as f:
        f.write(contents)

    return {
        "status":  "ok",
        "message": "File uploaded successfully",
        "rows":    len(df),
        "cols":    len(df.columns),
        "preview": df.head(5).to_dict(orient="records"),
        "saved_to": str(tmp_path),
    }
