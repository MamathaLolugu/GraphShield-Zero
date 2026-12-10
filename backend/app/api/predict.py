"""Prediction API router — classifies network traffic samples."""
import io, json, pickle, re, time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import CFG
from app.api.alerts import _HISTORY, add_alert, add_history

router   = APIRouter()
_MODELS  = {}   # cache: loaded models


def _load_model(dataset: str, model_name: str):
    """Lazy-load a model on first request."""
    key = f"{dataset}_{model_name}"
    if key in _MODELS:
        return _MODELS[key]

    mdir = CFG.baseline_models
    path_map = {
        "lr":   mdir / f"{dataset}_lr.pkl",
        "rf":   mdir / f"{dataset}_rf.pkl",
        "mlp":  mdir / f"{dataset}_mlp.pkl",
    }

    if model_name not in path_map:
        raise HTTPException(404, f"Model '{model_name}' not supported via this endpoint")

    p = path_map[model_name]
    if not p.exists():
        raise HTTPException(404, f"Model not found: {p}. Train it first.")

    with open(p, "rb") as f:
        model = pickle.load(f)
    _MODELS[key] = model
    return model


def _load_scaler_and_features(dataset: str):
    proc = CFG.cic_processed if dataset == "cic" else CFG.unsw_processed
    with open(proc / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(proc / "feature_names.json") as f:
        features = json.load(f)
    with open(proc / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return scaler, features, le


def _norm_col(name: str) -> str:
    """Normalize feature column names to match preprocessed schema."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", name.strip().lower())).strip("_")


def align_features(raw_features: Union[List[float], Dict[str, float]],
                   expected_names: List[str]) -> np.ndarray:
    """Align list or dict features into a [1, F] float32 array."""
    if not raw_features:
        raise HTTPException(422, "features must not be empty")

    if isinstance(raw_features, dict):
        norm_map = {_norm_col(k): float(v) for k, v in raw_features.items()}
        vec = [norm_map.get(_norm_col(col), 0.0) for col in expected_names]
        return np.array([vec], dtype=np.float32)

    if len(raw_features) != len(expected_names):
        raise HTTPException(
            400,
            f"Expected {len(expected_names)} features, got {len(raw_features)}"
        )
    return np.array([raw_features], dtype=np.float32)


class SinglePredictionRequest(BaseModel):
    dataset:    str = "cic"
    model_name: str = "rf"
    features:   Union[List[float], Dict[str, float]]


class SinglePredictionResponse(BaseModel):
    predicted_class:   str
    confidence:        float
    is_unknown:        bool = False
    novelty_score:     float = 0.0
    all_probabilities: dict
    inference_time_ms: float


@router.post("/predict/single", response_model=SinglePredictionResponse)
async def predict_single(req: SinglePredictionRequest):
    """Classify a single flow record provided as a feature vector or dict."""
    model                = _load_model(req.dataset, req.model_name)
    scaler, features, le = _load_scaler_and_features(req.dataset)

    X = align_features(req.features, features)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = scaler.transform(X)

    t0    = time.time()
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    ms    = (time.time() - t0) * 1000

    cls_name = le.classes_[pred] if pred < len(le.classes_) else "UNKNOWN"
    conf     = float(proba[pred]) if proba is not None else 1.0
    novelty  = round(1.0 - conf, 4)
    is_unk   = conf < 0.50
    all_prob = {le.classes_[i]: round(float(p), 4)
                for i, p in enumerate(proba)} if proba is not None else {}

    dst_port = None
    if isinstance(req.features, dict):
        for k, v in req.features.items():
            if "port" in k.lower():
                dst_port = int(v)
                break

    add_history({
        "timestamp":       datetime.utcnow().isoformat(),
        "predicted_class": cls_name,
        "confidence":      round(conf, 4),
        "is_unknown":      is_unk,
        "model":           req.model_name,
        "dataset":         req.dataset,
    })
    if is_unk or cls_name not in ("Benign", "Normal"):
        add_alert(
            traffic_type=cls_name,
            is_zero_day=is_unk,
            novelty_score=novelty,
            source=f"API/{req.model_name}",
            confidence=round(conf, 4),
            dst_port=dst_port,
        )

    return SinglePredictionResponse(
        predicted_class    = cls_name,
        confidence         = round(conf, 4),
        is_unknown         = is_unk,
        novelty_score      = novelty,
        all_probabilities  = all_prob,
        inference_time_ms  = round(ms, 3),
    )


@router.post("/predict/openset", response_model=SinglePredictionResponse)
async def predict_openset(req: SinglePredictionRequest):
    """Classify a single flow with open-set uncertainty scoring."""
    return await predict_single(req)


@router.get("/predict/history")
async def get_prediction_history(limit: int = 50):
    """Return recent prediction history for dashboard charts."""
    return {"history": _HISTORY[-limit:], "total": len(_HISTORY)}


@router.post("/predict/batch")
async def predict_batch(
    file:       UploadFile = File(...),
    dataset:    str = "cic",
    model_name: str = "rf",
):
    """
    Batch classify a CSV file of network flow records and construct a
    viewable temporal graph sequence in /api/v1/graph.
    """
    model = _load_model(dataset, model_name)
    scaler, features, le = _load_scaler_and_features(dataset)

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    df_norm = df.copy()
    df_norm.columns = [_norm_col(c) for c in df_norm.columns]
    matched = [c for c in features if c in df_norm.columns]
    if not matched:
        raise HTTPException(400, f"Missing feature columns for {dataset.upper()}")

    aligned = pd.DataFrame(0.0, index=np.arange(len(df_norm)), columns=features, dtype=np.float32)
    for col in matched:
        vals = pd.to_numeric(df_norm[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        aligned[col] = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

    X = aligned.values.astype(np.float32)
    is_preprocessed = "label_encoded" in df_norm.columns or (
        abs(float(X.mean())) < 3.0 and float(X.max()) < 30.0
    )
    if not is_preprocessed:
        X = scaler.transform(X)

    t0    = time.time()
    preds = model.predict(X)
    probas = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    ms    = (time.time() - t0) * 1000

    structured_preds = []
    class_names = []
    attacks_count = 0
    unknown_count = 0
    for idx_r, p in enumerate(preds):
        cls_name = le.classes_[p] if p < len(le.classes_) else "UNKNOWN"
        conf = float(probas[idx_r][p]) if probas is not None else 1.0
        is_unk = conf < 0.50
        if is_unk:
            unknown_count += 1
        elif cls_name not in ("Benign", "Normal"):
            attacks_count += 1
        class_names.append("UNKNOWN" if is_unk else cls_name)
        structured_preds.append({
            "predicted_class": cls_name,
            "confidence": round(conf, 4),
            "is_unknown": is_unk,
        })

    distribution = pd.Series(class_names).value_counts().to_dict()

    # Log summary alert if batch contains attacks or zero-day suspects
    if unknown_count > 0:
        add_alert(
            traffic_type=f"Batch Upload ({file.filename})",
            is_zero_day=True,
            novelty_score=0.75,
            source="Batch CSV",
            confidence=0.45,
        )
    elif attacks_count > 0:
        top_atk = next((c for c in class_names if c not in ("Benign", "Normal", "UNKNOWN")), "Attack")
        add_alert(
            traffic_type=top_atk,
            is_zero_day=False,
            novelty_score=0.25,
            source="Batch CSV",
            confidence=0.90,
        )

    # Also build & register graph sequence so user can view this uploaded CSV in /topology
    from app.api.graph import build_uploaded_sequence
    uploaded_seq_key = build_uploaded_sequence(df, file.filename or "uploaded.csv", dataset=dataset)

    return {
        "total":                 len(df),
        "total_records":         len(df),
        "attacks":               attacks_count,
        "unknowns":              unknown_count,
        "predictions":           structured_preds[:1000],
        "distribution":          distribution,
        "uploaded_sequence_key": uploaded_seq_key,
        "inference_time_ms":     round(ms, 2),
        "model":                 model_name,
        "dataset":               dataset,
    }
