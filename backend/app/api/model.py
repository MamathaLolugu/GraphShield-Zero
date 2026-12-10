"""Model performance and training status API router."""
import json
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import CFG

router = APIRouter()
RESULTS_DIR = CFG.experiments_dir / "baselines"


class ModelResult(BaseModel):
    model: str
    accuracy: float
    macro_f1: float
    balanced_accuracy: float
    weighted_f1: float
    train_time_sec: Optional[float] = None


@router.get("/model/baselines/{dataset}")
async def get_baseline_results(dataset: str):
    """Return evaluation results for all baseline models on a dataset."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(400, "dataset must be 'cic' or 'unsw'")

    result_path = RESULTS_DIR / f"{dataset}_baseline_results.json"
    if not result_path.exists():
        raise HTTPException(404, "Baseline results not found. Run baseline training first.")

    with open(result_path) as f:
        results = json.load(f)

    # Sort by macro F1
    results = sorted(results, key=lambda x: x["macro_f1"], reverse=True)
    return {"dataset": dataset, "results": results}


@router.get("/model/status")
async def get_model_status():
    """Return which models are trained and available."""
    status = {}
    for ds in ("cic", "unsw"):
        status[ds] = {
            "baselines_trained":  (RESULTS_DIR / f"{ds}_baseline_results.json").exists(),
            "lr_model":           (CFG.baseline_models / f"{ds}_lr.pkl").exists(),
            "rf_model":           (CFG.baseline_models / f"{ds}_rf.pkl").exists(),
            "xgb_model":          (CFG.baseline_models / f"{ds}_xgb.json").exists(),
            "lgb_model":          (CFG.baseline_models / f"{ds}_lgbm.txt").exists(),
            "mlp_model":          (CFG.baseline_models / f"{ds}_mlp.pkl").exists(),
            "cnn_model":          (CFG.baseline_models / f"{ds}_cnn.pt").exists(),
            "graphshield_model":  (CFG.gs_models / f"{ds}_graphshield.pt").exists(),
            "preprocessed":       (CFG.cic_processed / "train.csv").exists() if ds == "cic"
                                  else (CFG.unsw_processed / "train.csv").exists(),
        }
    return status


@router.get("/model/summary")
async def get_model_summary():
    """Return a quick comparison of best model per dataset."""
    summary = {}
    for ds in ("cic", "unsw"):
        result_path = RESULTS_DIR / f"{ds}_baseline_results.json"
        if result_path.exists():
            with open(result_path) as f:
                results = json.load(f)
            best = max(results, key=lambda x: x["macro_f1"])
            summary[ds] = {
                "best_baseline":  best["model"],
                "best_macro_f1":  best["macro_f1"],
                "best_accuracy":  best["accuracy"],
            }
        else:
            summary[ds] = {"status": "not trained yet"}
    return summary


@router.get("/model/results")
async def get_model_results(dataset: str = "cic"):
    """Return aggregated baseline + EC-GAT + SSTG-OSXAI evaluation results."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(400, "dataset must be 'cic' or 'unsw'")

    baselines = []
    base_path = RESULTS_DIR / f"{dataset}_baseline_results.json"
    if base_path.exists():
        with open(base_path) as f:
            baselines.extend(json.load(f))

    gat_path = RESULTS_DIR / f"{dataset}_gat_results.json"
    if gat_path.exists():
        with open(gat_path) as f:
            baselines.append(json.load(f))

    gs_path = CFG.experiments_dir / f"{dataset}_graphshield_results.json"
    if gs_path.exists():
        with open(gs_path) as f:
            gs = json.load(f)
            gs["ours"] = True
            baselines.append(gs)

    if not baselines:
        raise HTTPException(404, "No trained model results found yet.")

    openset_path = CFG.experiments_dir / f"{dataset}_openset_results.json"
    openset = None
    if openset_path.exists():
        with open(openset_path) as f:
            openset = json.load(f)

    exp_path = CFG.experiments_dir / "results" / f"{dataset}_all_experiments.json"
    experiments = None
    if exp_path.exists():
        with open(exp_path) as f:
            experiments = json.load(f)

    return {
        "dataset":     dataset,
        "baselines":   baselines,
        "openset":     openset,
        "experiments": experiments,
    }


@router.get("/model/training_status")
async def get_training_status(dataset: str = "cic"):
    """Return phase-by-phase training completion status."""
    return {
        "dataset": dataset,
        "phases": {
            "A_baselines":    (RESULTS_DIR / f"{dataset}_baseline_results.json").exists(),
            "B_ecgat":        (RESULTS_DIR / f"{dataset}_gat_results.json").exists(),
            "C_pretraining":  (CFG.gs_models / f"{dataset}_pretrained_ecgat.pt").exists(),
            "D_transformer":  (CFG.gs_models / f"{dataset}_graphshield.pt").exists(),
            "E_sstg_osxai":   (CFG.experiments_dir / f"{dataset}_graphshield_results.json").exists(),
            "F_openset":      (CFG.experiments_dir / f"{dataset}_openset_results.json").exists(),
            "G_experiments":  (CFG.experiments_dir / "results" / f"{dataset}_all_experiments.json").exists(),
        },
    }
