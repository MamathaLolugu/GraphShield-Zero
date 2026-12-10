# GraphShield-Zero — Session Notes
*Last updated: 2026-11-30 · Resume tomorrow from Phase 5*

---

## ✅ COMPLETED TODAY

| Phase | What We Did | Output |
|-------|------------|--------|
| **Phase 0** | Inspected project folder, datasets, hardware | CPU-only confirmed (Intel Iris Xe) |
| **Phase 1** | Analyzed CIC-IDS2017 (2.83M rows, 15 classes) + UNSW-NB15 (257K rows, 10 classes) | `experiments/phase1_dataset_report.json` |
| **Phase 2** | Created conda env `graphshield` with Python 3.11, PyTorch, PyG, XGBoost, SHAP, FastAPI | Env verified working |
| **Phase 3** | Cleaned + split both datasets. Bot removed as zero-day (CIC). Worms removed (UNSW) | `data/processed/cic/` + `data/processed/unsw/` |
| **Phase 4A** | Wrote all 8 ML modules (graph builder, EC-GAT, pretrainer, transformer, fusion, open-set, XAI) | `backend/app/models/` + `backend/app/detection/` |
| **Phase 4B** | Wrote complete FastAPI backend with 14 endpoints | `backend/app/main.py` + all API files |
| **Phase 4C** | Wrote all 7 training scripts | `scripts/run_*.py` |
| **Phase 4-Train** | Trained 6 baseline models on CIC (300K rows) | `models/baselines/` + `experiments/baselines/cic_baseline_results.json` |
| **Phase 10** | Built complete React/Vite/Tailwind frontend — 8 pages | `frontend/dist/` compiled ✅ |
| **Live Test** | Started both servers, verified all 8 pages load, all 14 API endpoints listed | ✅ Both running |

---

## 📊 REAL BASELINE RESULTS (from today's training)

| Model | Macro F1 | Accuracy | Train Time |
|-------|----------|----------|-----------|
| XGBoost | **0.9999** | 99.98% | 8.7 min |
| LightGBM | **0.9999** | 99.98% | 5.0 min |
| 1D-CNN | 0.9998 | 99.97% | 43.6 min |
| MLP | 0.9995 | 99.89% | 19.2 min |
| Random Forest | 0.9994 | 99.88% | 1.5 min |
| Logistic Regression | 0.6918 | 52.88% | 11.4 min |

> These baselines **cannot detect zero-day (Bot class)** — that's what our SSTG-OSXAI model will do.

---

## ⏳ TO DO TOMORROW (In Order)

### Phase 5A — Graph Building (~30 min)
```
Convert 300K flow records → graph structures
Output: data/graphs/cic/train_graphs.pt, val_graphs.pt, test_graphs.pt, zeroday_graphs.pt
```

### Phase 5B — EC-GAT Standalone (~1–2 hrs)
```
Train graph attention network alone (no temporal, no open-set)
Output: models/baselines/cic_gat_best.pt + experiments/baselines/cic_gat_results.json
```

### Phase 6 — Contrastive Pretraining (~1–2 hrs)
```
Self-supervised training — learns graph patterns WITHOUT labels
Output: models/graphshield/cic_pretrained_ecgat.pt
```

### Phase 7 — Full SSTG-OSXAI Training (~2–3 hrs)
```
Our full model: EC-GAT + Temporal Transformer + Gated Fusion + Classification
Output: models/graphshield/cic_graphshield.pt
```

### Phase 8 — Open-Set Calibration (~15 min)
```
Calibrate threshold to flag UNKNOWN (zero-day Bot class)
Output: models/graphshield/cic_openset_detector.pkl
```

### Phase 9 — Experiments E1–E5 (~30 min)
```
Ablation study, component-by-component analysis
Output: experiments/results/cic_all_experiments.json
```

### Phase 11 — Fix API Mismatches + Run Tests
```
Fix 4 frontend endpoint paths, run pytest
```

### Phase 12 — UNSW Training (all phases again for UNSW-NB15)

### Phase 13 — Final Report
```
Complete evaluation report with all metrics, confusion matrices, zero-day detection results
```

---

## 🔧 IMPORTANT REMINDERS (for tomorrow)

1. **Conda command format** (always use this):
   ```
   cmd /c "C:\Users\mamat\anaconda3\condabin\conda.bat run -n graphshield python scripts/..."
   ```

2. **Zero-day classes**: Bot = CIC, Worms = UNSW — NEVER include in training

3. **Config import**: `from app.config import CFG` (NOT `settings`)

4. **SSTGModel is in** `backend/app/models/gated_fusion.py`

5. **Frontend password**: `graphshield`

6. **Servers to restart tomorrow**:
   - Backend: `conda run -n graphshield uvicorn app.main:app --reload --port 8000 --app-dir backend`
   - Frontend: `cd frontend && npm run dev`

---

## 📁 KEY FILES

```
GraphShield-Zero/
├── data/
│   ├── raw/CIC-IDS2017/          ← original 8 CSV files
│   ├── raw/UNSW-NB15/            ← original 3 CSV files
│   └── processed/
│       ├── cic/                  ← train/val/test/zeroday + scaler + encoder ✅
│       └── unsw/                 ← same structure ✅
├── models/
│   └── baselines/                ← 6 trained baseline models ✅
├── experiments/
│   └── baselines/
│       └── cic_baseline_results.json  ← REAL metrics from today ✅
├── backend/
│   └── app/
│       ├── models/               ← all 8 ML modules ✅
│       ├── api/                  ← 14 API endpoints ✅
│       └── main.py               ← FastAPI server ✅
├── frontend/
│   ├── src/pages/                ← 8 React pages ✅
│   └── dist/                    ← compiled build ✅
└── scripts/
    └── run_*.py                  ← 7 training scripts ✅
```
