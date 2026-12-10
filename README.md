# GraphShield-Zero 🛡️

**Self-Supervised Spatio-Temporal Graph Transformer with Open-Set Detection and Explainable AI for Zero-Day Network Intrusion Detection**

> B.Tech Information Technology — Final Year Project

---

## 🏗️ Architecture: SSTG-OSXAI

```
Network Traffic
     │
     ▼
[M1] Graph Builder ──────── Hosts=Nodes, Flows=Edges, Windows=Graphs
     │
     ▼
[M2] EC-GAT Encoder ─────── Edge-Conditioned Graph Attention Network
     │
     ▼
[M3] CGL Pretrainer ─────── Self-Supervised Contrastive Learning (NT-Xent)
     │
     ▼
[M4] Temporal Transformer ── Positional Encoding + Self-Attention across time
     │
     ▼
[M5] Gated Fusion ────────── Learnable blend of spatial + temporal embeddings
     │          │
     ▼          ▼
[M6] Known-Attack  [M7] Open-Set Detection
     Classifier         (Prototype Distances)
     │                       │
     ▼                       ▼
  Attack Type           UNKNOWN / Zero-Day?
     │
     ▼
[M8] XAI Explainer ──────── SHAP + GNNExplainer feature attributions
     │
     ▼
  SOC Dashboard (React + FastAPI)
```

---

## 📂 Project Structure

```
GraphShield-Zero/
├── data/
│   ├── raw/                      ← Original downloaded datasets
│   │   ├── CIC-IDS2017/
│   │   └── UNSW-NB15/
│   ├── processed/                ← Preprocessed splits (auto-generated)
│   │   ├── cic/  (train/val/test/zeroday + scaler/encoder)
│   │   └── unsw/ (train/val/test + scaler/encoder)
│   └── graphs/                   ← PyG graph files (auto-generated)
│       ├── cic/
│       └── unsw/
│
├── backend/
│   ├── app/
│   │   ├── main.py               ← FastAPI application entry point
│   │   ├── config.py             ← All path and hyperparameter configs
│   │   ├── models/               ← M2–M6: EC-GAT, Transformer, Fusion
│   │   ├── graph/                ← M1: Graph builder
│   │   ├── detection/            ← M7: Open-set detector
│   │   ├── explainability/       ← M8: SHAP + GNNExplainer
│   │   └── api/                  ← FastAPI route handlers
│   └── tests/
│       └── test_api.py           ← Integration tests (pytest)
│
├── frontend/
│   └── src/
│       ├── pages/                ← Login, Dashboard, Dataset, Training,
│       │                            Predict, Alerts, Explain, Model
│       ├── layouts/              ← DashboardLayout sidebar
│       └── api/client.js         ← Axios API client
│
├── scripts/
│   ├── run_preprocessing.py      ← Phase 3: Data preprocessing
│   ├── run_baseline_training.py  ← Phase 4A: Baseline ML models
│   ├── run_graph_builder.py      ← Phase 5A: Build graph files
│   ├── run_gat_baseline.py       ← Phase 5B: EC-GAT only baseline
│   ├── run_pretraining.py        ← Phase 6: Contrastive pretraining
│   ├── run_graphshield_training.py← Phase 7: Full SSTG-OSXAI
│   ├── run_openset_calibration.py ← Phase 8: Open-set calibration
│   └── run_experiments.py        ← Phase 9: E1–E5 experiments
│
├── models/
│   ├── baselines/                ← Saved baseline model files
│   └── graphshield/              ← SSTG-OSXAI checkpoints
│
├── experiments/
│   ├── baselines/                ← Baseline results JSON
│   ├── results/                  ← E1–E5 experiment results
│   └── *.json                    ← Training logs and reports
│
├── environment.yml               ← Conda environment definition
└── docs/
    └── project_specification.pdf
```

---

## 🚀 Quick Start

### 1. Activate environment
```bash
conda activate graphshield
```

### 2. Run preprocessing (already done ✅)
```bash
python scripts/run_preprocessing.py --dataset both
```

### 3. Train baseline models
```bash
python scripts/run_baseline_training.py --dataset cic --sample 300000
```

### 4. Build graphs
```bash
python scripts/run_graph_builder.py --dataset cic --max_graphs 2000
```

### 5. Pretrain EC-GAT (contrastive)
```bash
python scripts/run_pretraining.py --dataset cic --epochs 50 --max_graphs 1000
```

### 6. Train full SSTG-OSXAI
```bash
python scripts/run_graphshield_training.py --dataset cic --epochs 40
```

### 7. Calibrate open-set detector
```bash
python scripts/run_openset_calibration.py --dataset cic
```

### 8. Run all experiments (E1–E5)
```bash
python scripts/run_experiments.py --dataset cic
```

### 9. Start backend API
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### 10. Start frontend dashboard
```bash
cd frontend
npm run dev
# Open http://localhost:3000 — password: graphshield
```

---

## 🧪 Running Tests
```bash
cd backend
pip install httpx pytest-asyncio
pytest tests/test_api.py -v
```

---

## 📊 Datasets

| Dataset | Rows | Features | Attack Classes | Zero-Day Held-Out |
|---------|------|----------|----------------|-------------------|
| CIC-IDS2017 | 2,830,743 | 78 | 12 known | Bot (1,948 rows) |
| UNSW-NB15 | 257,673 | 45 | 9 known | Worms (174 rows) |

---

## ⚙️ Hardware Used

- **CPU**: Intel Iris Xe (CPU-only training, no GPU)
- **RAM**: 16 GB
- **OS**: Windows 11
- **Python**: 3.11 (Anaconda)
- **Framework**: PyTorch 2.3.1+cpu, PyTorch Geometric 2.5.3

---

## 🔑 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| CIC-IDS2017 chronological split (Mon→Fri) | Prevents temporal leakage; DoS attacks only on Wednesday must be in train |
| Bot class as zero-day | 1,948 samples; rare enough to simulate a real novel attack |
| Scaler/encoder fit on TRAIN only | Prevents data leakage into preprocessing |
| Open-set threshold calibrated on VAL only | Test set remains completely unseen until final evaluation |
| NT-Xent temperature=0.5 | Empirically works well for graph embeddings at this scale |
| `--sample 300000` for baselines | Full 1.8M rows is impractical on CPU; sample is statistically representative |

---

## ⚠️ Honest Limitations

1. **CPU-only**: Training takes significantly longer than GPU. Approximate times:
   - Baselines: ~40 min
   - Graph building: ~15 min
   - Pretraining: ~1 hr
   - Full SSTG-OSXAI: ~2 hrs

2. **Zero-day simulation**: The system does NOT detect all real-world zero-day attacks. It detects traffic that is statistically dissimilar from its training distribution. Performance on truly novel attacks depends on how different they are from known patterns.

3. **CIC-IDS2017 ML CSVs**: No raw IP addresses — node identity approximated via destination port bins. This is a known limitation of the ML-extracted feature set.

4. **Infiltration class**: Only 36 samples — extremely rare, may have low per-class F1.

---

*GraphShield-Zero — B.Tech IT Final Year Project*
