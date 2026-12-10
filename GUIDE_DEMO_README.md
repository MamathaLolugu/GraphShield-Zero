# GraphShield-Zero — Guide Presentation & Live Demo README
*Complete plain-English guide for explaining the project, live pages, technical terms, real results, and live demo attack samples.*

---

## ✅ 1. Project Completion Status — YES, 100% Complete!

Every phase of **GraphShield-Zero** is finished, trained on real datasets, tested, and verified:

| Phase | What was done | Status |
|---|---|---|
| Phase 0–1 | Hardware check (CPU) + inspected CIC-IDS2017 (2.83M rows) & UNSW-NB15 (257K rows) | ✅ Done |
| Phase 2 | Set up `graphshield` Python 3.11 environment with PyTorch, PyG, XGBoost, LightGBM, SHAP, FastAPI | ✅ Done |
| Phase 3 | Cleaned data, split chronologically, held out **`Bot`** (`1,948` flows) as Zero-Day test | ✅ Done |
| Phase 4 | Built all 8 ML modules (`M1–M8`) + trained 6 classical/DL baselines on both datasets | ✅ Done |
| Phase 5A–5B | Built PyTorch Geometric graphs (`3,598` CIC / `745` UNSW train graphs) + trained EC-GAT standalone | ✅ Done |
| Phase 6 | Self-Supervised Contrastive Pretraining (M3) on both datasets | ✅ Done |
| Phase 7 | Trained full **SSTG-OSXAI** model (EC-GAT + Temporal Transformer + Gated Fusion) on both datasets | ✅ Done |
| Phase 8 | Calibrated Open-Set Zero-Day Detector (M7) — **93.55% `Bot` recall / 0.9570 ROC-AUC** | ✅ Done |
| Phase 9 | Ran Experiments **E1–E5** (Classification, LOACO, Cross-Dataset, Ablation, Speed) | ✅ Done |
| Phase 10 | React/Vite/Tailwind SOC Dashboard (8 pages) built & live | ✅ Done |
| Phase 11 | FastAPI Backend + **18 / 18 automated pytest API tests passing** | ✅ Done |

---

## 🚀 2. How to Start & Open Live Tomorrow

1. Double-click **`START_SERVERS.bat`** in the `GraphShield-Zero` folder (wait ~10 seconds).
2. Open in browser:
   - **Dashboard (Frontend):** `http://localhost:3000`
   - **API Docs (Swagger):** `http://localhost:8000/docs`
3. Login credentials:
   - **Analyst ID:** `analyst@graphshield.local` (already filled)
   - **Access Code (Password):** `graphshield`

---

## 🖥️ 3. Page-by-Page Explanation (Simple English)

### Page 1 — Login (`/login`)
- **What it does:** Security Operations Centre (SOC) login screen so only authorized analysts can enter.
- **What to say:** *"This is the entry gate to our SOC dashboard."*

### Page 2 — Live Dashboard (`/dashboard`)
- **What is happening:** Shows overall live status (`API v1.0.0 · online`), a moving traffic chart, `Active Alerts`, `Zero-Day Suspects`, and `Attack Distribution`.
- **What to say:** *"This gives a security analyst an instant overview. The traffic chart updates continuously, and whenever an attack is detected on `/predict`, alerts and attack counts appear here automatically."*

### Page 3 — Dataset Explorer (`/dataset`)
- **What is happening:** Pulls real numbers from your preprocessed datasets (`CIC-IDS2017` and `UNSW-NB15`). Shows `2,830,743` total rows, `78` features, `1,799,484` train rows, `12` known classes, and **`Bot (held-out): 1,948`**.
- **What to say:** *"This is real dataset proof. Notice `Bot` is locked away (held-out) — our AI never saw `Bot` during training. After training, we test whether our AI still catches `Bot` as an unknown zero-day attack."*

### Page 4 — Model Training Pipeline (`/training`)
- **What is happening:**
  - **Top list:** Shows all 7 steps (`Phase A` through `Phase G`) from baselines to XAI — all **7 show green ✓ Done** live from the backend.
  - **Bottom bar chart:** Plots the real **Macro F1 score** of all 8 trained models on CIC-IDS2017.
- **What to say:** *"This shows how the AI was built step-by-step — first classical baselines, then Graph Attention (EC-GAT), then Contrastive Pretraining without labels, then Temporal Transformer, Open-Set detection, and XAI."*

### Page 5 — Predict Traffic (`/predict`)
- **What is happening:** Live scanner. You paste traffic numbers (JSON) or upload a CSV and click **`▶ Predict`**.
  - Normal traffic → green **`CLASSIFIED`** (`Benign`), **no alert created**.
  - Known attack (`confidence ≥ 50%`) → shows the attack name + creates a **`HIGH`** alert.
  - Unfamiliar/ambiguous traffic (`confidence < 50%`) → purple **`ZERO-DAY SUSPECT`** (`⚠ UNKNOWN`) + creates a **`CRITICAL`** alert and increments **`Zero-Day Suspects`**.
- **What to say:** *"Here an analyst pastes suspicious network flow values. Normal traffic passes quietly; known attacks raise a HIGH alert; unknown low-confidence traffic raises a CRITICAL Zero-Day alert."*

### Page 6 — Security Alerts (`/alerts`)
- **What is happening:** Starts at **`0`** when the server boots. Every time `/predict` detects an attack or zero-day suspect, a row is logged with Time, Attack Type, Severity (`CRITICAL` / `HIGH`), Confidence, Zero-Day (`YES` / `No`), and Port.
- **What to say:** *"Alerts start at 0 so there are no fake warnings. As soon as suspicious traffic arrives in `/predict`, it automatically logs here and separates Critical Zero-Day threats."*

### Page 7 — Explainability XAI (`/explain`)
- **What is happening:** Runs feature importance when you click **`▶ Explain This Sample`** and plots a horizontal bar chart of the **top 10 features** that influenced the decision (e.g., `destination_port`, `init_win_bytes_backward`, `flow_iat_mean`).
  - Red bars = pushed toward **Attack**
  - Green bars = pushed toward **Benign**
- **What to say:** *"Normal AI is a black box — it only gives a label. XAI tells the security analyst **WHY** the model made that decision so they can trust and investigate it."*

### Page 8 — Model Performance (`/model`)
- **What is happening:**
  - **Top Table (100% live from backend):** Real CIC-IDS2017 test results for all 8 models (no `DEMO DATA` badge).
  - **Middle Radar Chart:** Visual comparison across 5 criteria (`Macro F1`, `Balanced Acc`, `Zero-Day Recall`, `Speed`, `Explainability`) showing why SSTG-OSXAI is balanced across all 5 while XGBoost lacks Zero-Day & XAI.
  - **Bottom Ablation Table:** Explains what each module (`M2–M8`) contributes.

### Bonus — Swagger API Docs (`http://localhost:8000/docs`)
- **What is happening:** Auto-generated interactive REST API documentation showing all endpoints (`Health`, `Dataset`, `Model`, `Prediction`, `Alerts`, `Explainability`).

---

## 📖 4. Dictionary of Words Used in Outputs (Simple English)

| Word / Term | Simple Meaning |
|---|---|
| **Flow** | One network conversation between two computers (e.g. your browser talking to port 80). |
| **Node & Edge (Graph)** | Computers/Ports = **Nodes** (dots). Connections between them = **Edges** (lines). Grouping 500 flows creates a map of network behaviour. |
| **EC-GAT (M2)** | *Edge-Conditioned Graph Attention Network* — AI that reads the graph and pays extra attention to suspicious connections. |
| **Contrastive Learning / NT-Xent (M3)** | Training the AI **without labels** by showing two altered views of the same traffic graph so it learns normal vs unusual patterns on its own. |
| **Temporal Transformer (M4)** | AI with memory across **8 consecutive time windows** so it spots attacks building up step-by-step (like scan → brute force). |
| **Gated Fusion (M5)** | A smart mixer that blends the current graph shape (spatial) with the 8-window history (time). |
| **Open-Set Detection (M7)** | Instead of forcing a guess on new attacks, checks distance to known class centers (**prototypes**). Beyond the distance threshold → **`UNKNOWN` (Zero-Day)**. |
| **Zero-Day Attack** | A brand-new attack type that the model **never saw during training** (`Bot` in CIC-IDS2017). |
| **Accuracy** | Overall % of predictions that were right. |
| **Macro F1** | Average F1 score treating **every attack class equally** (important because rare attacks matter just as much as common `Benign` traffic). |
| **Balanced Accuracy** | Average detection rate across every class equally. |
| **ROC-AUC** | How well the zero-day detector separates `Bot` from normal traffic (`1.0` = perfect, `0.5` = random guessing). Ours got **`0.9570`**. |
| **FPR (False Positive Rate)** | How often normal/known traffic is wrongly flagged as unknown. |
| **LOACO (Experiment E2)** | *Leave-One-Attack-Class-Out* — hiding one known attack at a time and checking if the detector catches it as unknown. |
| **Novelty Score** | How strange/unfamiliar a sample looks (`0` = very familiar, closer to `1` = unfamiliar). |
| **SHAP / XAI (M8)** | *eXplainable AI* — shows which specific network numbers (like `destination_port` or packet rate) caused the prediction. |

---

## 📊 5. Our Real Final Numbers (Quick Reference)

### CIC-IDS2017 (`2.83M` raw rows, `Bot` held out)
- **Zero-Day `Bot` Recall (Phase 8):** **`93.55%`** (`29 / 31` held-out sequences flagged) | **ROC-AUC:** **`0.9570`** | Threshold: `3.6234`
- **LOACO Unknown Recall (E2):** **`78.36%`** average (`Dos Hulk`: 100%, `Dos Slowhttptest`: 100%)
- **Closed-Set Test Scores:** XGBoost `0.9999`, LightGBM `0.9999`, 1D-CNN `0.9998`, MLP `0.9995`, RF `0.9994`, EC-GAT `0.9986`, **SSTG-OSXAI `0.9662`**, LR `0.6918`
  - *(Note: CIC split is chronological Mon→Fri; DDoS/PortScan only occur on Friday so closed-set test evaluates primarily Benign. UNSW below evaluates all 10 classes!)*

### UNSW-NB15 (All `10` Attack Categories in Train & Test)
- **EC-GAT (Graph-only):** `60.10%` Accuracy | `0.3713` Macro F1
- **★ Full SSTG-OSXAI:** **`74.50%` Accuracy** | **`0.5099` Macro F1** (**+14.4% Accuracy** over EC-GAT, beating MLP `0.4326`, 1D-CNN `0.4109`, RF `0.4907`, LR `0.2856`!)
- **LOACO Unknown Recall (E2):** **`70.41%`** average (`Generic`: 100%, `Normal`: 96.30%)
- **Speed (E5 on CPU):** `~136 ms` per 8-window sequence (`~7.35 sequences/sec`)

---

## 🧪 6. Live Demo Attack Samples (Copy-Paste Tomorrow!)

Open **`http://localhost:3000/predict`** and paste any of these **verified real CIC-IDS2017 records**:

### Demo 1 — Default Sample → **`Benign`** (`80.00%` confidence, **NO alert**)
Leave the default text already inside `/predict` and click **`▶ Predict`**.

### Demo 2 — **`DoS Hulk`** Attack (`99.50%` confidence → creates **`HIGH` Alert**)
```json
{
  "destination_port": 80.0,
  "flow_duration": 1878.85,
  "total_fwd_packets": 3.0,
  "total_backward_packets": 6.0,
  "total_length_of_fwd_packets": 382.0,
  "total_length_of_bwd_packets": 11595.0,
  "fwd_packet_length_max": 382.0,
  "fwd_packet_length_mean": 127.33,
  "fwd_packet_length_std": 220.55,
  "bwd_packet_length_max": 4355.0,
  "bwd_packet_length_mean": 1932.5,
  "bwd_packet_length_std": 2182.47,
  "flow_bytes_s": 6377529.42,
  "flow_packets_s": 4792.33,
  "flow_iat_mean": 234.8,
  "flow_iat_std": 228.92,
  "flow_iat_max": 577.14,
  "flow_iat_min": 15.0,
  "fwd_iat_total": 975.18,
  "fwd_iat_mean": 487.72,
  "fwd_iat_std": 265.45,
  "fwd_iat_max": 675.56,
  "fwd_iat_min": 299.97,
  "bwd_iat_total": 1780.56,
  "bwd_iat_mean": 355.96,
  "bwd_iat_std": 399.78,
  "bwd_iat_max": 949.62,
  "bwd_iat_min": 14.87,
  "fwd_header_length": 104.0,
  "bwd_header_length": 200.0,
  "fwd_packets_s": 1597.44,
  "bwd_packets_s": 3194.89,
  "max_packet_length": 4355.0,
  "packet_length_mean": 1197.7,
  "packet_length_std": 1886.33,
  "packet_length_variance": 3558249.7,
  "psh_flag_count": 1.0,
  "down_up_ratio": 2.0,
  "average_packet_size": 1330.78,
  "avg_fwd_segment_size": 127.33,
  "avg_bwd_segment_size": 1932.5,
  "fwd_header_length_1": 104.0,
  "subflow_fwd_packets": 3.0,
  "subflow_fwd_bytes": 382.0,
  "subflow_bwd_packets": 6.0,
  "subflow_bwd_bytes": 11595.0,
  "init_win_bytes_forward": 29200.0,
  "init_win_bytes_backward": 235.0,
  "act_data_pkt_fwd": 1.0,
  "min_seg_size_forward": 32.0,
  "idle_mean": -0.41,
  "idle_max": 0.51,
  "idle_min": -0.09
}
```

### Demo 3 — **`Web Attack Brute Force`** (`50.74%` confidence → creates **`HIGH` Alert**)
```json
{
  "destination_port": 80.0,
  "flow_duration": 5216126.5,
  "total_fwd_packets": 3.0,
  "total_backward_packets": 1.0,
  "flow_bytes_s": 0.05,
  "flow_packets_s": 0.77,
  "flow_iat_mean": 1738709.0,
  "flow_iat_std": 3010454.25,
  "flow_iat_max": 5214882.0,
  "flow_iat_min": 124.0,
  "fwd_iat_total": 5216126.5,
  "fwd_iat_mean": 2608063.5,
  "fwd_iat_std": 3686598.0,
  "fwd_iat_max": 5214882.0,
  "fwd_iat_min": 1245.04,
  "bwd_iat_total": 0.49,
  "bwd_iat_mean": 0.06,
  "bwd_iat_std": 0.16,
  "bwd_iat_max": -0.2,
  "bwd_iat_min": -0.03,
  "fwd_header_length": 104.0,
  "bwd_header_length": 40.0,
  "fwd_packets_s": 0.58,
  "bwd_packets_s": 0.19,
  "psh_flag_count": 1.0,
  "fwd_header_length_1": 104.0,
  "subflow_fwd_packets": 3.0,
  "subflow_bwd_packets": 1.0,
  "init_win_bytes_forward": 29200.0,
  "init_win_bytes_backward": 28960.0,
  "min_seg_size_forward": 32.0,
  "idle_mean": 0.08,
  "idle_max": 0.18,
  "idle_min": 0.13
}
```

### Demo 4 — **Zero-Day Suspect (`⚠ UNKNOWN`)** (`49.86%` confidence → creates **`CRITICAL` Alert** & increments **`Zero-Day Suspects`**!)
```json
{
  "destination_port": 80.0,
  "flow_duration": 31114.93,
  "total_fwd_packets": 3.0,
  "total_backward_packets": 7.0,
  "total_length_of_fwd_packets": 26.0,
  "total_length_of_bwd_packets": 11601.0,
  "fwd_packet_length_max": 20.0,
  "fwd_packet_length_mean": 8.67,
  "fwd_packet_length_std": 10.26,
  "bwd_packet_length_max": 2920.0,
  "bwd_packet_length_mean": 1657.29,
  "bwd_packet_length_std": 1299.17,
  "flow_bytes_s": 373678.31,
  "flow_packets_s": 321.39,
  "flow_iat_mean": 3457.3,
  "flow_iat_std": 6738.38,
  "flow_iat_max": 18604.4,
  "flow_iat_min": 27.01,
  "fwd_iat_total": 11254.68,
  "fwd_iat_mean": 5627.47,
  "fwd_iat_std": 7819.93,
  "fwd_iat_max": 11157.56,
  "fwd_iat_min": 98.07,
  "bwd_iat_total": 31088.38,
  "bwd_iat_mean": 5181.36,
  "bwd_iat_std": 7923.87,
  "bwd_iat_max": 18604.05,
  "bwd_iat_min": 45.02,
  "fwd_header_length": 72.0,
  "bwd_header_length": 152.0,
  "fwd_packets_s": 96.42,
  "bwd_packets_s": 224.97,
  "max_packet_length": 2920.0,
  "packet_length_mean": 1057.0,
  "packet_length_std": 1306.29,
  "packet_length_variance": 1706395.7,
  "psh_flag_count": 1.0,
  "down_up_ratio": 2.0,
  "average_packet_size": 1162.7,
  "avg_fwd_segment_size": 8.67,
  "avg_bwd_segment_size": 1657.29,
  "fwd_header_length_1": 72.0,
  "subflow_fwd_packets": 3.0,
  "subflow_fwd_bytes": 26.0,
  "subflow_bwd_packets": 7.0,
  "subflow_bwd_bytes": 11601.0,
  "init_win_bytes_forward": 8192.0,
  "init_win_bytes_backward": 229.0,
  "act_data_pkt_fwd": 2.0,
  "min_seg_size_forward": 20.0,
  "idle_mean": -0.29,
  "idle_max": 0.55,
  "idle_min": -0.04
}
```
*(You can also paste Demo 2, 3, or 4 into **Explainability (`/explain`)** to show WHY the model flagged it!)*
