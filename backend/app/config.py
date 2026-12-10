"""
GraphShield-Zero — Project Configuration
=========================================
Central config file. All paths, hyperparameters, and settings live here.
Import this wherever needed:
    from app.config import CFG
"""

from pathlib import Path
import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent   # project root

DATA_RAW_DIR       = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_SAMPLES_DIR   = ROOT_DIR / "data" / "samples"
MODELS_DIR         = ROOT_DIR / "models"
EXPERIMENTS_DIR    = ROOT_DIR / "experiments"

# CIC-IDS2017
CIC_RAW_DIR = DATA_RAW_DIR / "CIC-IDS2017" / "MachineLearningCSV" / "MachineLearningCVE"
CIC_PROCESSED_DIR = DATA_PROCESSED_DIR / "cic"

# UNSW-NB15
UNSW_RAW_DIR      = DATA_RAW_DIR / "UNSW-NB15"
UNSW_PROCESSED_DIR = DATA_PROCESSED_DIR / "unsw"

# Models
BASELINE_MODELS_DIR    = MODELS_DIR / "baselines"
GRAPHSHIELD_MODELS_DIR = MODELS_DIR / "graphshield"

# Create directories if they don't exist
for d in [DATA_PROCESSED_DIR, DATA_SAMPLES_DIR, MODELS_DIR, EXPERIMENTS_DIR,
          CIC_PROCESSED_DIR, UNSW_PROCESSED_DIR,
          BASELINE_MODELS_DIR, GRAPHSHIELD_MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Dataset Settings
# ─────────────────────────────────────────────

# CIC-IDS2017 column settings
CIC_LABEL_COL    = "Label"
CIC_DROP_COLS    = [
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]  # Zero-variance columns

# CIC-IDS2017 attack class mapping
CIC_LABEL_MAP = {
    "BENIGN"               : "BENIGN",
    "DoS Hulk"             : "DoS",
    "DoS GoldenEye"        : "DoS",
    "DoS slowloris"        : "DoS",
    "DoS Slowhttptest"     : "DoS",
    "Heartbleed"           : "DoS",          # rare — group with DoS
    "DDoS"                 : "DDoS",
    "PortScan"             : "PortScan",
    "FTP-Patator"          : "Brute Force",
    "SSH-Patator"          : "Brute Force",
    "Bot"                  : "Bot",           # HELD OUT for zero-day
    "Web Attack  Brute Force"  : "Web Attack",
    "Web Attack  XSS"          : "Web Attack",
    "Web Attack  Sql Injection": "Web Attack",
    "Infiltration"         : "Web Attack",    # very rare — group
}

# Zero-day held-out class (completely excluded from supervised training)
CIC_ZERO_DAY_CLASS = "Bot"

# UNSW-NB15 column settings
UNSW_LABEL_COL    = "attack_cat"
UNSW_BINARY_COL   = "label"
UNSW_ID_COL       = "id"
UNSW_CAT_COLS     = ["proto", "service", "state"]
UNSW_ZERO_DAY_CLASS = "Worms"

# ─────────────────────────────────────────────
# Train / Val / Test Split
# ─────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Graph Construction (Module M1)
# ─────────────────────────────────────────────
GRAPH_WINDOW_SIZE   = 500    # Number of flows per time window
GRAPH_MIN_EDGES     = 5      # Minimum edges to keep a graph window
MAX_NODES_PER_GRAPH = 50     # Cap nodes per graph (memory management)

# ─────────────────────────────────────────────
# EC-GAT Encoder (Module M2)
# ─────────────────────────────────────────────
GAT_IN_CHANNELS  = 64    # Input feature dim (after linear projection)
GAT_HIDDEN       = 128   # Hidden dimension
GAT_OUT_CHANNELS = 64    # Output embedding dimension
GAT_HEADS        = 4     # Number of attention heads
GAT_DROPOUT      = 0.3
GAT_LAYERS       = 2

# ─────────────────────────────────────────────
# Contrastive Pretraining (Module M3)
# ─────────────────────────────────────────────
CGL_TEMPERATURE  = 0.07
CGL_FEAT_MASK_P  = 0.2    # Feature masking probability
CGL_EDGE_DROP_P  = 0.1    # Edge dropout probability
CGL_PRETRAIN_LR  = 1e-3
CGL_PRETRAIN_EPOCHS = 50
CGL_BATCH_SIZE   = 32
CGL_PROJECTION_DIM = 128

# ─────────────────────────────────────────────
# Temporal Transformer (Module M4)
# ─────────────────────────────────────────────
TEMP_D_MODEL    = 64    # Must match GAT_OUT_CHANNELS
TEMP_N_HEADS    = 4
TEMP_N_LAYERS   = 2
TEMP_D_FF       = 256
TEMP_DROPOUT    = 0.1
TEMP_MAX_SEQ    = 10    # Number of time windows in sequence

# ─────────────────────────────────────────────
# Gated Fusion (Module M5)
# ─────────────────────────────────────────────
FUSION_DIM = 128

# ─────────────────────────────────────────────
# Classification Head (Module M6)
# ─────────────────────────────────────────────
CLASSIFIER_HIDDEN = 128
CLASSIFIER_DROPOUT = 0.3
FINETUNE_LR     = 5e-4
FINETUNE_EPOCHS = 30
FINETUNE_BATCH  = 64

# ─────────────────────────────────────────────
# Open-Set Detection (Module M7)
# ─────────────────────────────────────────────
OPENSET_THRESHOLD_PERCENTILE = 5   # 5th percentile of val known-class distances
OPENSET_TEMPERATURE = 1.0           # Energy scoring temperature

# ─────────────────────────────────────────────
# Training — General
# ─────────────────────────────────────────────
DEVICE        = "cpu"   # Intel Iris Xe — no CUDA
NUM_WORKERS   = 0       # Windows multiprocessing limitation
PIN_MEMORY    = False
WEIGHT_DECAY  = 1e-4

# ─────────────────────────────────────────────
# FastAPI Backend
# ─────────────────────────────────────────────
API_HOST        = "0.0.0.0"
API_PORT        = 8000
API_RELOAD      = True
CORS_ORIGINS    = ["http://localhost:5173", "http://localhost:3000"]
MAX_UPLOAD_SIZE = 500 * 1024 * 1024   # 500 MB

# Database
DB_URL          = f"sqlite+aiosqlite:///{ROOT_DIR}/backend/graphshield.db"

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_DIR   = ROOT_DIR / "backend" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Experiment Tracking
# ─────────────────────────────────────────────
EXPERIMENT_RESULTS_PATH = EXPERIMENTS_DIR / "results.json"


# ─────────────────────────────────────────────
# Convenience accessor (import CFG from anywhere)
# ─────────────────────────────────────────────
class CFG:
    # Paths
    root             = ROOT_DIR
    data_raw         = DATA_RAW_DIR
    data_processed   = DATA_PROCESSED_DIR
    data_samples     = DATA_SAMPLES_DIR
    models_dir       = MODELS_DIR
    experiments_dir  = EXPERIMENTS_DIR
    cic_raw          = CIC_RAW_DIR
    cic_processed    = CIC_PROCESSED_DIR
    unsw_raw         = UNSW_RAW_DIR
    unsw_processed   = UNSW_PROCESSED_DIR
    baseline_models  = BASELINE_MODELS_DIR
    gs_models        = GRAPHSHIELD_MODELS_DIR

    # Dataset
    cic_label        = CIC_LABEL_COL
    cic_drop_cols    = CIC_DROP_COLS
    cic_label_map    = CIC_LABEL_MAP
    cic_zero_day     = CIC_ZERO_DAY_CLASS
    unsw_label       = UNSW_LABEL_COL
    unsw_binary      = UNSW_BINARY_COL
    unsw_id          = UNSW_ID_COL
    unsw_cat_cols    = UNSW_CAT_COLS
    unsw_zero_day    = UNSW_ZERO_DAY_CLASS

    # Splits
    train_ratio      = TRAIN_RATIO
    val_ratio        = VAL_RATIO
    test_ratio       = TEST_RATIO
    seed             = RANDOM_SEED

    # Graph
    window_size      = GRAPH_WINDOW_SIZE
    min_edges        = GRAPH_MIN_EDGES
    max_nodes        = MAX_NODES_PER_GRAPH

    # Model dims
    gat_in           = GAT_IN_CHANNELS
    gat_hidden       = GAT_HIDDEN
    gat_out          = GAT_OUT_CHANNELS
    gat_heads        = GAT_HEADS
    gat_dropout      = GAT_DROPOUT
    gat_layers       = GAT_LAYERS
    cgl_temp         = CGL_TEMPERATURE
    cgl_feat_mask    = CGL_FEAT_MASK_P
    cgl_edge_drop    = CGL_EDGE_DROP_P
    cgl_lr           = CGL_PRETRAIN_LR
    cgl_epochs       = CGL_PRETRAIN_EPOCHS
    cgl_batch        = CGL_BATCH_SIZE
    cgl_proj_dim     = CGL_PROJECTION_DIM
    temp_d_model     = TEMP_D_MODEL
    temp_heads       = TEMP_N_HEADS
    temp_layers      = TEMP_N_LAYERS
    temp_d_ff        = TEMP_D_FF
    temp_dropout     = TEMP_DROPOUT
    temp_max_seq     = TEMP_MAX_SEQ
    fusion_dim       = FUSION_DIM
    cls_hidden       = CLASSIFIER_HIDDEN
    cls_dropout      = CLASSIFIER_DROPOUT
    finetune_lr      = FINETUNE_LR
    finetune_epochs  = FINETUNE_EPOCHS
    finetune_batch   = FINETUNE_BATCH
    openset_pct      = OPENSET_THRESHOLD_PERCENTILE
    openset_temp     = OPENSET_TEMPERATURE

    # Training
    device           = DEVICE
    num_workers      = NUM_WORKERS
    weight_decay     = WEIGHT_DECAY

    # API
    api_host         = API_HOST
    api_port         = API_PORT
    cors_origins     = CORS_ORIGINS
    db_url           = DB_URL

    # Logging
    log_level        = LOG_LEVEL
    log_dir          = LOG_DIR
