"""
GraphShield-Zero — Phase 2: Environment Setup Install Script
=============================================================
Run this script from inside the graphshield conda environment to
install all remaining pip dependencies after PyTorch is installed.

Usage:
    conda activate graphshield
    python scripts/install_dependencies.py
"""

import subprocess
import sys
import os


def run(cmd, desc):
    print(f"\n{'='*60}")
    print(f"  Installing: {desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"  [ERROR] Failed to install: {desc}")
        print(f"  Try running manually: {cmd}")
    else:
        print(f"  [OK] Successfully installed: {desc}")
    return result.returncode == 0


print("\nGraphShield-Zero — Dependency Installation")
print("============================================")
print(f"Python: {sys.version}")
print(f"Executable: {sys.executable}\n")

# Step 1: Verify PyTorch
print("Step 1: Checking PyTorch...")
try:
    import torch
    print(f"  [OK] PyTorch {torch.__version__} already installed.")
    print(f"  CUDA available: {torch.cuda.is_available()}")
except ImportError:
    print("  [ERROR] PyTorch not found! Please install it first:")
    print("  pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)

# Step 2: PyTorch Geometric
print("\nStep 2: Installing PyTorch Geometric...")
run(
    "pip install torch-geometric==2.5.3",
    "torch-geometric"
)

# Step 3: Core ML
print("\nStep 3: Installing core ML libraries...")
run(
    "pip install scikit-learn==1.5.1 xgboost==2.0.3 lightgbm==4.4.0 imbalanced-learn==0.12.3",
    "scikit-learn + XGBoost + LightGBM + imbalanced-learn"
)

# Step 4: Explainability
print("\nStep 4: Installing explainability libraries...")
run(
    "pip install shap==0.45.1 captum==0.7.0",
    "SHAP + Captum"
)

# Step 5: FastAPI + Server
print("\nStep 5: Installing FastAPI backend stack...")
run(
    'pip install "fastapi==0.111.0" "uvicorn[standard]==0.30.1" pydantic==2.7.4 python-multipart==0.0.9 aiofiles==23.2.1',
    "FastAPI + Uvicorn + Pydantic"
)

# Step 6: Database
print("\nStep 6: Installing database libraries...")
run(
    "pip install sqlalchemy==2.0.31 aiosqlite==0.20.0",
    "SQLAlchemy + aiosqlite"
)

# Step 7: Testing
print("\nStep 7: Installing testing tools...")
run(
    "pip install httpx==0.27.0 pytest==8.2.2 pytest-asyncio==0.23.7",
    "httpx + pytest + pytest-asyncio"
)

# Step 8: Utilities
print("\nStep 8: Installing utility libraries...")
run(
    "pip install plotly==5.22.0 python-dotenv==1.0.1 colorama==0.4.6 rich==13.7.1 pyyaml==6.0.1 packaging",
    "plotly + python-dotenv + colorama + rich + pyyaml"
)

# Step 9: Verify
print("\n\nAll installations complete. Running verification...")
result = subprocess.run(
    f"{sys.executable} scripts/verify_environment.py",
    shell=True,
    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

if result.returncode == 0:
    print("\n[SUCCESS] Environment is fully set up!")
    print("Next step: Approve Phase 2 --> Start Phase 3 (Data Preprocessing)")
else:
    print("\n[WARNING] Some packages may still be missing. Check output above.")
