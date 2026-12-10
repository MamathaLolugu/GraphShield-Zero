"""
GraphShield-Zero — Environment Verification Script
===================================================
Run this to confirm every required library is installed correctly.

Usage:
    conda activate graphshield
    python scripts/verify_environment.py
"""

import sys
import importlib

print("\n" + "="*60)
print("  GraphShield-Zero — Environment Verification")
print("="*60)
print(f"  Python: {sys.version}")
print(f"  Executable: {sys.executable}\n")

REQUIRED = [
    # (import_name,       display_name,            version_attr)
    ("torch",             "PyTorch",                "__version__"),
    ("torchvision",       "TorchVision",            "__version__"),
    ("torch_geometric",   "PyTorch Geometric",      "__version__"),
    ("sklearn",           "scikit-learn",           "__version__"),
    ("xgboost",           "XGBoost",                "__version__"),
    ("lightgbm",          "LightGBM",               "__version__"),
    ("imblearn",          "imbalanced-learn",       "__version__"),
    ("shap",              "SHAP",                   "__version__"),
    ("captum",            "__version__",            None),
    ("fastapi",           "FastAPI",                "__version__"),
    ("uvicorn",           "Uvicorn",                "__version__"),
    ("pydantic",          "Pydantic",               "__version__"),
    ("sqlalchemy",        "SQLAlchemy",             "__version__"),
    ("aiosqlite",         "aiosqlite",              "__version__"),
    ("httpx",             "httpx",                  "__version__"),
    ("pytest",            "pytest",                 "__version__"),
    ("pandas",            "pandas",                 "__version__"),
    ("numpy",             "numpy",                  "__version__"),
    ("scipy",             "scipy",                  "__version__"),
    ("matplotlib",        "matplotlib",             "__version__"),
    ("plotly",            "plotly",                 "__version__"),
    ("rich",              "rich",                   "__version__"),
    ("yaml",              "PyYAML",                 "__version__"),
    ("dotenv",            "python-dotenv",          None),
    ("networkx",          "networkx",               "__version__"),
]

passed = 0
failed = []

for import_name, display, ver_attr in REQUIRED:
    try:
        mod = importlib.import_module(import_name)
        if ver_attr and hasattr(mod, ver_attr):
            ver = getattr(mod, ver_attr)
        else:
            ver = "installed"
        print(f"  ✅  {display:<25}  {ver}")
        passed += 1
    except ImportError:
        print(f"  ❌  {display:<25}  NOT FOUND")
        failed.append(display)

print()
print("-"*60)
print(f"  Passed: {passed} / {len(REQUIRED)}")
if failed:
    print(f"  Failed: {', '.join(failed)}")
    print("\n  To fix missing packages run:")
    print("  python scripts/install_dependencies.py")
else:
    print("  All packages installed correctly! ✅")

# Check CUDA
print()
try:
    import torch
    cuda = torch.cuda.is_available()
    device = "CUDA" if cuda else "CPU (Intel Iris Xe — expected)"
    print(f"  PyTorch device: {device}")
    print(f"  torch.get_num_threads(): {torch.get_num_threads()}")
except Exception:
    pass

print("="*60 + "\n")
