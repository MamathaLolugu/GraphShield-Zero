"""
GraphShield-Zero — Utility: Reproducible Seed
==============================================
Sets random seeds across all libraries to ensure reproducible results.
Call set_seed(42) at the start of any training or experiment script.
"""

import os
import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across:
    - Python random module
    - NumPy
    - PyTorch (CPU and CUDA)
    - OS environment hash seed

    Args:
        seed: Integer seed value. Default is 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic ops (may slow down training slightly)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    except ImportError:
        pass   # PyTorch not yet installed — OK during early phases

    print(f"[Seed] Random seed set to {seed} for all libraries.")
