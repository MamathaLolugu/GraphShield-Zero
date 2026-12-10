"""
GraphShield-Zero — Utility: Logger
====================================
Centralized logging setup for the entire application.
All modules should use:
    from app.utils.logger import get_logger
    logger = get_logger(__name__)
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def get_logger(name: str, log_dir: Path = None, level: str = "INFO") -> logging.Logger:
    """
    Get a configured logger instance.

    Args:
        name:    Logger name (use __name__ from calling module).
        log_dir: Optional directory to write log file. If None, logs to console only.
        level:   Log level string: DEBUG, INFO, WARNING, ERROR, CRITICAL.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if already configured
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Format: [2024-01-15 10:23:45] [INFO] [module_name] - Message
    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # --- Console handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # --- File handler (optional) ---
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        date_str  = datetime.now().strftime("%Y%m%d")
        log_file  = log_dir / f"graphshield_{date_str}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
