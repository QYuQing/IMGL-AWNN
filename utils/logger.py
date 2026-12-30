"""Logging helper that writes both to stdout and a timestamped log file."""

from __future__ import annotations

import logging
import os
from datetime import datetime


def setup_logger(logs_dir: str, name: str = "glp_dda") -> tuple[logging.Logger, str]:
    os.makedirs(logs_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(logs_dir, f"{name}_{ts}.log")

    logger = logging.getLogger(f"{name}_{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger, log_path
