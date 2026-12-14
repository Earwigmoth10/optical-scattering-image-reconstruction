"""Training-history logging (CSV + console)."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List

from ..utils.file_utils import ensure_dir


def get_logger(name: str = "scatter") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def write_history_csv(history: List[Dict[str, float]], path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    if not history:
        return p
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    return p
