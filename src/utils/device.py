"""Device selection and environment inspection."""
from __future__ import annotations

import os
import platform
import shutil
import sys
from typing import Any, Dict

import torch


def get_device(preference: str = "auto") -> torch.device:
    """``auto`` picks CUDA when available and falls back to CPU. An explicit ``cuda`` request
    without a GPU raises instead of silently running on CPU."""
    pref = preference.lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    return torch.device(pref)


def _total_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except OSError:
        return None
    return None


def describe_environment() -> Dict[str, Any]:
    """Return a dictionary describing the software/hardware environment (for logs/reports)."""
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "ram_gb": _total_ram_gb(),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1024 ** 3, 2),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
