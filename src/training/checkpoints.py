"""Checkpoint saving/loading (model + optimiser + scheduler + history + config)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ..utils.file_utils import resolve_path


def save_checkpoint(path: str | Path, model: nn.Module, extra: Optional[Dict[str, Any]] = None,
                    optimizer=None, scheduler=None) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"model_state": model.state_dict(), **(extra or {})}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)  # atomic: a crash mid-write never leaves a corrupt checkpoint
    return p


def load_checkpoint(path: str | Path, model: Optional[nn.Module] = None, optimizer=None, scheduler=None,
                    map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    ckpt = torch.load(p, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return ckpt
