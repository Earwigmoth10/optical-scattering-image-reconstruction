"""Inference: reconstruct an image from a (raw-intensity) scattering measurement."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..utils.file_utils import resolve_path


def load_measurement(path: str | Path, index: int = 0) -> np.ndarray:
    """Load one measurement ``(N, N)`` from ``.npy`` / ``.npz`` (key ``measurements``, sample ``index``)
    or an image file (greyscale, interpreted as raw intensity scaled to [0, 1])."""
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix == ".npy":
        arr = np.load(p)
    elif p.suffix == ".npz":
        with np.load(p) as d:
            key = "measurements" if "measurements" in d.files else d.files[0]
            arr = d[key]
    else:
        from PIL import Image
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[index]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D measurement, got shape {arr.shape}")
    return arr


@torch.no_grad()
def reconstruct_measurement(run: str, measurement: np.ndarray, which: str = "best") -> np.ndarray:
    """Reconstruct with the checkpoint ``checkpoints/<run>/<which>.pt``. ``measurement`` must be raw
    camera intensity in the units used by the simulator (the training normalisation constant stored
    in the checkpoint is applied internally)."""
    from ..evaluation.evaluate import load_trained_model
    model, scale = load_trained_model(run, which)
    y = torch.from_numpy(np.asarray(measurement, dtype=np.float32))[None, None] / scale
    return model(y)[0, 0].clamp(0, 1).numpy()
