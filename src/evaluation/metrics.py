"""Image-quality metrics (all computed per sample, images in [0, 1], ``(B, 1, H, W)``).

* PSNR: monotone in MSE; blind to structure and spatial error distribution.
* SSIM: local luminance/contrast/structure agreement (11x11 Gaussian, valid region); can be
  insensitive to small global brightness changes, and is not calibrated to human perception on
  speckle-corrupted reconstructions.
* MSE / MAE: pixel errors; MAE is less dominated by a few large errors.
All four reward fidelity to the *reference image*, not scientific usefulness of the reconstruction.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from ..losses.reconstruction_losses import ssim_map

PSNR_CAP = 100.0


def mse_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).flatten(1).mean(1)


def mae_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().flatten(1).mean(1)


def psnr_per_sample(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = mse_per_sample(pred, target).clamp_min(1e-10)
    return (10.0 * torch.log10(data_range ** 2 / mse)).clamp_max(PSNR_CAP)


def ssim_per_sample(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    return ssim_map(pred, target, data_range=data_range).flatten(1).mean(1)


@torch.no_grad()
def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-sample PSNR, SSIM, MSE, MAE (predictions are clipped to [0, 1] first)."""
    pred = pred.clamp(0.0, 1.0)
    return {
        "psnr": psnr_per_sample(pred, target),
        "ssim": ssim_per_sample(pred, target),
        "mse": mse_per_sample(pred, target),
        "mae": mae_per_sample(pred, target),
    }


def summarize(per_sample: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in per_sample.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_std"] = float(v.std(unbiased=False))
    return out


def bootstrap_ci(values, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean over test samples (does NOT capture training-seed variance)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
