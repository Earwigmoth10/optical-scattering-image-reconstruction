"""Reconstruction losses.

* ``mse_loss`` / ``mae_loss``: pixel-wise errors.
* ``ssim_loss``: ``1 - SSIM`` using the Wang et al. (2004) definition with an 11x11 Gaussian
  window (sigma 1.5), computed over valid (non-padded) positions.
* ``MeasurementConsistencyLoss``: a *genuine* physics term. Given the known forward model of the
  training pair, it penalises ``|| |H x_hat|^2 / c - y / c ||^2``. Because ``E[y] = |H x|^2`` under
  the noise model, this term is minimised in expectation by any ``x_hat`` that reproduces the
  noise-free measurement. It is only used during training (the operator is not needed at inference)
  and is *not* sufficient on its own: phase retrieval is non-unique, so many images share one
  intensity pattern.
* Perceptual (pretrained-feature) loss is deliberately *not* implemented: it would require
  downloading ImageNet weights (blocked in the build environment) and features learned on
  natural RGB photos are of doubtful relevance to 32x32 greyscale reconstruction.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..scattering.forward_model import clean_measurement


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def mae_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def gaussian_window(window_size: int = 11, sigma: float = 1.5, device=None, dtype=torch.float32) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]  # (1,1,k,k)


def ssim_map(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """SSIM map ``(B, C, H', W')`` over valid positions (population covariance)."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if min(pred.shape[-2:]) < window_size:
        raise ValueError(f"image smaller than SSIM window ({window_size})")
    c = pred.shape[1]
    w = gaussian_window(window_size, sigma, pred.device, pred.dtype).expand(c, 1, -1, -1)
    filt = lambda t: F.conv2d(t, w, groups=c)  # noqa: E731
    mu_x, mu_y = filt(pred), filt(target)
    var_x = filt(pred * pred) - mu_x ** 2
    var_y = filt(target * target) - mu_y ** 2
    cov = filt(pred * target) - mu_x * mu_y
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
    return 1.0 - ssim_map(pred, target, **kwargs).mean()


class MeasurementConsistencyLoss(nn.Module):
    """``mean( (|H x_hat|^2 / scale - y_norm)^2 )`` with the per-sample OTF of the training pair."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, pred: torch.Tensor, y_norm: torch.Tensor, otf: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(clean_measurement(pred, otf) / self.scale, y_norm)


class CombinedLoss(nn.Module):
    """``L = w_mse * MSE + w_mae * MAE + w_ssim * (1 - SSIM) [+ w_phys * L_phys]``.

    ``forward`` returns ``(total, components)``. Weights are configurable; zero weights skip the term.
    """

    def __init__(self, w_mse: float = 1.0, w_mae: float = 0.0, w_ssim: float = 0.0, w_phys: float = 0.0,
                 measurement_scale: float = 1.0) -> None:
        super().__init__()
        if min(w_mse, w_mae, w_ssim, w_phys) < 0 or (w_mse + w_mae + w_ssim + w_phys) == 0:
            raise ValueError("loss weights must be non-negative and not all zero")
        self.w = {"mse": w_mse, "mae": w_mae, "ssim": w_ssim, "phys": w_phys}
        self.phys = MeasurementConsistencyLoss(measurement_scale) if w_phys > 0 else None

    def reconstruction_part(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        comps: Dict[str, torch.Tensor] = {}
        total = pred.new_zeros(())
        if self.w["mse"] > 0:
            comps["mse"] = mse_loss(pred, target); total = total + self.w["mse"] * comps["mse"]
        if self.w["mae"] > 0:
            comps["mae"] = mae_loss(pred, target); total = total + self.w["mae"] * comps["mae"]
        if self.w["ssim"] > 0:
            comps["ssim"] = ssim_loss(pred, target); total = total + self.w["ssim"] * comps["ssim"]
        return total, comps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, y_norm: Optional[torch.Tensor] = None,
                otf: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total, comps = self.reconstruction_part(pred, target)
        if self.phys is not None:
            if y_norm is None or otf is None:
                raise ValueError("measurement-consistency loss needs y_norm and otf")
            comps["phys"] = self.phys(pred, y_norm, otf)
            total = total + self.w["phys"] * comps["phys"]
        return total, comps
