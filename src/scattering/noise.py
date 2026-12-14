"""Measurement noise: Poisson shot noise plus Gaussian read noise, clipped at zero."""
from __future__ import annotations

from typing import Optional

import torch

from .parameters import NoiseParams


def apply_camera_noise(
    intensity: torch.Tensor, noise: NoiseParams, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Apply the camera noise model.

    Shot noise: ``Poisson(I * peak_photons) / peak_photons``; read noise: ``N(0, read_sigma^2)``.
    The result is clipped to be non-negative (a camera does not record negative counts).
    """
    out = intensity.clamp_min(0.0)
    if noise.peak_photons is not None:
        lam = out * noise.peak_photons
        out = torch.poisson(lam, generator=generator) / noise.peak_photons
    if noise.read_sigma > 0:
        out = out + noise.read_sigma * torch.randn(out.shape, generator=generator, dtype=out.dtype)
    return out.clamp_min(0.0)
