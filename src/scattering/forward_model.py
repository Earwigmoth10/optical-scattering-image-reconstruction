"""Forward measurement model ``y = |H x|^2 + n`` for coherent amplitude objects.

Assumptions (see research/mathematical_model.md): spatially coherent, monochromatic
illumination; a real, non-negative *amplitude* object ``x`` (flat phase, e.g. displayed on an
amplitude SLM); a static, linear scattering operator ``H``; an intensity-only camera;
periodic (circular) boundary conditions for the convolutional operator.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .noise import apply_camera_noise
from .parameters import NoiseParams


def apply_otf(x: torch.Tensor, otf: torch.Tensor) -> torch.Tensor:
    """Complex field after the shift-invariant operator. ``x``: ``(B,1,N,N)`` or ``(B,N,N)``;
    ``otf``: ``(N,N)`` or ``(B,N,N)``. Returns a complex tensor with the shape of ``x``."""
    if otf.dim() == 2:
        otf_b = otf
    elif otf.dim() == 3:
        otf_b = otf.unsqueeze(1) if x.dim() == 4 else otf
    else:
        raise ValueError(f"otf must have 2 or 3 dims, got {otf.dim()}")
    return torch.fft.ifft2(torch.fft.fft2(x.to(torch.complex64)) * otf_b)


def apply_dense(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Complex field after a dense transmission matrix ``H`` (``(n,n)``, ``n = N*N``)."""
    shape = x.shape
    flat = x.reshape(shape[0], -1).to(torch.complex64)
    return (flat @ matrix.T).reshape(shape)


def intensity(field: torch.Tensor) -> torch.Tensor:
    """Squared modulus of a complex field."""
    return field.real ** 2 + field.imag ** 2


def clean_measurement(x: torch.Tensor, otf: torch.Tensor) -> torch.Tensor:
    """Noise-free intensity ``|H x|^2`` (differentiable w.r.t. ``x``)."""
    return intensity(apply_otf(x, otf))


def simulate_measurement(
    x: torch.Tensor,
    otf: torch.Tensor,
    noise: NoiseParams,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(noisy_measurement, clean_intensity)``."""
    clean = clean_measurement(x, otf)
    return apply_camera_noise(clean, noise, generator), clean
