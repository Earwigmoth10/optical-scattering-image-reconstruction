"""Speckle statistics used to validate the simulator against fully-developed-speckle theory.

For a circular complex Gaussian field the intensity follows a negative-exponential
distribution with speckle contrast ``C = std / mean = 1`` (Goodman, *Speckle Phenomena in Optics*).
"""
from __future__ import annotations

import numpy as np
import torch

from .forward_model import intensity


def point_source_speckle(otf: torch.Tensor) -> torch.Tensor:
    """Intensity point-spread function ``|h|^2`` for a point-source object."""
    return intensity(torch.fft.ifft2(otf))


def speckle_contrast(img: torch.Tensor) -> torch.Tensor:
    """Per-image contrast ``std/mean`` over the last two dims."""
    flat = img.flatten(-2)
    return flat.std(dim=-1, unbiased=False) / flat.mean(dim=-1).clamp_min(1e-12)


def exponential_ks_statistic(samples: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between normalised intensities and Exp(1)."""
    s = np.sort(np.asarray(samples, dtype=np.float64).ravel())
    s = s / s.mean()
    cdf_emp = np.arange(1, s.size + 1) / s.size
    cdf_th = 1.0 - np.exp(-s)
    return float(np.max(np.abs(cdf_emp - cdf_th)))


def pearson_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between corresponding images in two batches (last two dims)."""
    a0 = a.flatten(-2) - a.flatten(-2).mean(-1, keepdim=True)
    b0 = b.flatten(-2) - b.flatten(-2).mean(-1, keepdim=True)
    return (a0 * b0).sum(-1) / (a0.norm(dim=-1) * b0.norm(dim=-1)).clamp_min(1e-12)


def intensity_histogram(img: torch.Tensor, bins: int = 50, max_norm: float = 6.0):
    """Histogram of mean-normalised intensity (density) and bin centres."""
    x = img.flatten().numpy().astype(np.float64)
    x = x / x.mean()
    hist, edges = np.histogram(x, bins=bins, range=(0, max_norm), density=True)
    return hist, 0.5 * (edges[1:] + edges[:-1])
