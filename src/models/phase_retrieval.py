"""Baseline A: classical (non-learned) reconstruction with a *known* operator.

The measurement is intensity-only, ``y = |H x|^2``, so a linear inverse (Tikhonov/Wiener) is
NOT applicable: the phase of ``H x`` is lost and the map is nonlinear. Instead we solve the
phase-retrieval problem

    min_x  1/2 || |H x|^2 - y ||^2     s.t.  0 <= x <= 1

by projected Adam gradient descent (a simple Wirtinger-flow-style method). The gradient w.r.t. the
real image is ``2 Re( H^H [ (|Hx|^2 - y) * Hx ] )``; here it is obtained by autograd.

This baseline has an *informational advantage* over the blind networks: it is given the exact
operator ``H`` of every test sample. It uses only the known non-negativity/box prior (no learned
prior), ignores the noise model, and can stall in local minima; it is initialised from ``sqrt(y)``
rescaled to the mean level of natural images.
"""
from __future__ import annotations

import torch

from ..scattering.forward_model import clean_measurement


def phase_retrieval(
    y: torch.Tensor,
    otf: torch.Tensor,
    n_iter: int = 3000,  # chosen on validation images (300: 16.7 dB, 1000: 19.3, 3000: 20.4 mean PSNR)
    lr: float = 0.05,
    init_mean: float = 0.3,
) -> torch.Tensor:
    """Reconstruct images from intensity measurements ``y`` ``(B,1,N,N)`` (un-normalised intensity
    units) given per-sample OTFs ``(B,N,N)``. Returns ``(B,1,N,N)`` in [0, 1]."""
    y = y.detach()
    x0 = torch.sqrt(y.clamp_min(0.0))
    x0 = x0 / x0.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8) * init_mean
    x = x0.clamp(0.0, 1.0).clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        loss = 0.5 * ((clean_measurement(x, otf) - y) ** 2).sum() / y.shape[0]
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)
    return x.detach()
