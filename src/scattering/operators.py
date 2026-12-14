"""Scattering operator generation.

Two simplified coherent transmission operators are provided (see research/mathematical_model.md):

* ``memory_effect`` -- a shift-invariant (convolutional) operator with a complex random
  point-spread function. This is the thin-scatterer / optical-memory-effect regime used
  by speckle-correlation imaging. It is the operator used for all experiments.
* ``dense`` -- a full random transmission matrix with i.i.d. complex Gaussian entries
  (Popoff-style). Implemented and tested, but not used for training: it has no spatial
  structure, so convolutional networks have no matching inductive bias.

Both are mixtures ``H = sqrt(1-alpha) * I + sqrt(alpha) * G``: an unscattered ("ballistic")
component plus a scattered component ``G`` with unit energy. ``alpha`` is therefore the
scattered-energy fraction and is the scattering-strength knob.

These are *toy models*. They do not represent absorption, depth-dependent scattering, finite
memory-effect range, polarisation, or any specific physical medium.
"""
from __future__ import annotations

import math
from typing import Sequence, Union

import torch

ArrayLikeFloat = Union[float, torch.Tensor]


def _generator(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def pupil_mask(size: int, pupil_fraction: float = 1.0) -> torch.Tensor:
    """Circular low-pass mask in frequency space; radius = 0.5 * pupil_fraction cycles/pixel."""
    f = torch.fft.fftfreq(size)
    fx, fy = torch.meshgrid(f, f, indexing="ij")
    return (torch.sqrt(fx ** 2 + fy ** 2) <= 0.5 * pupil_fraction + 1e-9).float()


def make_diffuser_spectrum(size: int, pupil_fraction: float = 1.0, seed: int = 0) -> torch.Tensor:
    """Fourier transform of the scattered component ``g`` (complex64, shape ``(size, size)``).

    ``g`` is a circular complex Gaussian random field band-limited by the pupil, normalised to
    unit energy: ``sum |g|^2 = 1``. By Parseval this means ``mean |g_hat|^2 = 1``.
    """
    gen = _generator(seed)
    re = torch.randn(size, size, generator=gen)
    im = torch.randn(size, size, generator=gen)
    spec = torch.complex(re, im) / math.sqrt(2.0) * pupil_mask(size, pupil_fraction)
    energy = (spec.abs() ** 2).sum() / size ** 2
    return (spec / torch.sqrt(energy)).to(torch.complex64)


def natural_image_weights(size: int) -> torch.Tensor:
    """Weights ``~ 1/(f^2 + (1/N)^2)`` approximating the power spectrum of natural images."""
    f = torch.fft.fftfreq(size)
    fx, fy = torch.meshgrid(f, f, indexing="ij")
    return 1.0 / (fx ** 2 + fy ** 2 + (1.0 / size) ** 2)


def otf_from_spectrum(
    spectrum: torch.Tensor, alpha: ArrayLikeFloat, calibrate: bool = True
) -> torch.Tensor:
    """OTF of ``h = sqrt(1-alpha) delta + sqrt(alpha) g`` (the OTF of delta is 1).

    ``spectrum``: ``(..., N, N)``; ``alpha``: float or tensor broadcastable to ``spectrum``'s batch dims.

    ``calibrate``: rescale each OTF so that an object with a natural-image-like (1/f^2) power
    spectrum is transmitted with unit power gain. Without it the transmitted power of
    low-frequency-dominated images varies strongly between random diffusers (the random gain at
    the lowest frequencies of one speckle realisation is exponentially distributed), which would
    make absolute brightness unrecoverable. The option models an exposure calibrated per
    medium; it does not change the speckle structure.
    """
    a = torch.as_tensor(alpha, dtype=torch.float32)
    if a.dim() > 0:
        a = a.reshape(-1, *([1] * (spectrum.dim() - 1)))
    otf = (torch.sqrt(1.0 - a) + torch.sqrt(a) * spectrum).to(torch.complex64)
    if calibrate:
        w = natural_image_weights(spectrum.shape[-1])
        gain = ((otf.abs() ** 2) * w).sum((-2, -1)) / w.sum()
        otf = otf / torch.sqrt(gain)[..., None, None]
    return otf


class DiffuserBank:
    """A fixed set of scattering-medium realisations ("diffusers") identified by integer seeds.

    The same diffuser (random field ``g``) can be evaluated at several scattering strengths.
    """

    def __init__(self, seeds: Sequence[int], size: int = 32, pupil_fraction: float = 1.0) -> None:
        if len(seeds) == 0:
            raise ValueError("DiffuserBank needs at least one seed")
        self.seeds = [int(s) for s in seeds]
        self.size = size
        self.pupil_fraction = pupil_fraction
        self.spectra = torch.stack([make_diffuser_spectrum(size, pupil_fraction, s) for s in self.seeds])

    def __len__(self) -> int:
        return len(self.seeds)

    def otf(self, index: Union[int, torch.Tensor], alpha: ArrayLikeFloat) -> torch.Tensor:
        """OTF for diffuser ``index`` (int or LongTensor ``(B,)``) at strength ``alpha``."""
        if isinstance(index, int):
            return otf_from_spectrum(self.spectra[index], alpha)
        idx = torch.as_tensor(index, dtype=torch.long)
        return otf_from_spectrum(self.spectra[idx], alpha)


def make_dense_transmission_matrix(size: int, alpha: float, seed: int = 0) -> torch.Tensor:
    """Dense operator ``H = sqrt(1-alpha) I + sqrt(alpha) G`` of shape ``(size^2, size^2)``.

    ``G`` has i.i.d. entries ``CN(0, 1/n)`` with ``n = size^2`` so that ``E ||G x||^2 = ||x||^2``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    n = size * size
    gen = _generator(seed)
    g = torch.complex(torch.randn(n, n, generator=gen), torch.randn(n, n, generator=gen)) / math.sqrt(2.0 * n)
    eye = torch.eye(n, dtype=torch.complex64)
    return (math.sqrt(1.0 - alpha) * eye + math.sqrt(alpha) * g).to(torch.complex64)
