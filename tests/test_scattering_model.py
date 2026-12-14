import numpy as np
import pytest
import torch

from src.scattering import DiffuserBank, ScatteringParams, make_dense_transmission_matrix, make_diffuser_spectrum, otf_from_spectrum
from src.scattering.speckle_simulation import exponential_ks_statistic, point_source_speckle, speckle_contrast


def test_spectrum_reproducible_and_seed_dependent():
    a, b, c = (make_diffuser_spectrum(16, 1.0, s) for s in (3, 3, 4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_spectrum_unit_energy_and_bandlimit():
    s = make_diffuser_spectrum(32, 0.5, 0)
    assert abs(float((s.abs() ** 2).sum() / 32 ** 2) - 1.0) < 1e-5
    f = torch.fft.fftfreq(32)
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    assert float(s.abs()[r > 0.25 + 1e-6].max()) == 0.0


def test_alpha_zero_is_identity_and_bounds_checked():
    s = make_diffuser_spectrum(16, 1.0, 0)
    assert torch.allclose(otf_from_spectrum(s, 0.0), torch.ones(16, 16, dtype=torch.complex64), atol=1e-6)
    with pytest.raises(ValueError):
        ScatteringParams(alpha=1.5)
    with pytest.raises(ValueError):
        make_dense_transmission_matrix(8, -0.1)


def test_fully_developed_speckle_statistics():
    """alpha=1 point-source speckle: contrast ~ 1 and exponential intensity statistics."""
    bank = DiffuserBank(list(range(30)), 32)
    psf = point_source_speckle(otf_from_spectrum(bank.spectra, 1.0, calibrate=False))
    assert abs(float(speckle_contrast(psf).mean()) - 1.0) < 0.05
    assert exponential_ks_statistic(psf.numpy()) < 0.02


def test_dense_operator_shape_and_energy():
    h = make_dense_transmission_matrix(8, 1.0, 0)
    assert h.shape == (64, 64) and h.dtype == torch.complex64
    x = torch.rand(200, 64).to(torch.complex64)
    ratio = ((x @ h.T).abs() ** 2).sum(1) / (x.abs() ** 2).sum(1)
    assert abs(float(ratio.mean()) - 1.0) < 0.1


def test_bank_batched_otf_matches_single():
    bank = DiffuserBank([5, 6, 7], 16)
    batched = bank.otf(torch.tensor([2, 0]), torch.tensor([0.3, 0.9]))
    assert torch.allclose(batched[0], bank.otf(2, 0.3)) and torch.allclose(batched[1], bank.otf(0, 0.9))
    with pytest.raises(ValueError):
        DiffuserBank([], 16)
