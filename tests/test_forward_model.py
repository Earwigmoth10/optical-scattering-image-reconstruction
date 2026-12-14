import torch

from src.scattering import (DiffuserBank, NOISE_PRESETS, apply_camera_noise, apply_dense, apply_otf, clean_measurement,
                            make_dense_transmission_matrix, simulate_measurement)
from src.scattering.parameters import NoiseParams


def test_output_shape_nonnegative_and_alpha0_is_square():
    x = torch.rand(4, 1, 32, 32)
    bank = DiffuserBank([0], 32)
    y = clean_measurement(x, bank.otf(0, 0.0))
    assert y.shape == x.shape and float(y.min()) >= 0
    assert torch.allclose(y, x ** 2, atol=1e-5)  # no scattering: y = x^2 (intensity of an amplitude object)


def test_convolution_operator_matches_dense_equivalent():
    n = 8
    bank = DiffuserBank([1], n, 1.0)
    otf = bank.otf(0, 0.6)
    x = torch.rand(2, 1, n, n)
    field = apply_otf(x, otf)
    # build the dense circulant matrix from the impulse response
    cols = []
    for k in range(n * n):
        e = torch.zeros(1, 1, n, n); e.view(-1)[k] = 1
        cols.append(apply_otf(e, otf).reshape(-1))
    dense = torch.stack(cols, 1)
    assert torch.allclose(apply_dense(x, dense), field, atol=1e-5)


def test_linearity_of_field_not_intensity():
    bank = DiffuserBank([2], 16)
    otf = bank.otf(0, 0.8)
    a, b = torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16)
    assert torch.allclose(apply_otf(a + b, otf), apply_otf(a, otf) + apply_otf(b, otf), atol=1e-5)
    assert not torch.allclose(clean_measurement(a + b, otf), clean_measurement(a, otf) + clean_measurement(b, otf), atol=1e-3)


def test_measurement_is_reproducible_with_seed_and_differs_between_seeds():
    x = torch.rand(3, 1, 16, 16)
    otf = DiffuserBank([0], 16).otf(0, 0.5)
    ys = [simulate_measurement(x, otf, NOISE_PRESETS["medium"], torch.Generator().manual_seed(s))[0] for s in (1, 1, 2)]
    assert torch.equal(ys[0], ys[1]) and not torch.equal(ys[0], ys[2])


def test_noise_statistics():
    y = torch.full((200000,), 0.5)
    g = torch.Generator().manual_seed(0)
    shot = apply_camera_noise(y, NoiseParams(peak_photons=100.0), g)
    assert abs(float(shot.mean()) - 0.5) < 0.005
    assert abs(float(shot.var()) - 0.5 / 100.0) < 0.001          # Poisson: var(I) = I / peak
    read = apply_camera_noise(torch.full((200000,), 5.0), NoiseParams(read_sigma=0.1), g)
    assert abs(float(read.std()) - 0.1) < 0.005
    assert float(apply_camera_noise(torch.zeros(1000), NoiseParams(read_sigma=0.5), g).min()) >= 0


def test_forward_is_differentiable():
    x = torch.rand(1, 1, 16, 16, requires_grad=True)
    clean_measurement(x, DiffuserBank([0], 16).otf(0, 0.5)).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert make_dense_transmission_matrix(4, 0.5, 0).shape == (16, 16)
