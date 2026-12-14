import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from src.losses.reconstruction_losses import CombinedLoss, mae_loss, mse_loss, ssim_loss, ssim_map
from src.scattering import DiffuserBank, clean_measurement


def test_basic_losses_known_values():
    a, b = torch.zeros(2, 1, 12, 12), torch.full((2, 1, 12, 12), 0.5)
    assert float(mse_loss(a, b)) == pytest.approx(0.25) and float(mae_loss(a, b)) == pytest.approx(0.5)


def test_ssim_identity_and_ordering():
    x = torch.rand(2, 1, 32, 32)
    assert float(ssim_loss(x, x)) == pytest.approx(0.0, abs=1e-5)
    assert float(ssim_loss(x, torch.rand_like(x))) > float(ssim_loss(x, (x + 0.05 * torch.randn_like(x)).clamp(0, 1)))


def test_ssim_matches_scikit_image():
    rng = np.random.default_rng(0)
    a = rng.random((32, 32)).astype(np.float32)
    b = np.clip(a + 0.1 * rng.standard_normal((32, 32)), 0, 1).astype(np.float32)
    ref = structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11, data_range=1.0)
    mine = float(ssim_map(torch.from_numpy(a)[None, None], torch.from_numpy(b)[None, None]).mean())
    assert mine == pytest.approx(ref, abs=2e-4)


def test_ssim_input_validation():
    with pytest.raises(ValueError):
        ssim_map(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8))
    with pytest.raises(ValueError):
        ssim_map(torch.rand(1, 1, 32, 32), torch.rand(1, 1, 31, 32))


def test_combined_loss_weights():
    p, t = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    tot, comps = CombinedLoss(1.0, 0.5, 0.2)(p, t)
    expect = mse_loss(p, t) + 0.5 * mae_loss(p, t) + 0.2 * ssim_loss(p, t)
    assert float(tot) == pytest.approx(float(expect), rel=1e-5) and set(comps) == {"mse", "mae", "ssim"}
    with pytest.raises(ValueError):
        CombinedLoss(0, 0, 0, 0)


def test_measurement_consistency_zero_for_truth_and_positive_otherwise():
    x = torch.rand(4, 1, 32, 32)
    otf = DiffuserBank([0, 1], 32).otf(torch.tensor([0, 1, 0, 1]), 0.5)
    y = clean_measurement(x, otf)
    loss = CombinedLoss(0.0, 0.0, 0.0, 1.0, measurement_scale=1.0)
    assert float(loss(x, x, y, otf)[0]) < 1e-10
    assert float(loss(torch.rand_like(x), x, y, otf)[0]) > 1e-3
    with pytest.raises(ValueError):
        loss(x, x)


def test_loss_is_differentiable():
    p = torch.rand(2, 1, 32, 32, requires_grad=True)
    CombinedLoss(1, 1, 1)(p, torch.rand(2, 1, 32, 32))[0].backward()
    assert torch.isfinite(p.grad).all()
