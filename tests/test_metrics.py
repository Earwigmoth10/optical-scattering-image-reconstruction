import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.evaluation.metrics import bootstrap_ci, compute_metrics, summarize


def test_perfect_reconstruction():
    x = torch.rand(3, 1, 32, 32)
    m = compute_metrics(x, x)
    assert float(m["mse"].max()) == 0 and float(m["mae"].max()) == 0
    assert float(m["psnr"].min()) == pytest.approx(100.0) and float(m["ssim"].min()) == pytest.approx(1.0, abs=1e-5)


def test_against_scikit_image():
    rng = np.random.default_rng(1)
    a = rng.random((32, 32)).astype(np.float32)
    b = np.clip(a + 0.15 * rng.standard_normal((32, 32)), 0, 1).astype(np.float32)
    m = compute_metrics(torch.from_numpy(b)[None, None], torch.from_numpy(a)[None, None])
    assert float(m["psnr"]) == pytest.approx(peak_signal_noise_ratio(a, b, data_range=1.0), abs=1e-3)
    assert float(m["ssim"]) == pytest.approx(structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11, data_range=1.0), abs=2e-4)
    assert float(m["mse"]) == pytest.approx(float(np.mean((a - b) ** 2)), rel=1e-5)
    assert float(m["mae"]) == pytest.approx(float(np.mean(np.abs(a - b))), rel=1e-5)


def test_known_psnr_and_clipping():
    t = torch.zeros(1, 1, 16, 16)
    assert float(compute_metrics(torch.full_like(t, 0.1), t)["psnr"]) == pytest.approx(20.0, abs=1e-3)
    assert float(compute_metrics(torch.full_like(t, 5.0), t)["mse"]) == pytest.approx(1.0)  # clipped to [0,1]


def test_summary_and_bootstrap():
    per = {"psnr": torch.tensor([10.0, 20.0])}
    assert summarize(per) == {"psnr_mean": 15.0, "psnr_std": 5.0}
    lo, hi = bootstrap_ci(np.random.default_rng(0).normal(5, 1, 400))
    assert lo < 5 < hi and hi - lo < 0.5
