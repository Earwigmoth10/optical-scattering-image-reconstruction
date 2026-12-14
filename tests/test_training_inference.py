import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ScatteringDataset, simulate_split
from src.data.transforms import MeasurementNormalizer
from src.losses.reconstruction_losses import CombinedLoss
from src.models import build_model
from src.models.phase_retrieval import phase_retrieval
from src.scattering import DiffuserBank, NOISE_PRESETS, clean_measurement
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.device import get_device


def _toy(n=32):
    imgs = np.zeros((n, 32, 32), np.float32)
    rng = np.random.default_rng(0)
    for i in range(n):  # random rectangles: easy structure
        r, c = rng.integers(4, 20, 2)
        imgs[i, r:r + 8, c:c + 8] = rng.uniform(0.4, 1.0)
    bank = DiffuserBank([0, 1], 32)
    arr = simulate_split(imgs, bank, np.arange(n) % 2, np.full(n, 0.3, np.float32), NOISE_PRESETS["low"], 1)
    return ScatteringDataset(arr, MeasurementNormalizer.fit(torch.from_numpy(arr["measurements"]))), bank


def test_trainer_runs_resumes_and_checkpoints(tmp_path):
    ds, bank = _toy()
    cfg = {"epochs": 2, "lr": 1e-3, "optimizer": "adam", "scheduler": "cosine", "resume": True, "early_stopping_patience": 0}
    loss = CombinedLoss(1.0, 0, 0.2, 0.05, measurement_scale=ds.normalizer.scale)
    mk = lambda: Trainer(build_model("unet", dict(base=4, depth=2)), loss, cfg, get_device("cpu"), "t", bank=bank,
                         ckpt_root=str(tmp_path / "ck"), log_root=str(tmp_path / "log"), extra_meta={"x": 1})
    loader = DataLoader(ds, batch_size=8)
    s1 = mk().fit(loader, loader, max_seconds=0.0)       # pauses after the first epoch
    assert s1["status"] == "paused" and s1["epochs_done"] == 1
    s2 = mk().fit(loader, loader)                        # resumes from last.pt
    assert s2["status"] == "completed" and s2["epochs_done"] == 2
    assert (tmp_path / "ck" / "t" / "best.pt").exists() and (tmp_path / "log" / "t" / "history.csv").exists()


def test_training_reduces_loss():
    ds, _ = _toy(64)
    torch.manual_seed(0)
    m = build_model("unet", dict(base=8, depth=2))
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    y, x = ds.measurements, ds.images
    first = None
    for _ in range(60):
        opt.zero_grad(); l = torch.nn.functional.mse_loss(m(y), x); l.backward(); opt.step()
        first = first if first is not None else float(l)
    assert float(l) < 0.7 * first


def test_nonfinite_loss_raises(tmp_path):
    ds, bank = _toy(8)
    m = build_model("unet", dict(base=4, depth=2))
    cfg = {"epochs": 1, "lr": 1e-3, "resume": False}
    t = Trainer(m, CombinedLoss(1.0), cfg, get_device("cpu"), "nan", bank=bank, ckpt_root=str(tmp_path), log_root=str(tmp_path))
    ds.measurements[0] = float("nan")
    with pytest.raises(FloatingPointError):
        t.fit(DataLoader(ds, batch_size=8), DataLoader(ds, batch_size=8))


def test_phase_retrieval_recovers_clean_ballistic_dominated_images():
    imgs = torch.zeros(4, 1, 32, 32)
    imgs[:, :, 8:20, 10:24] = torch.rand(4, 1, 1, 1) * 0.5 + 0.4
    otf = DiffuserBank([0], 32).otf(torch.zeros(4, dtype=torch.long), 0.1)
    rec = phase_retrieval(clean_measurement(imgs, otf), otf, n_iter=1500)
    assert float(((rec - imgs) ** 2).mean()) < 0.02


def test_device_and_config(tmp_path):
    assert get_device("auto").type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            get_device("cuda")
    (tmp_path / "base.yaml").write_text("a: {x: 1, y: 2}\nb: 3\n")
    (tmp_path / "child.yaml").write_text("defaults: [base]\na: {y: 5}\n")
    cfg = load_config(tmp_path / "child.yaml", ["a.z=7", "b=4"])
    assert cfg == {"a": {"x": 1, "y": 5, "z": 7}, "b": 4}
    with pytest.raises(ValueError):
        load_config(tmp_path / "child.yaml", ["bad"])


@pytest.mark.skipif(not __import__("pathlib").Path("checkpoints/unet/best.pt").exists(), reason="needs trained checkpoint")
def test_inference_with_trained_checkpoint():
    from src.inference.reconstruct import reconstruct_measurement
    rec = reconstruct_measurement("unet", np.random.default_rng(0).random((32, 32)).astype(np.float32) * 0.3)
    assert rec.shape == (32, 32) and rec.min() >= 0 and rec.max() <= 1
