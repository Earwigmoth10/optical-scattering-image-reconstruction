"""Simulated scattering dataset: generation, storage, and a PyTorch ``Dataset``."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..scattering.forward_model import clean_measurement
from ..scattering.noise import apply_camera_noise
from ..scattering.operators import DiffuserBank
from ..scattering.parameters import NoiseParams, noise_from_config
from ..utils.file_utils import resolve_path, save_json
from .data_splitting import assert_no_leakage, make_source_split
from .preprocessing import load_processed_images
from .transforms import MeasurementNormalizer


def simulate_split(
    images: np.ndarray,
    bank: DiffuserBank,
    diffuser_idx: np.ndarray,
    alpha: np.ndarray,
    noise: NoiseParams,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Simulate measurements for ``images`` ``(n, N, N)``; sample ``i`` is observed through diffuser
    ``diffuser_idx[i]`` at strength ``alpha[i]``. Fully deterministic given ``seed``."""
    x = torch.from_numpy(images).float().unsqueeze(1)
    otf = bank.otf(torch.from_numpy(diffuser_idx).long(), torch.from_numpy(alpha).float())
    clean = clean_measurement(x, otf)
    gen = torch.Generator().manual_seed(int(seed))
    noisy = apply_camera_noise(clean, noise, gen)
    return {
        "images": images.astype(np.float32),
        "measurements": noisy.squeeze(1).numpy().astype(np.float32),
        "clean_intensity": clean.squeeze(1).numpy().astype(np.float32),
        "diffuser_idx": diffuser_idx.astype(np.int64),
        "alpha": alpha.astype(np.float32),
    }


def save_simulated(path: str | Path, arrays: Dict[str, np.ndarray], meta: Optional[dict] = None) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    if meta is not None:
        save_json(meta, p.with_suffix(".json"))
    return p


def load_simulated(path: str | Path) -> Dict[str, np.ndarray]:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python scripts/generate_scattering_data.py` first.")
    with np.load(p) as d:
        return {k: d[k] for k in d.files}


class ScatteringDataset(Dataset):
    """In-memory dataset of ``(measurement, image)`` pairs.

    Each item is a dict: ``measurement`` ``(1,N,N)`` (normalised), ``image`` ``(1,N,N)``,
    ``diffuser_idx`` (int), ``alpha`` (float).
    """

    def __init__(self, arrays: Dict[str, np.ndarray], normalizer: MeasurementNormalizer, n: Optional[int] = None):
        n = len(arrays["images"]) if n is None else min(n, len(arrays["images"]))
        self.images = torch.from_numpy(arrays["images"][:n]).unsqueeze(1).float()
        self.measurements = normalizer(torch.from_numpy(arrays["measurements"][:n]).unsqueeze(1).float())
        self.diffuser_idx = torch.from_numpy(arrays["diffuser_idx"][:n]).long()
        self.alpha = torch.from_numpy(arrays["alpha"][:n]).float()
        self.normalizer = normalizer

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "measurement": self.measurements[i],
            "image": self.images[i],
            "diffuser_idx": self.diffuser_idx[i],
            "alpha": self.alpha[i],
        }


def make_train_bank(cfg: dict) -> DiffuserBank:
    s = cfg["scattering"]
    return DiffuserBank(s["train_diffuser_seeds"], int(cfg["dataset"]["image_size"]), float(s["pupil_fraction"]))


def make_unseen_bank(cfg: dict) -> DiffuserBank:
    s = cfg["scattering"]
    return DiffuserBank(s["unseen_diffuser_seeds"], int(cfg["dataset"]["image_size"]), float(s["pupil_fraction"]))


def generate_all_splits(cfg: dict) -> Dict[str, Dict[str, np.ndarray]]:
    """Split source images, then simulate the train / val / test(in-distribution) sets."""
    d, s = cfg["dataset"], cfg["scattering"]
    tr_imgs, _, te_imgs, _ = load_processed_images(cfg)
    split = make_source_split(tr_imgs, te_imgs, d["n_train"], d["n_val"], d["n_test"], d["split_seed"])
    imgs = {"train": tr_imgs[split.train_idx], "val": tr_imgs[split.val_idx], "test": te_imgs[split.test_idx]}
    assert_no_leakage(imgs)
    bank = make_train_bank(cfg)
    noise = noise_from_config(s.get("noise_levels"))[s["noise_train"]]
    out = {}
    for k, (name, x) in enumerate(imgs.items()):
        rng = np.random.default_rng(int(s["simulation_seed"]) + k)
        didx = rng.integers(0, len(bank), len(x))
        alpha = rng.choice(np.asarray(s["train_alphas"], dtype=np.float32), len(x))
        out[name] = simulate_split(x, bank, didx, alpha, noise, int(s["simulation_seed"]) + 100 + k)
    return out


def simulated_path(cfg: dict) -> Path:
    return resolve_path(cfg["dataset"]["simulated_dir"]) / "simulated_dataset.npz"


def build_datasets(cfg: dict, n_train: Optional[int] = None, regenerate: bool = False) -> Dict[str, object]:
    """Load (or generate and cache) the simulated splits and wrap them as datasets.

    Returns a dict with ``train``, ``val``, ``test`` datasets, the ``normalizer`` and the
    training ``bank``. ``n_train`` truncates the training set (nested subsets; the source images
    are already in random order).
    """
    path = simulated_path(cfg)
    flat: Dict[str, np.ndarray]
    if path.exists() and not regenerate:
        flat = load_simulated(path)
        splits = {k: {kk[len(k) + 1:]: v for kk, v in flat.items() if kk.startswith(k + "/")} for k in ("train", "val", "test")}
    else:
        splits = generate_all_splits(cfg)
        flat = {f"{k}/{kk}": v for k, d in splits.items() for kk, v in d.items()}
        save_simulated(path, flat, {"config": {"dataset": cfg["dataset"], "scattering": cfg["scattering"]}})
    normalizer = MeasurementNormalizer.fit(torch.from_numpy(splits["train"]["measurements"]))
    return {
        "train": ScatteringDataset(splits["train"], normalizer, n_train),
        "val": ScatteringDataset(splits["val"], normalizer),
        "test": ScatteringDataset(splits["test"], normalizer),
        "normalizer": normalizer,
        "bank": make_train_bank(cfg),
        "splits": splits,
    }
