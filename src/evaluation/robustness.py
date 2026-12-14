"""Deterministic evaluation conditions (diffuser set x scattering strength x noise level)."""
from __future__ import annotations

import zlib
from typing import Dict, Tuple

import numpy as np
import torch

from ..data.dataset import make_train_bank, make_unseen_bank, simulate_split
from ..scattering.parameters import noise_from_config


def condition_seed(key: str) -> int:
    return zlib.crc32(key.encode()) % (2 ** 31)


def make_condition(cfg: dict, images: np.ndarray, diffusers: str, alpha: float, noise_name: str
                   ) -> Tuple[Dict[str, np.ndarray], torch.Tensor]:
    """Simulate ``images`` through ``diffusers`` ('seen' = training media, 'unseen' = held-out media)
    at strength ``alpha`` and noise level ``noise_name``. Returns (arrays, per-sample OTFs).
    The same key always yields identical data, so every method sees identical measurements."""
    bank = make_train_bank(cfg) if diffusers == "seen" else make_unseen_bank(cfg)
    noise = noise_from_config(cfg["scattering"].get("noise_levels"))[noise_name]
    seed = condition_seed(f"{diffusers}|{alpha:.3f}|{noise_name}")
    n = len(images)
    didx = np.random.default_rng(seed).integers(0, len(bank), n)
    a = np.full(n, alpha, dtype=np.float32)
    arrays = simulate_split(images, bank, didx, a, noise, seed + 1)
    otf = bank.otf(torch.from_numpy(didx).long(), torch.from_numpy(a))
    return arrays, otf
