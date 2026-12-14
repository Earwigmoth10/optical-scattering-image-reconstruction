"""Source-image-level splitting with explicit leakage checks.

Splitting happens on the *original* images, before any scattering realisation is simulated,
so no source image (or exact duplicate of one) can appear in more than one split.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

import numpy as np


@dataclass(frozen=True)
class SourceSplit:
    """Indices into the official-train array (train/val) and official-test array (test)."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def content_hash(image: np.ndarray) -> str:
    """Hash of the image content (quantised to 8 bit so resized duplicates still collide)."""
    q = np.round(np.asarray(image) * 255.0).astype(np.uint8)
    return hashlib.sha1(q.tobytes()).hexdigest()


def _select_unique(order: np.ndarray, images: np.ndarray, n: int, forbidden: Set[str]) -> List[int]:
    chosen: List[int] = []
    for idx in order:
        h = content_hash(images[idx])
        if h in forbidden:
            continue
        forbidden.add(h)
        chosen.append(int(idx))
        if len(chosen) == n:
            return chosen
    raise ValueError(f"Could not find {n} unique images (found {len(chosen)}); reduce the split size.")


def make_source_split(
    train_pool: np.ndarray, test_pool: np.ndarray, n_train: int, n_val: int, n_test: int, seed: int = 0
) -> SourceSplit:
    """Seeded split. train/val come from ``train_pool``; test comes from the separate official
    test pool. Exact-duplicate images are never shared between splits (or repeated inside one)."""
    rng = np.random.default_rng(seed)
    seen: Set[str] = set()
    order_tr = rng.permutation(len(train_pool))
    train_idx = _select_unique(order_tr, train_pool, n_train, seen)
    rest = np.array([i for i in order_tr if i not in set(train_idx)])
    val_idx = _select_unique(rest, train_pool, n_val, seen)
    test_idx = _select_unique(rng.permutation(len(test_pool)), test_pool, n_test, seen)
    return SourceSplit(np.array(train_idx), np.array(val_idx), np.array(test_idx))


def assert_no_leakage(splits: Dict[str, Sequence[np.ndarray]] | Dict[str, np.ndarray]) -> None:
    """Raise ``AssertionError`` if any image content is shared between two splits."""
    hashes = {name: {content_hash(im) for im in imgs} for name, imgs in splits.items()}
    names = list(hashes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = hashes[a] & hashes[b]
            assert not overlap, f"Data leakage: {len(overlap)} identical images shared by '{a}' and '{b}'"
