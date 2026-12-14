"""Download, parse, resize and validate the source-image dataset (Fashion-MNIST).

Fashion-MNIST (Xiao, Rasul, Vollgraf 2017; MIT licence) is fetched from the authors' GitHub
repository. It provides 60,000 training and 10,000 test greyscale images (28x28). Images
are bilinearly resized to ``image_size`` and kept in [0, 1].
"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.file_utils import ensure_dir, resolve_path, sha256_file

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# SHA-256 of the archives as downloaded from the repository above (integrity pin).
FILES: Dict[str, str] = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def parse_idx_images(path: str | Path) -> np.ndarray:
    """Parse a (gzipped) IDX3 image file into a ``uint8`` array ``(n, h, w)``."""
    p = resolve_path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"{p} is not an IDX3 image file (magic={magic})")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if data.size != n * h * w:
        raise ValueError(f"{p}: expected {n*h*w} pixels, found {data.size}")
    return data.reshape(n, h, w)


def parse_idx_labels(path: str | Path) -> np.ndarray:
    p = resolve_path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"{p} is not an IDX1 label file (magic={magic})")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if data.size != n:
        raise ValueError(f"{p}: expected {n} labels, found {data.size}")
    return data


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Download ``url`` to ``dest`` (skipped if present and valid) and verify its checksum."""
    dest = Path(dest)
    if dest.exists() and (expected_sha256 is None or sha256_file(dest) == expected_sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 (fixed https URL)
    if expected_sha256 is not None and sha256_file(dest) != expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {url}; the file was removed. Re-run or check the source.")
    return dest


def resize_images(images_u8: np.ndarray, size: int) -> np.ndarray:
    """Resize ``(n, h, w)`` uint8 images to ``(n, size, size)`` float32 in [0, 1] (bilinear)."""
    t = torch.from_numpy(images_u8.astype(np.float32) / 255.0).unsqueeze(1)
    if t.shape[-1] != size or t.shape[-2] != size:
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze(1).clamp_(0.0, 1.0).numpy()


def validate_images(images: np.ndarray, size: int | None = None) -> None:
    """Raise ``ValueError`` if images are malformed (shape, dtype, NaN/Inf, range)."""
    if images.ndim != 3:
        raise ValueError(f"expected (n, h, w) images, got shape {images.shape}")
    if size is not None and images.shape[1:] != (size, size):
        raise ValueError(f"expected spatial size {(size, size)}, got {images.shape[1:]}")
    if not np.isfinite(images).all():
        raise ValueError("images contain NaN or Inf")
    if images.min() < 0.0 or images.max() > 1.0:
        raise ValueError(f"image values outside [0, 1]: [{images.min()}, {images.max()}]")


def prepare_fashion_mnist(cfg: dict, download: bool = True) -> Path:
    """Download (checksum-verified), resize and store the dataset as one ``.npz``."""
    dcfg = cfg["dataset"]
    size = int(dcfg["image_size"])
    raw_dir = ensure_dir(dcfg["raw_dir"])
    out = resolve_path(dcfg["processed_file"])
    for name, digest in FILES.items():
        path = raw_dir / name
        if download:
            download_file(BASE_URL + name, path, digest)
        elif not path.exists():
            raise FileNotFoundError(f"{path} is missing and download=False")
    train = resize_images(parse_idx_images(raw_dir / "train-images-idx3-ubyte.gz"), size)
    test = resize_images(parse_idx_images(raw_dir / "t10k-images-idx3-ubyte.gz"), size)
    validate_images(train, size)
    validate_images(test, size)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        train_images=np.round(train * 255.0).astype(np.uint8),  # 8-bit storage (source is 8-bit)
        train_labels=parse_idx_labels(raw_dir / "train-labels-idx1-ubyte.gz"),
        test_images=np.round(test * 255.0).astype(np.uint8),
        test_labels=parse_idx_labels(raw_dir / "t10k-labels-idx1-ubyte.gz"),
    )
    return out


def load_processed_images(cfg: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(train_images, train_labels, test_images, test_labels)``."""
    path = resolve_path(cfg["dataset"]["processed_file"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/prepare_dataset.py` first.")
    d = np.load(path)
    train = d["train_images"].astype(np.float32) / 255.0
    test = d["test_images"].astype(np.float32) / 255.0
    return train, d["train_labels"], test, d["test_labels"]
