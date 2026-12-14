import gzip
import struct

import numpy as np
import pytest
import torch

from src.data.data_splitting import assert_no_leakage, content_hash, make_source_split
from src.data.dataset import ScatteringDataset, simulate_split
from src.data.preprocessing import parse_idx_images, parse_idx_labels, resize_images, validate_images
from src.data.transforms import MeasurementNormalizer
from src.scattering import DiffuserBank, NOISE_PRESETS


def _write_idx(path, imgs):
    n, h, w = imgs.shape
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">IIII", 2051, n, h, w) + imgs.tobytes())


def test_idx_parsing_roundtrip(tmp_path):
    imgs = np.random.default_rng(0).integers(0, 256, (5, 28, 28), dtype=np.uint8)
    _write_idx(tmp_path / "x.gz", imgs)
    assert np.array_equal(parse_idx_images(tmp_path / "x.gz"), imgs)
    with gzip.open(tmp_path / "l.gz", "wb") as f:
        f.write(struct.pack(">II", 2049, 3) + bytes([1, 2, 3]))
    assert parse_idx_labels(tmp_path / "l.gz").tolist() == [1, 2, 3]


def test_bad_magic_rejected(tmp_path):
    with gzip.open(tmp_path / "bad.gz", "wb") as f:
        f.write(struct.pack(">IIII", 1234, 1, 2, 2) + b"\x00" * 4)
    with pytest.raises(ValueError):
        parse_idx_images(tmp_path / "bad.gz")


def test_resize_and_validate():
    out = resize_images(np.full((3, 28, 28), 128, np.uint8), 32)
    assert out.shape == (3, 32, 32) and out.dtype == np.float32
    validate_images(out, 32)
    with pytest.raises(ValueError):
        validate_images(out + 5.0)
    with pytest.raises(ValueError):
        validate_images(out, 16)


def test_split_has_no_leakage_even_with_duplicates():
    rng = np.random.default_rng(0)
    train_pool = rng.random((300, 8, 8)).astype(np.float32)
    train_pool[10] = train_pool[11] = train_pool[12]          # exact duplicates inside the pool
    test_pool = rng.random((100, 8, 8)).astype(np.float32)
    test_pool[0] = train_pool[50]                              # duplicate across pools
    s = make_source_split(train_pool, test_pool, 100, 30, 40, seed=1)
    assert len({*s.train_idx} & {*s.val_idx}) == 0
    assert_no_leakage({"train": train_pool[s.train_idx], "val": train_pool[s.val_idx], "test": test_pool[s.test_idx]})
    again = make_source_split(train_pool, test_pool, 100, 30, 40, seed=1)
    assert np.array_equal(s.train_idx, again.train_idx)


def test_leakage_detector_fires():
    a = np.random.default_rng(0).random((5, 8, 8)).astype(np.float32)
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": a, "test": a[:2]})
    assert content_hash(a[0]) == content_hash(a[0].copy())


def test_dataset_shapes_and_normalisation():
    rng = np.random.default_rng(0)
    imgs = rng.random((6, 32, 32)).astype(np.float32)
    bank = DiffuserBank([0, 1], 32)
    arr = simulate_split(imgs, bank, np.array([0, 1] * 3), np.full(6, 0.5, np.float32), NOISE_PRESETS["medium"], 3)
    norm = MeasurementNormalizer.fit(torch.from_numpy(arr["measurements"]))
    ds = ScatteringDataset(arr, norm)
    item = ds[0]
    assert len(ds) == 6 and item["measurement"].shape == (1, 32, 32) and item["image"].shape == (1, 32, 32)
    assert abs(float(ds.measurements.mean()) - 1.0) < 1e-4
    assert len(ScatteringDataset(arr, norm, n=2)) == 2
