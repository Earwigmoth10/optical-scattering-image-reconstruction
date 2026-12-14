#!/usr/bin/env python
"""Split the source images, then simulate the train/val/test scattering measurements (cached in data/simulated)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import build_datasets, simulated_path  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/proposed_model.yaml")
    ap.add_argument("--regenerate", action="store_true", help="ignore the cache and re-simulate")
    args = ap.parse_args()
    d = build_datasets(load_config(args.config), regenerate=args.regenerate)
    print({k: len(d[k]) for k in ("train", "val", "test")}, "normaliser scale:", round(d["normalizer"].scale, 4))
    print("Saved:", simulated_path(load_config(args.config)))


if __name__ == "__main__":
    main()
