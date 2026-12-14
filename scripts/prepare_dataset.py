#!/usr/bin/env python
"""Download (checksum-verified) and preprocess the Fashion-MNIST source images."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import prepare_fashion_mnist  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--no-download", action="store_true", help="use files already in data/raw")
    args = ap.parse_args()
    out = prepare_fashion_mnist(load_config(args.config), download=not args.no_download)
    print(f"Prepared dataset: {out}")


if __name__ == "__main__":
    main()
