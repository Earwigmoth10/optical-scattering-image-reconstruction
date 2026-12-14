#!/usr/bin/env python
"""Reconstruct an image from a scattering measurement with a trained checkpoint.

Examples
  python scripts/reconstruct_image.py --run unet --test-index 3 --alpha 0.5 --diffusers unseen
  python scripts/reconstruct_image.py --run proposed --input my_measurement.npy --out out.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data.dataset import build_datasets  # noqa: E402
from src.evaluation.robustness import make_condition  # noqa: E402
from src.inference.reconstruct import load_measurement, reconstruct_measurement  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.file_utils import ensure_dir, resolve_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="proposed", help="run name under checkpoints/ (cnn, unet, proposed, ...)")
    ap.add_argument("--input", help="measurement file (.npy/.npz/.png). If omitted, a test image is simulated.")
    ap.add_argument("--test-index", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--diffusers", choices=["seen", "unseen"], default="unseen")
    ap.add_argument("--noise", default="medium")
    ap.add_argument("--out", default="results/reconstructions/example_reconstruction.png")
    args = ap.parse_args()

    reference = None
    if args.input:
        y = load_measurement(args.input)
    else:
        cfg = load_config("configs/proposed_model.yaml")
        imgs = build_datasets(cfg)["splits"]["test"]["images"]
        arrays, _ = make_condition(cfg, imgs, args.diffusers, args.alpha, args.noise)
        y, reference = arrays["measurements"][args.test_index], imgs[args.test_index]
    rec = reconstruct_measurement(args.run, y)
    n = 3 if reference is not None else 2
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 3.2))
    ax[0].imshow(y, cmap="gray"); ax[0].set_title("measurement")
    ax[1].imshow(rec, cmap="gray", vmin=0, vmax=1); ax[1].set_title(f"{args.run} reconstruction")
    if reference is not None:
        ax[2].imshow(reference, cmap="gray", vmin=0, vmax=1); ax[2].set_title("reference")
        print(f"MSE vs reference: {float(np.mean((rec - reference) ** 2)):.4f}")
    for a in ax:
        a.axis("off")
    out = resolve_path(args.out)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    np.save(out.with_suffix(".npy"), rec)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
