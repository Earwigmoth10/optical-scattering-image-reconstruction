# data/

Nothing in this folder is committed except this file. Everything is regenerated:

| Folder | Created by | Content |
|---|---|---|
| `raw/fashion_mnist/` | `python scripts/prepare_dataset.py` | Fashion-MNIST archives from github.com/zalandoresearch/fashion-mnist (MIT licence, Xiao et al. 2017), SHA-256 verified |
| `processed/` | same | 70,000 images resized to 32x32, 8-bit `.npz` (~41 MB) |
| `simulated/` | `python scripts/generate_scattering_data.py` (or the first training run) | simulated train/val/test measurements and a JSON with the generating configuration (~41 MB) |

All measurements are **simulated** with the forward model in `research/mathematical_model.md`. No real scattering measurements are included.
