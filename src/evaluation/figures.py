"""Data-exploration and reconstruction-comparison figures (all generated from real simulated data)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ..data.dataset import build_datasets  # noqa: E402
from ..models.phase_retrieval import phase_retrieval  # noqa: E402
from ..scattering.speckle_simulation import intensity_histogram, pearson_correlation, point_source_speckle, speckle_contrast  # noqa: E402
from .evaluate import fit_raw_baseline, load_cfg, load_trained_model, predict  # noqa: E402
from .robustness import make_condition  # noqa: E402
from .visualization import _save, plot_reconstruction_grid  # noqa: E402

FIG = "results/figures"


def exploration_figures(cfg=None, data=None) -> dict:
    cfg = cfg or load_cfg()
    data = data or build_datasets(cfg)
    imgs = data["splits"]["test"]["images"][:8]
    out = {}
    # 1+2: originals and measurements (seen media, alpha=0.5, medium noise)
    arr, otf = make_condition(cfg, imgs, "seen", 0.5, "medium")
    fig, ax = plt.subplots(2, 8, figsize=(12, 3.4))
    for i in range(8):
        ax[0, i].imshow(imgs[i], cmap="gray", vmin=0, vmax=1); ax[1, i].imshow(arr["measurements"][i], cmap="gray")
        ax[0, i].axis("off"); ax[1, i].axis("off")
    ax[0, 0].set_title("original", fontsize=8, loc="left"); ax[1, 0].set_title("measurement |Hx|²+n (α=0.5)", fontsize=8, loc="left")
    out["samples"] = _save(fig, f"{FIG}/01_original_vs_measurement.png")
    # 3/6: scattering-strength comparison (one image, several alpha, same medium)
    alphas = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    fig, ax = plt.subplots(2, len(alphas), figsize=(1.7 * len(alphas), 3.6))
    for j, a in enumerate(alphas):
        ar, _ = make_condition(cfg, imgs[:1], "seen", a, "clean")
        ax[0, j].imshow(ar["measurements"][0], cmap="gray"); ax[0, j].set_title(f"α={a}", fontsize=8); ax[0, j].axis("off")
        r = float(pearson_correlation(torch.from_numpy(ar["measurements"]), torch.from_numpy(imgs[:1]))[0])
        ax[1, j].text(0.5, 0.5, f"corr with\noriginal:\n{r:.2f}", ha="center", va="center", fontsize=8); ax[1, j].axis("off")
    out["alpha"] = _save(fig, f"{FIG}/02_scattering_strength_comparison.png")
    # 4: intensity distribution
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    bank_otf = make_condition(cfg, imgs, "seen", 1.0, "clean")[1]
    psf = point_source_speckle(bank_otf[:1])[0]
    h, c = intensity_histogram(psf.reshape(1, -1) if False else psf)
    ax[0].bar(c, h, width=c[1] - c[0], alpha=.6, label="simulated PSF speckle"); ax[0].plot(c, np.exp(-c), "k--", label="exp(-I) (theory)")
    ax[0].set(xlabel="I / <I>", ylabel="density", title=f"Point-source speckle (α=1), contrast {float(speckle_contrast(psf)):.2f}"); ax[0].legend(fontsize=8)
    for a in (0.1, 0.5, 1.0):
        ar, _ = make_condition(cfg, data["splits"]["test"]["images"], "seen", a, "clean")
        hh, cc = intensity_histogram(torch.from_numpy(ar["measurements"]), bins=50, max_norm=8)
        ax[1].semilogy(cc, hh, label=f"α={a}")
    ax[1].set(xlabel="I / <I>", ylabel="density (log)", title="Measured intensity distribution (test set)"); ax[1].legend(fontsize=8)
    out["hist"] = _save(fig, f"{FIG}/03_intensity_distribution.png")
    # 5: noise levels
    levels = ["clean", "low", "medium", "high"]
    fig, ax = plt.subplots(1, 4, figsize=(8, 2.4))
    for j, n in enumerate(levels):
        ar, _ = make_condition(cfg, imgs[:1], "seen", 0.5, n)
        ax[j].imshow(ar["measurements"][0], cmap="gray", vmin=0, vmax=1.0); ax[j].set_title(n, fontsize=8); ax[j].axis("off")
    out["noise"] = _save(fig, f"{FIG}/04_noise_levels.png")
    # 6: different media at same alpha
    fig, ax = plt.subplots(1, 5, figsize=(9, 2.2))
    ax[0].imshow(imgs[0], cmap="gray"); ax[0].set_title("original", fontsize=8); ax[0].axis("off")
    for k in range(4):
        ar, _ = make_condition(cfg, imgs[:1], "seen", 0.7, "clean")
        break
    from ..data.dataset import make_train_bank
    from ..scattering.forward_model import clean_measurement
    bank = make_train_bank(cfg)
    x = torch.from_numpy(imgs[:1]).unsqueeze(1)
    for k in range(4):
        y = clean_measurement(x, bank.otf(k, 0.7))[0, 0]
        ax[k + 1].imshow(y, cmap="gray"); ax[k + 1].set_title(f"medium #{k}", fontsize=8); ax[k + 1].axis("off")
    out["media"] = _save(fig, f"{FIG}/05_different_media_same_strength.png")
    return out


def reconstruction_figures(runs=("cnn", "unet", "proposed"), cfg=None, data=None) -> dict:
    cfg = cfg or load_cfg()
    data = data or build_datasets(cfg)
    imgs = data["splits"]["test"]["images"]
    idx = [0, 1, 2, 3]
    raw_fn = fit_raw_baseline(data)
    models = {r: load_trained_model(r) for r in runs}
    out = {}
    for tag, (dif, a) in {"seen_a0.3": ("seen", 0.3), "unseen_a0.5": ("unseen", 0.5), "unseen_a0.9": ("unseen", 0.9)}.items():
        arr, otf = make_condition(cfg, imgs, dif, a, "medium")
        y = torch.from_numpy(arr["measurements"])[idx].unsqueeze(1)
        preds = {"Raw (linear fit)": raw_fn(y), "Phase retrieval (known H)": phase_retrieval(y, otf[idx])}
        preds.update({r: predict(m, y, s) for r, (m, s) in models.items()})
        rows = [{"reference": imgs[i], "measurement": arr["measurements"][i], **{k: v[j, 0].numpy() for k, v in preds.items()}} for j, i in enumerate(idx)]
        out[tag] = plot_reconstruction_grid(rows, list(preds), f"results/reconstructions/comparison_{tag}.png")
    # strength sweep for one image (unseen media)
    cols = []
    for a in cfg["scattering"]["eval_alphas"]:
        arr, otf = make_condition(cfg, imgs, "unseen", a, "medium")
        y = torch.from_numpy(arr["measurements"])[:1].unsqueeze(1)
        cols.append({"reference": imgs[0], "measurement": arr["measurements"][0], "PR": phase_retrieval(y, otf[:1])[0, 0].numpy(),
                     **{r: predict(m, y, s)[0, 0].numpy() for r, (m, s) in models.items()}})
    fig, ax = plt.subplots(len(cols[0]) - 1, len(cols), figsize=(1.5 * len(cols), 1.5 * (len(cols[0]) - 1)))
    names = [k for k in cols[0] if k != "reference"]
    for j, c in enumerate(cols):
        for i, k in enumerate(names):
            ax[i, j].imshow(c[k], cmap="gray", vmin=0 if k != "measurement" else None, vmax=1 if k != "measurement" else float(np.percentile(c[k], 99)))
            ax[i, j].axis("off")
            if j == 0:
                ax[i, j].text(-0.1, 0.5, k, transform=ax[i, j].transAxes, ha="right", va="center", fontsize=7)
            if i == 0:
                ax[i, j].set_title(f"α={cfg['scattering']['eval_alphas'][j]}", fontsize=8)
    out["sweep"] = _save(fig, "results/reconstructions/strength_sweep_unseen_media.png")
    return out
