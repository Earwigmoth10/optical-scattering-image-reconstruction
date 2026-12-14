"""Figure helpers (matplotlib, non-interactive backend)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..utils.file_utils import ensure_dir, resolve_path  # noqa: E402


def _save(fig, path: str | Path) -> Path:
    p = resolve_path(path)
    ensure_dir(p.parent)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_training_curves(history_csv: str | Path, out: str | Path, title: str = "") -> Path:
    """Loss curves (train vs validation), validation PSNR and learning rate."""
    h = pd.read_csv(resolve_path(history_csv))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Training vs validation loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(h.epoch, h.val_psnr, color="C2"); ax[1].set(xlabel="epoch", ylabel="PSNR (dB)", title="Validation PSNR"); ax[1].grid(alpha=.3)
    ax[2].plot(h.epoch, h.lr, color="C3"); ax[2].set(xlabel="epoch", ylabel="learning rate", title="Learning-rate schedule"); ax[2].grid(alpha=.3)
    fig.suptitle(title)
    return _save(fig, out)


def show_row(axes, images: Sequence[np.ndarray], titles: Sequence[str], cmap: str = "gray", vmin=0.0, vmax=1.0) -> None:
    for a, im, t in zip(axes, images, titles):
        a.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(t, fontsize=8)
        a.axis("off")


def plot_reconstruction_grid(rows: List[Dict[str, np.ndarray]], method_names: Sequence[str], out: str | Path,
                             row_labels: Optional[Sequence[str]] = None, with_diff: bool = True) -> Path:
    """Each row dict has ``reference``, ``measurement`` and one entry per method name. Optionally a
    second block of |difference| maps (reference vs. method)."""
    n_cols = 2 + len(method_names)
    n_blocks = 2 if with_diff else 1
    fig, axes = plt.subplots(len(rows) * n_blocks, n_cols, figsize=(1.6 * n_cols, 1.7 * len(rows) * n_blocks), squeeze=False)
    for r, row in enumerate(rows):
        a = axes[r * n_blocks]
        show_row(a, [row["reference"], row["measurement"]] + [row[m] for m in method_names],
                 (["Reference", "Measurement"] if r == 0 else ["", ""]) + (list(method_names) if r == 0 else [""] * len(method_names)),
                 vmax=1.0)
        a[1].images[0].set_clim(0, max(float(np.percentile(row["measurement"], 99)), 1e-6))
        if row_labels:
            a[0].text(-0.08, 0.5, row_labels[r], transform=a[0].transAxes, rotation=90, va="center", ha="right", fontsize=7)
        if with_diff:
            d = axes[r * n_blocks + 1]
            d[0].axis("off"); d[1].axis("off")
            for k, m in enumerate(method_names):
                d[2 + k].imshow(np.abs(row[m] - row["reference"]), cmap="magma", vmin=0, vmax=0.6)
                d[2 + k].axis("off")
                if r == 0:
                    d[2 + k].set_title(f"|error| {m}", fontsize=7)
    return _save(fig, out)


def plot_metric_vs_condition(df: pd.DataFrame, x: str, y: str, hue: str, out: str | Path, xlabel: str = "", ylabel: str = "",
                             title: str = "", err: Optional[tuple] = None, vlines: Sequence[float] = ()) -> Path:
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for name, g in df.groupby(hue, sort=False):
        g = g.sort_values(x)
        ax.plot(g[x], g[y], marker="o", label=name)
        if err and err[0] in g and err[1] in g:
            ax.fill_between(g[x], g[err[0]], g[err[1]], alpha=0.15)
    for v in vlines:
        ax.axvline(v, color="gray", ls=":", lw=0.8)
    ax.set(xlabel=xlabel or x, ylabel=ylabel or y, title=title); ax.grid(alpha=.3); ax.legend(fontsize=8)
    return _save(fig, out)
