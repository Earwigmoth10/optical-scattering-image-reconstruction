"""Evaluation of all reconstruction methods under identical simulated conditions.

Results are cached in ``results/metrics/all_results.csv`` (one row per method x condition), so
the evaluation can be interrupted and resumed. ``run_all_evaluations`` then derives the table of
each experiment (1-6) and the figures.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..data.dataset import build_datasets
from ..models.model_utils import build_model
from ..models.phase_retrieval import phase_retrieval
from ..training.checkpoints import load_checkpoint
from ..utils.config import load_config
from ..utils.file_utils import ensure_dir, resolve_path, save_json
from .metrics import bootstrap_ci, compute_metrics
from .registry import ABLATION_LABELS, DATA_RUNS, DATA_SIZES, RUNS
from .robustness import make_condition

RESULTS_CSV = "results/metrics/all_results.csv"
MAIN_METHODS = ["raw", "phase_retrieval", "cnn", "unet", "proposed"]


def load_cfg() -> dict:
    return load_config("configs/proposed_model.yaml")


def load_trained_model(run: str, which: str = "best", device="cpu"):
    """Rebuild a model from its checkpoint; returns ``(model, normaliser_scale)``."""
    ck = load_checkpoint(f"checkpoints/{run}/{which}.pt", map_location=device)
    meta = ck["config"]
    model = build_model(meta["model"]["name"], meta["model"].get("params", {}))
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval(), float(meta["normalizer_scale"])


@torch.no_grad()
def predict(model: torch.nn.Module, y: torch.Tensor, scale: float, batch: int = 250) -> torch.Tensor:
    return torch.cat([model(y[i:i + batch] / scale) for i in range(0, len(y), batch)])


def fit_raw_baseline(data: dict) -> Callable[[torch.Tensor], torch.Tensor]:
    """Trivial reference: ``x_hat = clip(a * y_norm + b)`` with (a, b) least-squares fitted on training pairs."""
    tr = data["train"]
    yv, xv = tr.measurements.flatten(), tr.images.flatten()
    a = ((yv - yv.mean()) * (xv - xv.mean())).mean() / yv.var(unbiased=False)
    b = xv.mean() - a * yv.mean()
    scale = data["normalizer"].scale
    return lambda y: (a * (y / scale) + b).clamp(0, 1)


def _row(method: str, cond: dict, per: Dict[str, torch.Tensor]) -> dict:
    row = {"method": method, **cond, "n": len(per["psnr"])}
    for k, v in per.items():
        lo, hi = bootstrap_ci(v.numpy())
        row.update({f"{k}_mean": float(v.mean()), f"{k}_std": float(v.std(unbiased=False)), f"{k}_ci_lo": lo, f"{k}_ci_hi": hi})
    return row


def evaluate_methods(methods: List[str], conditions: List[dict], cfg: dict, data: dict, budget: Optional[float] = None) -> bool:
    """Evaluate ``methods`` on ``conditions``; skip cached pairs. Returns True when nothing is left."""
    csv = resolve_path(RESULTS_CSV)
    ensure_dir(csv.parent)
    done = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["method", "diffusers", "alpha", "noise"])
    done_keys = set(zip(done.method, done.diffusers, done.alpha.round(3), done.noise))
    imgs = data["splits"]["test"]["images"]
    x_ref = torch.from_numpy(imgs).unsqueeze(1)
    raw_fn = fit_raw_baseline(data)
    models: Dict[str, tuple] = {}
    t0 = time.time()
    new_rows: List[dict] = []
    complete = True
    for cond in conditions:
        key_c = (cond["diffusers"], round(cond["alpha"], 3), cond["noise"])
        todo = [m for m in methods if (m, *key_c) not in done_keys]
        if not todo:
            continue
        arrays, otf = make_condition(cfg, imgs, cond["diffusers"], cond["alpha"], cond["noise"])
        y = torch.from_numpy(arrays["measurements"]).unsqueeze(1)
        for m in todo:
            if budget is not None and time.time() - t0 > budget:
                complete = False
                break
            if m == "raw":
                pred = raw_fn(y)
            elif m == "phase_retrieval":
                pred = phase_retrieval(y, otf)
            else:
                if m not in models:
                    models[m] = load_trained_model(m)
                pred = predict(*models[m][:1], y, models[m][1])
            new_rows.append(_row(m, cond, compute_metrics(pred, x_ref)))
        if not complete:
            break
    if new_rows:
        out = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
        out.to_csv(csv, index=False)
    return complete


def indist_condition() -> dict:
    return {"diffusers": "seen", "alpha": 0.5, "noise": "medium"}


def grid_conditions(cfg: dict, noise_levels=("clean", "low", "medium", "high")) -> List[dict]:
    s = cfg["scattering"]
    conds = [{"diffusers": d, "alpha": float(a), "noise": s["noise_train"]} for d in ("seen", "unseen") for a in s["eval_alphas"]]
    conds += [{"diffusers": d, "alpha": 0.5, "noise": n} for d in ("seen", "unseen") for n in noise_levels if n != s["noise_train"]]
    return conds


def run_all_evaluations(names: Optional[List[str]] = None, budget: Optional[float] = None) -> bool:
    """Evaluate every run in the registry (plus baselines) on the condition grid, then build tables/figures."""
    cfg = load_cfg()
    data = build_datasets(cfg)
    runs = [r for r in (names or list(RUNS)) if (resolve_path(f"checkpoints/{r}/best.pt")).exists()]
    methods = ["raw", "phase_retrieval"] + runs
    ok = evaluate_methods(methods, grid_conditions(cfg), cfg, data, budget)
    if not ok:
        print("Evaluation incomplete (time budget); re-run to continue.")
        return False
    make_experiment_tables(cfg)
    return True


def _load() -> pd.DataFrame:
    return pd.read_csv(resolve_path(RESULTS_CSV))


def _fmt(df: pd.DataFrame, cols=("psnr", "ssim", "mse", "mae")) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out.apply(lambda r: f"{r[c + '_mean']:.3f} [{r[c + '_ci_lo']:.3f}, {r[c + '_ci_hi']:.3f}]", axis=1)
    return out


def make_experiment_tables(cfg: dict) -> None:
    """Write CSV + markdown tables for experiments 1-6 and the corresponding figures."""
    from .visualization import plot_metric_vs_condition
    df = _load()
    ev = df[(df.noise == cfg["scattering"]["noise_train"])]
    out_dir = ensure_dir("results/metrics")
    fig_dir = ensure_dir("results/figures")
    label = {m: m for m in MAIN_METHODS}
    abl_label = {**ABLATION_LABELS, "unet": "U-Net (reference)"}
    train_alphas = cfg["scattering"]["train_alphas"]

    def save(name: str, table: pd.DataFrame) -> None:
        table.to_csv(out_dir / f"{name}.csv", index=False)
        cols = [c for c in table.columns if not c.endswith(("_std", "_ci_lo", "_ci_hi", "_mean")) or c in ("n",)]
        (out_dir / f"{name}.md").write_text(table[cols].to_markdown(index=False))

    # Exp 1: baseline comparison at alpha=0.5 (a training strength), seen vs unseen media, training noise level
    e1 = ev[(ev.alpha == 0.5) & ev.method.isin(MAIN_METHODS)].copy()
    save("exp1_baseline_comparison", _fmt(e1)[["method", "diffusers", "alpha", "noise", "n", "psnr", "ssim", "mse", "mae"]]
         .assign(method=lambda d: d.method.map(label)))
    # Exp 2: scattering strength (unseen media)
    e2 = ev[(ev.diffusers == "unseen") & ev.method.isin(MAIN_METHODS)]
    save("exp2_scattering_strength", _fmt(e2)[["method", "diffusers", "alpha", "n", "psnr", "ssim", "mse", "mae"]].sort_values(["method", "alpha"]))
    plot_metric_vs_condition(e2, "alpha", "psnr_mean", "method", fig_dir / "exp2_psnr_vs_scattering_strength.png",
                             "scattering strength alpha (scattered-energy fraction)", "PSNR (dB)",
                             "Reconstruction vs scattering strength (unseen media)", ("psnr_ci_lo", "psnr_ci_hi"), train_alphas)
    plot_metric_vs_condition(e2, "alpha", "ssim_mean", "method", fig_dir / "exp2_ssim_vs_scattering_strength.png",
                             "scattering strength alpha", "SSIM", "SSIM vs scattering strength (unseen media)",
                             ("ssim_ci_lo", "ssim_ci_hi"), train_alphas)
    # Exp 3: noise robustness at alpha=0.5 (models trained at 'medium' noise only)
    nz = {"clean": 0, "low": 1, "medium": 2, "high": 3}
    e3 = df[(df.alpha == 0.5) & (df.diffusers == "unseen") & df.method.isin(MAIN_METHODS)].copy()
    e3["noise_rank"] = e3.noise.map(nz)
    save("exp3_noise_robustness", _fmt(e3)[["method", "diffusers", "noise", "n", "psnr", "ssim", "mse", "mae"]].assign(_r=e3.noise_rank.values).sort_values(["method", "_r"]).drop(columns="_r"))
    plot_metric_vs_condition(e3, "noise_rank", "psnr_mean", "method", fig_dir / "exp3_psnr_vs_noise.png", "noise level (0 clean, 1 low, 2 medium [train], 3 high)",
                             "PSNR (dB)", "Noise robustness (unseen media, alpha=0.5)", ("psnr_ci_lo", "psnr_ci_hi"))
    # Exp 4: generalisation matrix (seen/unseen media x seen/unseen strength), mean over alphas in group
    g = ev[ev.method.isin(MAIN_METHODS)].copy()
    g["strength_group"] = g.alpha.apply(lambda a: "seen strengths" if a in train_alphas else "unseen strengths")
    e4 = g.groupby(["method", "diffusers", "strength_group"])[["psnr_mean", "ssim_mean"]].mean().reset_index()
    e4.to_csv(out_dir / "exp4_generalization.csv", index=False)
    (out_dir / "exp4_generalization.md").write_text(e4.round(3).to_markdown(index=False))
    # Exp 5: ablation (unseen media, alpha 0.5 and 0.9)
    abl = ["proposed"] + [r for r in RUNS if RUNS[r]["group"] == "ablation"] + ["unet"]
    e5 = ev[ev.method.isin(abl) & ev.alpha.isin([0.5, 0.9])].copy()
    save("exp5_ablation", _fmt(e5)[["method", "diffusers", "alpha", "n", "psnr", "ssim", "mse", "mae"]].assign(method=lambda d: d.method.map(abl_label)).sort_values(["diffusers", "alpha"]))
    # Exp 6: data availability (unseen media, alpha 0.5)
    e6 = ev[ev.method.isin(DATA_RUNS) & (ev.alpha == 0.5)].copy()
    e6["n_train"] = e6.method.map(DATA_SIZES)
    save("exp6_data_availability", _fmt(e6)[["method", "diffusers", "n_train", "psnr", "ssim", "mse", "mae"]].assign(n_train=e6.n_train.values).sort_values(["diffusers", "n_train"]))
    if len(e6):
        plot_metric_vs_condition(e6, "n_train", "psnr_mean", "diffusers", fig_dir / "exp6_psnr_vs_training_size.png", "training images", "PSNR (dB)",
                                 "Effect of training-set size (proposed model, alpha=0.5)", ("psnr_ci_lo", "psnr_ci_hi"))
    save_json({"note": "bootstrap CIs are over test images only; single training seed per model"}, out_dir / "README.json")
