"""High-level training entry point used by ``scripts/train.py`` and ``scripts/run_experiments.py``."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

from ..data.dataset import build_datasets
from ..losses.reconstruction_losses import CombinedLoss
from ..models.model_utils import build_model, count_parameters, model_summary
from ..utils.device import describe_environment, get_device
from ..utils.file_utils import save_json
from ..utils.reproducibility import seed_everything
from .trainer import Trainer


def run_training(cfg: Dict[str, Any], max_seconds: Optional[float] = None) -> Dict[str, Any]:
    """Train (or resume) the model described by ``cfg``. Returns the run summary."""
    tcfg = cfg["training"]
    seed_everything(int(tcfg["seed"]))
    device = get_device(tcfg.get("device", "auto"))
    n_train = cfg.get("run", {}).get("n_train")
    data = build_datasets(cfg, n_train=n_train)
    gen = torch.Generator().manual_seed(int(tcfg["seed"]))
    train_loader = DataLoader(data["train"], batch_size=int(tcfg["batch_size"]), shuffle=True, generator=gen,
                              num_workers=int(tcfg.get("num_workers", 0)), drop_last=False)
    val_loader = DataLoader(data["val"], batch_size=int(tcfg["batch_size"]) * 2, shuffle=False)
    mcfg = cfg["model"]
    model = build_model(mcfg["name"], mcfg.get("params", {}))
    lcfg = cfg["loss"]
    loss_fn = CombinedLoss(lcfg.get("mse", 1.0), lcfg.get("mae", 0.0), lcfg.get("ssim", 0.0), lcfg.get("phys", 0.0),
                           measurement_scale=data["normalizer"].scale)
    run_name = cfg["run"]["name"]
    meta = {"model": mcfg, "loss": lcfg, "training": tcfg, "n_train": len(data["train"]),
            "normalizer_scale": data["normalizer"].scale, "params": count_parameters(model)}
    trainer = Trainer(model, loss_fn, tcfg, device, run_name, bank=data["bank"], extra_meta=meta)
    print(model_summary(model, (1, 1, cfg["dataset"]["image_size"], cfg["dataset"]["image_size"])))
    summary = trainer.fit(train_loader, val_loader, max_seconds=max_seconds)
    summary.update({"parameters": meta["params"], "n_train": meta["n_train"], "environment": describe_environment()})
    save_json(summary, trainer.log_dir / "summary.json")
    if summary["status"] == "completed":
        from ..evaluation.visualization import plot_training_curves
        plot_training_curves(trainer.log_dir / "history.csv", trainer.log_dir / "training_curves.png", title=run_name)
    return summary
