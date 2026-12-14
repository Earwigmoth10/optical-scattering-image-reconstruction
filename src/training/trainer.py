"""Training loop with validation, scheduling, early stopping, checkpointing and resume."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..evaluation.metrics import psnr_per_sample
from ..losses.reconstruction_losses import CombinedLoss
from ..scattering.operators import DiffuserBank
from ..utils.file_utils import ensure_dir, resolve_path, save_json
from .checkpoints import load_checkpoint, save_checkpoint
from .logging_utils import get_logger, write_history_csv


class Trainer:
    """Trains ``model`` on (measurement, image) pairs.

    The state of an interrupted run (``last.pt``) is restored automatically when ``resume=True``;
    ``fit(max_seconds=...)`` stops cleanly after the epoch in which the time budget is exceeded and
    returns ``status='paused'`` so the same command can be re-issued to continue.
    """

    def __init__(self, model: nn.Module, loss_fn: CombinedLoss, train_cfg: Dict[str, Any], device: torch.device,
                 run_name: str, bank: Optional[DiffuserBank] = None, ckpt_root: str = "checkpoints",
                 log_root: str = "results/training", extra_meta: Optional[Dict[str, Any]] = None) -> None:
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.cfg, self.device, self.bank = train_cfg, device, bank
        self.ckpt_dir = ensure_dir(Path(ckpt_root) / run_name)
        self.log_dir = ensure_dir(Path(log_root) / run_name)
        self.extra_meta = extra_meta or {}
        self.logger = get_logger()
        self.run_name = run_name
        self.optimizer = self._make_optimizer()
        self.scheduler = self._make_scheduler()
        self.history: List[Dict[str, float]] = []
        self.best_val = float("inf")
        self.best_epoch = 0
        self.epochs_done = 0
        self.bad_epochs = 0
        self.elapsed_total = 0.0
        self.status = "new"

    # ---- construction -------------------------------------------------------------------
    def _make_optimizer(self) -> torch.optim.Optimizer:
        name = self.cfg.get("optimizer", "adam").lower()
        lr, wd = float(self.cfg["lr"]), float(self.cfg.get("weight_decay", 0.0))
        params = self.model.parameters()
        if name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=wd)
        if name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        if name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
        raise ValueError(f"Unknown optimizer: {name}")

    def _make_scheduler(self):
        name = self.cfg.get("scheduler", "cosine").lower()
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=int(self.cfg["epochs"]), eta_min=float(self.cfg["lr"]) * 0.02)
        if name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.5, patience=3)
        if name == "none":
            return None
        raise ValueError(f"Unknown scheduler: {name}")

    # ---- resume -------------------------------------------------------------------------
    def resume_if_possible(self) -> bool:
        last = self.ckpt_dir / "last.pt"
        if not last.exists():
            return False
        ck = load_checkpoint(last, self.model, self.optimizer, self.scheduler, map_location=self.device)
        self.history = ck["history"]
        self.best_val, self.best_epoch = ck["best_val"], ck["best_epoch"]
        self.epochs_done, self.bad_epochs = ck["epoch"], ck["bad_epochs"]
        self.elapsed_total = ck.get("elapsed_total", 0.0)
        self.status = ck.get("status", "paused")
        self.logger.info(f"[{self.run_name}] resumed from epoch {self.epochs_done} (status={self.status})")
        return True

    def _state(self) -> Dict[str, Any]:
        return {"history": self.history, "best_val": self.best_val, "best_epoch": self.best_epoch,
                "epoch": self.epochs_done, "bad_epochs": self.bad_epochs, "elapsed_total": self.elapsed_total,
                "status": self.status, "config": self.extra_meta}

    # ---- one epoch ----------------------------------------------------------------------
    def _otf(self, batch: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        if self.loss_fn.phys is None:
            return None
        if self.bank is None:
            raise ValueError("measurement-consistency loss needs the DiffuserBank")
        return self.bank.otf(batch["diffuser_idx"], batch["alpha"]).to(self.device)

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.model.train(train)
        sums: Dict[str, float] = {}
        n = 0
        clip = float(self.cfg.get("grad_clip", 0.0))
        with torch.set_grad_enabled(train):
            for batch in loader:
                y = batch["measurement"].to(self.device)
                x = batch["image"].to(self.device)
                pred = self.model(y)
                if train:
                    total, comps = self.loss_fn(pred, x, y, self._otf(batch))
                else:  # validation criterion: pixel/structure terms only, comparable across runs of one config
                    total, comps = self.loss_fn.reconstruction_part(pred, x)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite loss ({float(total)}) in run '{self.run_name}'. "
                                             "Lower the learning rate or check the data.")
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    total.backward()
                    if clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    self.optimizer.step()
                b = x.shape[0]
                n += b
                sums["loss"] = sums.get("loss", 0.0) + float(total.detach()) * b
                for k, v in comps.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach()) * b
                if not train:
                    sums["psnr"] = sums.get("psnr", 0.0) + float(psnr_per_sample(pred.clamp(0, 1), x).sum())
        return {k: v / n for k, v in sums.items()}

    # ---- main loop ----------------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, max_seconds: Optional[float] = None) -> Dict[str, Any]:
        epochs = int(self.cfg["epochs"])
        patience = int(self.cfg.get("early_stopping_patience", 0))
        if self.cfg.get("resume", True):
            self.resume_if_possible()
        if self.status == "completed":
            self.logger.info(f"[{self.run_name}] already completed; nothing to do")
            return self.summary()
        t_call = time.time()
        try:
            while self.epochs_done < epochs:
                t0 = time.time()
                tr = self._run_epoch(train_loader, True)
                va = self._run_epoch(val_loader, False)
                lr = self.optimizer.param_groups[0]["lr"]
                if self.scheduler is not None:
                    self.scheduler.step(va["loss"]) if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else self.scheduler.step()
                self.epochs_done += 1
                dt = time.time() - t0
                self.elapsed_total += dt
                self.history.append({"epoch": self.epochs_done, "train_loss": tr["loss"], "val_loss": va["loss"],
                                     "val_psnr": va["psnr"], "lr": lr, "epoch_seconds": dt,
                                     **{f"train_{k}": v for k, v in tr.items() if k != "loss"}})
                improved = va["loss"] < self.best_val - 1e-6
                if improved:
                    self.best_val, self.best_epoch, self.bad_epochs = va["loss"], self.epochs_done, 0
                    save_checkpoint(self.ckpt_dir / "best.pt", self.model, self._state())
                else:
                    self.bad_epochs += 1
                self.logger.info(f"[{self.run_name}] ep {self.epochs_done:3d}/{epochs} train {tr['loss']:.4f} val {va['loss']:.4f} "
                                 f"psnr {va['psnr']:.2f} lr {lr:.2e} {dt:.1f}s{' *' if improved else ''}")
                save_checkpoint(self.ckpt_dir / "last.pt", self.model, {**self._state(), "status": "paused"}, self.optimizer, self.scheduler)
                if patience and self.bad_epochs >= patience:
                    self.logger.info(f"[{self.run_name}] early stopping (no improvement for {patience} epochs)")
                    self.status = "completed"
                    break
                if max_seconds is not None and time.time() - t_call > max_seconds and self.epochs_done < epochs:
                    self.status = "paused"
                    break
            else:
                self.status = "completed"
        except KeyboardInterrupt:
            self.status = "paused"
            self.logger.info(f"[{self.run_name}] interrupted; saving state")
            save_checkpoint(self.ckpt_dir / "last.pt", self.model, self._state(), self.optimizer, self.scheduler)
            raise
        save_checkpoint(self.ckpt_dir / "last.pt", self.model, self._state(), self.optimizer, self.scheduler)
        write_history_csv(self.history, self.log_dir / "history.csv")
        summary = self.summary()
        save_json(summary, self.log_dir / "summary.json")
        return summary

    def summary(self) -> Dict[str, Any]:
        return {"run_name": self.run_name, "status": self.status, "epochs_done": self.epochs_done,
                "best_epoch": self.best_epoch, "best_val_loss": self.best_val,
                "train_seconds_total": self.elapsed_total,
                "final_val_psnr": self.history[-1]["val_psnr"] if self.history else None}
