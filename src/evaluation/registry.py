"""Registry of all experimental runs (name -> config file + overrides).

Every run shares the same data, splits, optimiser and epoch budget unless stated, so differences
between runs are attributable to the single factor being varied.
"""
from __future__ import annotations

from typing import Dict, List

# (config file, overrides, group)
RUNS: Dict[str, dict] = {
    # --- Experiment 1 baselines + proposed model (all trained with MSE + 0.2*(1-SSIM)) ---------------
    "cnn": {"config": "configs/cnn.yaml", "overrides": [], "group": "main"},
    "unet": {"config": "configs/unet.yaml", "overrides": [], "group": "main"},
    "proposed": {"config": "configs/proposed_model.yaml", "overrides": [], "group": "main"},
    # --- Experiment 5: ablations of the proposed model --------------------------------------------
    "abl_loss_mse": {"config": "configs/proposed_model.yaml", "overrides": ["loss.ssim=0.0"], "group": "ablation"},
    "abl_loss_phys": {"config": "configs/proposed_model.yaml", "overrides": ["loss.phys=0.05"], "group": "ablation"},
    "abl_no_residual": {"config": "configs/proposed_model.yaml", "overrides": ["model.params.residual=false"], "group": "ablation"},
    "abl_no_multiscale": {"config": "configs/proposed_model.yaml", "overrides": ["model.params.multiscale=false"], "group": "ablation"},
    "abl_no_attention": {"config": "configs/proposed_model.yaml", "overrides": ["model.params.attention=false"], "group": "ablation"},
    "abl_plain": {"config": "configs/proposed_model.yaml",
                  "overrides": ["model.params.residual=false", "model.params.multiscale=false", "model.params.attention=false"],
                  "group": "ablation"},
    # --- Experiment 6: amount of training data (proposed model) ------------------------------------
    "data_500": {"config": "configs/proposed_model.yaml", "overrides": [], "n_train": 500, "group": "data"},
    "data_1000": {"config": "configs/proposed_model.yaml", "overrides": [], "n_train": 1000, "group": "data"},
    "data_2000": {"config": "configs/proposed_model.yaml", "overrides": [], "n_train": 2000, "group": "data"},
}

ABLATION_LABELS = {
    "proposed": "Full model", "abl_loss_mse": "MSE loss only", "abl_loss_phys": "+ physics consistency loss",
    "abl_no_residual": "- residual blocks", "abl_no_multiscale": "- multi-scale stem",
    "abl_no_attention": "- attention gates", "abl_plain": "- all three (plain U-Net-like)",
}
DATA_RUNS: List[str] = ["data_500", "data_1000", "data_2000", "proposed"]
DATA_SIZES = {"data_500": 500, "data_1000": 1000, "data_2000": 2000, "proposed": 4000}
