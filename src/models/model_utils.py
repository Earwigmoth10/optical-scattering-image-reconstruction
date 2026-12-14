"""Shared building blocks and helpers for all reconstruction networks."""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def _groups(channels: int, max_groups: int = 4) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def conv_norm_act(c_in: int, c_out: int, kernel: int = 3, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    """Conv -> GroupNorm -> GELU. GroupNorm is batch-size independent (works for small batches)."""
    pad = dilation * (kernel - 1) // 2
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride, pad, dilation=dilation, bias=False),
        nn.GroupNorm(_groups(c_out), c_out),
        nn.GELU(),
    )


class DoubleConv(nn.Module):
    """Two Conv-GN-GELU layers (the classic U-Net block)."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(conv_norm_act(c_in, c_out), conv_norm_act(c_out, c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class ResBlock(nn.Module):
    """Residual block: ``x + F(x)`` (1x1 projection on the skip when channel counts differ)."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1 = conv_norm_act(c_in, c_out)
        self.conv2 = nn.Sequential(nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(_groups(c_out), c_out))
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class AttentionGate(nn.Module):
    """Additive attention gate on a skip connection (Oktay et al., 2018).

    The decoder feature ``g`` (same spatial size as the skip ``x``) produces a spatial gate in
    [0, 1] that suppresses skip activations not supported by the coarser context.
    """

    def __init__(self, c_skip: int, c_gate: int, c_inter: int | None = None) -> None:
        super().__init__()
        c_inter = c_inter or max(c_skip // 2, 1)
        self.theta_x = nn.Conv2d(c_skip, c_inter, 1, bias=False)
        self.phi_g = nn.Conv2d(c_gate, c_inter, 1)
        self.psi = nn.Sequential(nn.GELU(), nn.Conv2d(c_inter, 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x * self.psi(self.theta_x(x) + self.phi_g(g))


def init_weights(module: nn.Module) -> None:
    """Kaiming initialisation for convs; identity-like init for norm layers."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GroupNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_summary(model: nn.Module, input_shape=(1, 1, 32, 32)) -> str:
    """Compact text summary: per-top-level-module parameter counts and output shape."""
    lines = [f"{model.__class__.__name__}: {count_parameters(model):,} trainable parameters"]
    for name, child in model.named_children():
        lines.append(f"  {name:<14s} {count_parameters(child):>10,}")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dev = next(model.parameters()).device
        out = model(torch.zeros(*input_shape, device=dev))
    model.train(was_training)
    lines.append(f"  input {tuple(input_shape)} -> output {tuple(out.shape)}")
    return "\n".join(lines)


def build_model(name: str, params: Dict[str, Any] | None = None) -> nn.Module:
    """Instantiate a registered model by name (``cnn``, ``unet``, ``proposed``) and initialise it."""
    from .cnn import BasicCNN
    from .proposed_model import ScatterNet
    from .unet import UNet

    registry = {"cnn": BasicCNN, "unet": UNet, "proposed": ScatterNet}
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(registry)}")
    model = registry[name](**(params or {}))
    model.apply(init_weights)
    return model
