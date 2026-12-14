"""Proposed model: a Scattering-Aware residual U-Net (``ScatterNet``).

Every component is independently switchable so that the ablation study can measure its effect:

* ``multiscale``: the stem concatenates parallel 3x3 convolutions with dilation 1, 2 and 4
  (receptive fields 3, 5, 9 px). Motivation: the speckle grain size (and so the scale at which
  object information is encoded) changes with the scattering condition; a single 3x3 stem must
  commit to one scale.
* ``residual``: residual blocks instead of plain double-convs. Motivation: easier optimisation
  and identity paths that let features pass the noisy, low-contrast measurement unchanged.
* ``attention``: additive attention gates on the skip connections. Motivation: high-resolution
  skip features are dominated by speckle/noise; a gate driven by the coarser decoder context can
  suppress activations that the global context does not support.

With all three switched off the network is architecturally a GroupNorm U-Net, which is how the
ablation isolates the contribution of the components from the effect of extra capacity.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model_utils import AttentionGate, DoubleConv, ResBlock, conv_norm_act


class MultiScaleStem(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilations=(1, 2, 4)) -> None:
        super().__init__()
        self.branches = nn.ModuleList([conv_norm_act(c_in, c_out, 3, dilation=d) for d in dilations])
        self.fuse = conv_norm_act(c_out * len(dilations), c_out, kernel=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


class ScatterNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base: int = 16,
        depth: int = 3,
        multiscale: bool = True,
        residual: bool = True,
        attention: bool = True,
    ) -> None:
        super().__init__()
        block = ResBlock if residual else DoubleConv
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.stem = MultiScaleStem(in_channels, chs[0]) if multiscale else conv_norm_act(in_channels, chs[0])
        self.enc = nn.ModuleList([block(chs[0], chs[0])] + [block(chs[i - 1], chs[i]) for i in range(1, depth)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(chs[depth - 1], chs[depth])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.gates = nn.ModuleList([AttentionGate(chs[i], chs[i]) if attention else nn.Identity() for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_channels, 1)
        self.depth, self.attention = depth, attention

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] % 2 ** self.depth or y.shape[-2] % 2 ** self.depth:
            raise ValueError(f"Input size must be divisible by {2 ** self.depth}, got {tuple(y.shape[-2:])}")
        x = self.stem(y)
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, gate, dec, skip in zip(self.up, self.gates, self.dec, reversed(skips)):
            g = up(x)
            skip = gate(skip, g) if self.attention else skip
            x = dec(torch.cat([g, skip], dim=1))
        return torch.sigmoid(self.head(x))
