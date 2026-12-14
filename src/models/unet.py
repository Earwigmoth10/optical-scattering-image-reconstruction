"""Baseline C: U-Net (Ronneberger et al., 2015) with encoder, bottleneck, decoder and skip connections."""
from __future__ import annotations

import torch
import torch.nn as nn

from .model_utils import DoubleConv


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base: int = 16, depth: int = 3) -> None:
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList()
        c = in_channels
        for ch in chs[:-1]:
            self.enc.append(DoubleConv(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chs[-2], chs[-1])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_channels, 1)
        self.depth = depth

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] % 2 ** self.depth or y.shape[-2] % 2 ** self.depth:
            raise ValueError(f"Input size must be divisible by {2 ** self.depth}, got {tuple(y.shape[-2:])}")
        skips = []
        x = y
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return torch.sigmoid(self.head(x))
