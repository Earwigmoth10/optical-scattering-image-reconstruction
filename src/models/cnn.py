"""Baseline B: a plain convolutional encoder-decoder *without* skip connections."""
from __future__ import annotations

import torch
import torch.nn as nn

from .model_utils import conv_norm_act


class BasicCNN(nn.Module):
    """Measurement -> image. Two strided convolutions give a receptive field large enough to
    mix information across the whole image (speckle pixels depend on the entire object), two
    transposed convolutions return to full resolution. A sigmoid keeps outputs in [0, 1]."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, width: int = 32, n_mid: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            conv_norm_act(in_channels, width),
            conv_norm_act(width, 2 * width, stride=2),
            conv_norm_act(2 * width, 4 * width, stride=2),
        )
        self.middle = nn.Sequential(*[conv_norm_act(4 * width, 4 * width) for _ in range(n_mid)])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(2 * width, width, 2, stride=2),
            nn.GELU(),
        )
        self.head = nn.Conv2d(width, out_channels, 1)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.decoder(self.middle(self.encoder(y)))))
