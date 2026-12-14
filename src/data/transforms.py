"""Measurement normalisation."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MeasurementNormalizer:
    """Divide measurements by one global constant (the training-set mean intensity).

    A *global* constant is used on purpose: per-image normalisation would discard the total
    transmitted energy, which carries information about object brightness.
    """

    scale: float = 1.0

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        return y / self.scale

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.scale

    @classmethod
    def fit(cls, measurements: torch.Tensor) -> "MeasurementNormalizer":
        m = float(measurements.mean())
        if m <= 0:
            raise ValueError("Cannot fit normaliser: mean measurement is not positive")
        return cls(scale=m)
