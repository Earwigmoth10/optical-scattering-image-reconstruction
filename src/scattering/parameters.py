"""Configuration objects for the scattering simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional


@dataclass(frozen=True)
class NoiseParams:
    """Camera noise model.

    ``peak_photons``: expected photon count at unit intensity (``None`` disables shot noise).
    ``read_sigma``: std. of additive Gaussian read noise, in the same units as the intensity
    (unit intensity = 1.0).
    """

    peak_photons: Optional[float] = None
    read_sigma: float = 0.0
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.peak_photons is not None and self.peak_photons <= 0:
            raise ValueError("peak_photons must be positive or None")
        if self.read_sigma < 0:
            raise ValueError("read_sigma must be non-negative")


NOISE_PRESETS: Dict[str, NoiseParams] = {
    "clean": NoiseParams(None, 0.0, "clean"),
    "low": NoiseParams(2000.0, 0.002, "low"),
    "medium": NoiseParams(500.0, 0.01, "medium"),
    "high": NoiseParams(100.0, 0.03, "high"),
}


def noise_from_config(cfg: Optional[Mapping[str, Any]]) -> Dict[str, NoiseParams]:
    """Build named noise presets from ``scattering.noise_levels`` (falls back to defaults)."""
    if not cfg:
        return dict(NOISE_PRESETS)
    return {
        name: NoiseParams(v.get("peak_photons"), float(v.get("read_sigma", 0.0)), name)
        for name, v in cfg.items()
    }


@dataclass(frozen=True)
class ScatteringParams:
    """Parameters of one scattering condition.

    ``alpha`` is the *scattered-energy fraction* of the transmission operator
    (0 = no scattering, 1 = fully developed speckle). ``pupil_fraction`` sets the
    band-limit of the scattered component relative to the Nyquist circle (speckle grain size).
    """

    image_size: int = 32
    operator: str = "memory_effect"
    alpha: float = 0.5
    pupil_fraction: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1], got {self.alpha}")
        if not 0.0 < self.pupil_fraction <= 1.0:
            raise ValueError("pupil_fraction must lie in (0, 1]")
        if self.operator not in {"memory_effect", "dense"}:
            raise ValueError(f"Unknown operator type: {self.operator}")
        if self.image_size < 8:
            raise ValueError("image_size must be at least 8")
