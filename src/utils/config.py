"""YAML configuration loading with ``defaults`` inheritance and ``a.b.c=value`` overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

from .file_utils import resolve_path


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``new`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply overrides such as ``training.epochs=5`` (values parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | Path, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load a YAML config. A top-level ``defaults: [a, b]`` list pulls in ``a.yaml`` and
    ``b.yaml`` from the same directory first; the file's own keys then take precedence."""
    cfg_path = resolve_path(path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}
    merged: Dict[str, Any] = {}
    for name in cfg.pop("defaults", []):
        merged = deep_update(merged, load_config(cfg_path.parent / f"{name}.yaml"))
    merged = deep_update(merged, cfg)
    return apply_overrides(merged, overrides)
