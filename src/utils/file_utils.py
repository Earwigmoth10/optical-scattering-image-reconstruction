"""Path and file helpers. All project paths are resolved relative to the repository root."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Union

import numpy as np

PathLike = Union[str, Path]


def project_root() -> Path:
    """Repository root (two levels above ``src/utils``)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: PathLike) -> Path:
    """Return an absolute path; relative paths are interpreted relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def ensure_dir(path: PathLike) -> Path:
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: PathLike, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(resolve_path(path), "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(obj: Any, path: PathLike) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    return p


def load_json(path: PathLike) -> Any:
    with open(resolve_path(path)) as f:
        return json.load(f)
