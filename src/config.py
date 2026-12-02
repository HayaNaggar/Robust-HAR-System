"""Shared configuration helpers (owner: Haya).

Everything that needs the repo root, the CV config or the global seed goes through here.
"""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CV_CONFIG_PATH = REPO_ROOT / "configs" / "cv.yaml"


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def _cached_yaml(path: str) -> dict:
    return load_yaml(path)


def cv_config(path: str | os.PathLike | None = None) -> dict:
    """Return a (deep) copy of configs/cv.yaml."""
    return copy.deepcopy(_cached_yaml(str(path or CV_CONFIG_PATH)))


def get_seed() -> int:
    """Global seed. Every factory / split / augmentation must default to this."""
    return int(cv_config()["seed"])


def resolve_path(p: str | os.PathLike) -> Path:
    """Resolve a path relative to the repo root (absolute paths are returned unchanged)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
