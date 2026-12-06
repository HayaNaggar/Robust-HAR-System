"""Data loading (owner: Haya). CONTRACT: everyone loads data ONLY through ``load_all``.

``load_all() -> X (n, 561) float32, y (n,) int64, groups (n,) str, feature_names list[str]``

Layout (see docs/DATA.md):
    <root>/Device_A/*.csv   (header 0..560 + "target")
    <root>/Device_B/*.csv

``<root>`` defaults to ``configs/cv.yaml: data.root`` (``data/raw``); override with env var
``HAR_DATA_ROOT`` or the ``root=`` argument (tests use a synthetic root).

TODO (Haya, member 2). Workload items besides this loader (done, 4 h):
- EDA (6 h): notebooks/HA_01_eda.ipynb covering class balance, per-device feature
  distributions, offset/drift between devices; 4-5 figures in results/figures/ for the report
- Docker (5 h): test `docker build` + run on a clean machine (docs/TIMELINE.md, Wed 9 Dec)
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import cv_config, resolve_path

CLASS_NAMES: dict[int, str] = {
    0: "Walking",
    1: "Walking Upstairs",
    2: "Walking Downstairs",
    3: "Sitting",
    4: "Standing",
    5: "Laying",
}
N_CLASSES = len(CLASS_NAMES)
N_FEATURES = 561  # the spec text says 562; the CSVs have 561 features + 1 label column


def _data_cfg() -> dict:
    return cv_config()["data"]


def data_root(root: str | os.PathLike | None = None) -> Path:
    """Resolve the dataset root: argument > $HAR_DATA_ROOT > configs/cv.yaml."""
    if root is not None:
        return Path(root)
    env = os.environ.get("HAR_DATA_ROOT")
    if env:
        return Path(env)
    return resolve_path(_data_cfg()["root"])


def _validate(X: np.ndarray, y: np.ndarray | None, where: str) -> None:
    if not np.isfinite(X).all():
        raise ValueError(f"{where}: X contains NaN/inf ({(~np.isfinite(X)).sum()} values)")
    if y is not None:
        bad = set(np.unique(y).tolist()) - set(CLASS_NAMES)
        if bad:
            raise ValueError(f"{where}: unexpected labels {sorted(bad)}")


def load_device(name: str, root: str | os.PathLike | None = None
                ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load every CSV in ``<root>/<train_subdir>/<name>/``.

    Returns X (n, d) float32, y (n,) int64, feature_names. Raises FileNotFoundError if the
    folder is missing or holds no CSV.
    """
    cfg = _data_cfg()
    label = cfg["label_column"]
    folder = data_root(root) / cfg["train_subdir"] / name
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"No CSV files for device {name!r} in {folder}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if label not in df.columns:
        raise ValueError(f"{name}: label column {label!r} not found in {files[0].name}")
    feature_names = [str(c) for c in df.columns if c != label]
    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df[label].to_numpy(dtype=np.int64)
    _validate(X, y, name)
    return X, y, feature_names


def load_all(root: str | os.PathLike | None = None,
             devices: list[str] | None = None,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load all available devices.

    Returns ``X (n, 561) float32, y (n,) int64, groups (n,) str, feature_names``.
    ``groups`` holds the device name ("Device_A", "Device_B"). Missing/empty device folders
    are skipped with a warning.
    """
    cfg = _data_cfg()
    devices = list(cfg["devices"]) if devices is None else list(devices)

    Xs, ys, gs = [], [], []
    feature_names: list[str] | None = None

    def _add(X, y, fnames, group):
        nonlocal feature_names
        if feature_names is None:
            feature_names = fnames
        elif fnames != feature_names:
            raise ValueError(f"Feature columns of {group!r} do not match the first group")
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), group, dtype=object))

    for d in devices:
        try:
            _add(*load_device(d, root), d)
        except FileNotFoundError as e:
            warnings.warn(f"Skipping device {d!r}: {e}", stacklevel=2)

    if not Xs:
        raise FileNotFoundError(
            f"No data found under {data_root(root)}. Copy Device_A/ and Device_B/ into data/raw/ "
            "(see data/README.md) or set HAR_DATA_ROOT.")
    X = np.vstack(Xs).astype(np.float32, copy=False)
    y = np.concatenate(ys).astype(np.int64, copy=False)
    groups = np.concatenate(gs).astype(str)
    return X, y, groups, feature_names
