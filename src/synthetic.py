"""Synthetic stand-in dataset with the SAME on-disk layout as the real data, for TESTS ONLY.

The real data is never committed, so tests and CI need something with the right shape and
layout. These are random numbers around 6 class prototypes, with a per-device offset + gain on
the first ``offset_cols`` columns. Nothing in training, experiments or notebooks uses this
module; accuracy on it means nothing beyond "the code runs end to end".

Layout written (matches configs/cv.yaml, train_subdir ""):
    <root>/Device_A/train_data.csv
    <root>/Device_B/train_data.csv
each with header "0,1,...,560,target".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make_synthetic_arrays(n_per_class: int = 20, n_features: int = 561, n_classes: int = 6,
                          group: str = "Device_A", offset: float = 0.0, gain: float = 1.0,
                          offset_cols: int = 101, seed: int = 0, separation: float = 1.0):
    """Return X float32, y int64, groups str for one synthetic device."""
    proto_rng = np.random.default_rng(12345)  # class prototypes shared by every device
    protos = proto_rng.normal(0.0, separation, size=(n_classes, n_features))
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    X = protos[y] + rng.normal(0.0, 1.0, size=(len(y), n_features))
    k = min(offset_cols, n_features)
    X[:, :k] = X[:, :k] * gain + offset
    perm = rng.permutation(len(y))
    return X[perm].astype(np.float32), y[perm].astype(np.int64), np.full(len(y), group).astype(str)


def _fmt_row(row) -> str:
    return ",".join(format(float(v), ".7g") for v in row)


def make_synthetic_dataset(root: str | Path, n_per_class: int = 15, n_features: int = 561,
                           devices: tuple[str, ...] = ("Device_A", "Device_B"),
                           seed: int = 0) -> Path:
    """Write ``<root>/<device>/train_data.csv`` for every device. Returns ``root``."""
    root = Path(root)
    header = ",".join(str(i) for i in range(n_features))
    shifts = [(10.0, 1.0), (9.0, 1.3), (11.0, 0.8)]
    for i, dev in enumerate(devices):
        off, gain = shifts[i % len(shifts)]
        X, y, _ = make_synthetic_arrays(n_per_class, n_features, offset=off, gain=gain,
                                        group=dev, seed=seed + i + 1)
        d = root / dev
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train_data.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write(header + ",target\n")
            for row, label in zip(X, y):
                f.write(f"{_fmt_row(row)},{int(label)}\n")
    return root
