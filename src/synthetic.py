"""Synthetic stand-in dataset with the SAME on-disk layout as radar_project_data.

Used by tests and CI (the real data is never committed). Each "device" applies its own
offset + gain to the first ``offset_cols`` columns, roughly like the real shift (docs/DATA.md).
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
                           n_eval_per_class: int = 4, seed: int = 0,
                           train_subdir: str = "student_realease") -> Path:
    """Write a synthetic dataset to ``root`` in the real archive's layout. Returns ``root``."""
    root = Path(root)
    header = ",".join(str(i) for i in range(n_features))
    shifts = [(10.0, 1.0), (9.0, 1.3), (11.0, 0.8)]
    for i, dev in enumerate(devices):
        off, gain = shifts[i % len(shifts)]
        X, y, _ = make_synthetic_arrays(n_per_class, n_features, offset=off, gain=gain,
                                        group=dev, seed=seed + i + 1)
        d = root / train_subdir / dev
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train_data.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write(header + ",target\n")
            for row, label in zip(X, y):
                f.write(f"{_fmt_row(row)},{int(label)}\n")
    # Eval set: one file per sample, header without label, ground truth alongside.
    X, y, _ = make_synthetic_arrays(n_eval_per_class, n_features, offset=5.0, gain=1.5,
                                    group="Eval", seed=seed + 99)
    edir = root / "eval_data" / "data"
    edir.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(X, start=1):
        with open(edir / f"{i}.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write(header + "\n" + _fmt_row(row) + "\n")
    with open(root / "eval_data" / "ground_truth.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(str(int(v)) for v in y) + "\n")
    return root
