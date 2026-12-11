#!/usr/bin/env python
"""Compare preprocessing x augmentation under LODO and on simulated unseen devices.

    python experiments/ablation_robustness.py
    python experiments/ablation_robustness.py --models rf --copies 4 --devices 8

LODO alone is not enough here: both devices share the class-dependent noise block, so a model
that relies on it still scores well. Each simulated device therefore damages the held-out
device again, at a position that is fixed for that device. Its noise level follows the REVERSED
class order. Labels are used only to build that test, never in training.

Caveat: simulated devices come from the same kinds of damage as the training augmentation, so
read these scores as a comparison between methods, not as expected hidden-test accuracy.
Prints a table; does not write to results/experiments.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402

from src.config import get_seed  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402

NOISE_BY_CLASS = np.array([0.24, 1.12, 2.06, 3.0, 3.95, 4.91])  # measured on columns 136-265


def _offset(X, y, rng):
    X, a = X.copy(), rng.integers(0, X.shape[1] - 121 + 1)
    X[:, a:a + 121] += rng.uniform(3, 20) * rng.choice([-1, 1])
    return X


def _noise(X, y, rng):
    X, a = X.copy(), rng.integers(0, X.shape[1] - 201 + 1)
    X[:, a:a + 201] += rng.normal(size=(len(X), 201)) * NOISE_BY_CLASS[5 - y][:, None]
    return X


def _gain(X, y, rng):
    return X * rng.choice([rng.uniform(0.8, 0.9), rng.uniform(1.1, 1.2)])


def _drift(X, y, rng):
    """Offset that grows over the recording (row order), up to +-2 on a block."""
    X, a = X.copy(), rng.integers(0, X.shape[1] - 121 + 1)
    X[:, a:a + 121] += (np.linspace(0, 2, len(X)) * rng.choice([-1, 1]))[:, None]
    return X


SCENARIOS = {"offset": _offset, "noise": _noise,
             "offset+noise": lambda X, y, r: _noise(_offset(X, y, r), y, r),
             "gain": _gain, "drift": _drift}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["logreg", "rf"])
    p.add_argument("--preprocess", nargs="+",
                   default=["standard", "block_fix_standard", "block_fix_robust", "block_fix_clip_robust"])
    p.add_argument("--copies", type=int, default=4, help="augmented copies per training row")
    p.add_argument("--devices", type=int, default=8, help="simulated devices per scenario and fold")
    args = p.parse_args(argv)

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    rows = []
    for model in args.models:
        for prep in args.preprocess:
            for aug in (None, {"n_copies": args.copies, "mode": "block"}):
                est = build_pipeline(prep, "none", model, augment=aug)
                scores: dict[str, list[float]] = {}
                for _, tr, te in get_splits("lodo", X, y, groups):
                    fitted = clone(est).fit(X[tr], y[tr])
                    scores.setdefault("LODO", []).append((fitted.predict(X[te]) == y[te]).mean())
                    for name, damage in SCENARIOS.items():
                        for k in range(args.devices):
                            rng = np.random.default_rng([get_seed(), 1000 + k])
                            acc = (fitted.predict(damage(X[te], y[te], rng)) == y[te]).mean()
                            scores.setdefault(name, []).append(acc)
                sim = [s for n in SCENARIOS for s in scores[n]]
                rows.append({"model": model, "preprocess": prep, "augment": "block" if aug else "-",
                             **{k: np.mean(v) for k, v in scores.items()}, "worst sim": min(sim)})
                print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
