"""Device-simulation augmentation (owner: Asmahan).

A sklearn transformer cannot add rows, so augmentation is a meta-estimator:
``AugmentWrapper(pipeline)`` augments X in RAW feature space during ``fit`` and then fits the
wrapped pipeline. ``predict`` simply delegates, so inference cost is unchanged. ``train.py``
unwraps it and saves only the inner fitted Pipeline.

Simulated device = per-feature gain (shared by all rows of one copy, like one phone's
sensitivity) + per-feature offset (calibration) + per-sample Gaussian noise. Offsets and
noise are scaled by each feature's training std.

TODO (Asmahan, member 1). Workload: "Augmentation simulating unseen devices (random gain,
offset, noise on features) -> src/augment.py + ablation" (5 h):
- set gain/offset ranges from the shift actually observed between Device_A and Device_B
  (EDA to be redone on the current data, docs/DATA.md); try restricting them to columns 0-100
- ablation: n_copies x gain/offset/noise strength under LODO, logged to
  results/experiments.csv
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.config import get_seed


def simulate_device(X: np.ndarray, rng: np.random.Generator, gain_std: float = 0.1,
                    offset_std: float = 0.1, noise_std: float = 0.01,
                    columns=None, feature_std: np.ndarray | None = None) -> np.ndarray:
    """Return a copy of X as if recorded by a different device."""
    X = np.array(X, dtype=np.float64, copy=True)
    cols = np.arange(X.shape[1]) if columns is None else np.asarray(columns)
    sd = (X.std(axis=0) if feature_std is None else feature_std)[cols] + 1e-12
    gain = rng.normal(1.0, gain_std, size=len(cols))
    offset = rng.normal(0.0, offset_std, size=len(cols)) * sd
    noise = rng.normal(0.0, noise_std, size=(len(X), len(cols))) * sd
    X[:, cols] = X[:, cols] * gain + offset + noise
    return X


def augment_dataset(X, y, n_copies: int = 1, gain_std: float = 0.1, offset_std: float = 0.1,
                    noise_std: float = 0.01, columns=None, random_state: int | None = None,
                    include_original: bool = True):
    """Stack ``n_copies`` simulated-device copies (plus the original) of (X, y)."""
    rng = np.random.default_rng(get_seed() if random_state is None else random_state)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    feat_sd = X.std(axis=0)
    Xs = [X] if include_original else []
    ys = [y] if include_original else []
    for _ in range(n_copies):
        Xs.append(simulate_device(X, rng, gain_std, offset_std, noise_std, columns, feat_sd))
        ys.append(y)
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


class AugmentWrapper(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on device-augmented data; predict with the fitted copy."""

    def __init__(self, estimator, n_copies: int = 1, gain_std: float = 0.1,
                 offset_std: float = 0.1, noise_std: float = 0.01, columns=None,
                 random_state: int | None = None):
        self.estimator = estimator
        self.n_copies = n_copies
        self.gain_std = gain_std
        self.offset_std = offset_std
        self.noise_std = noise_std
        self.columns = columns
        self.random_state = random_state

    def fit(self, X, y):
        Xa, ya = augment_dataset(X, y, self.n_copies, self.gain_std, self.offset_std,
                                 self.noise_std, self.columns, self.random_state)
        self.estimator_ = clone(self.estimator).fit(Xa, ya)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
