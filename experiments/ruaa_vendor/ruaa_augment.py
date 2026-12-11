# Copied unchanged from branch ruaa-trial (commit 26d0853, by Ruaa) for experiments/compare_ruaa_hybrid.py.
# Only the import lines were redirected to this folder. Do not edit; merge her branch instead.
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
- ``mode="block"`` simulates what the current data shows: one offset shared by a contiguous
  block, plus block noise, gain and drift, at RANDOM positions and independent of the class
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


def random_block(rng: np.random.Generator, d: int, width: tuple[int, int]) -> tuple[slice, int]:
    """A random contiguous block of columns: (slice, width), width drawn from ``width``."""
    lo, hi = min(width[0], d), min(width[1], d)
    w = int(rng.integers(lo, hi + 1))
    start = int(rng.integers(0, d - w + 1))
    return slice(start, start + w), w


def random_signed(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Random value with magnitude in [lo, hi] and random sign (lo=0: uniform(-hi, hi))."""
    if lo == 0:
        return float(rng.uniform(-hi, hi))
    return float(rng.uniform(lo, hi) * rng.choice([-1.0, 1.0]))


def simulate_block_damage(X: np.ndarray, rng: np.random.Generator, offset_max: float = 20.0,
                          block_noise_max: float = 5.0, gain_range: float = 0.2,
                          drift_max: float = 1.0, block_width: tuple[int, int] = (40, 200),
                          p: float = 0.7, offset_min: float = 0.0, drift_min: float = 0.0,
                          block_noise_min: float = 0.0, n_offset_blocks: int = 1,
                          per_device: bool = False) -> np.ndarray:
    """Return a damaged copy of X, in raw feature units.

    Each of these is applied with probability ``p``: gain on the whole row (1 +- gain_range);
    ``n_offset_blocks`` offsets, each on its own random contiguous block (magnitude in
    [offset_min, offset_max], random sign); a linear drift across a block (end value magnitude
    in [drift_min, drift_max]); Gaussian noise on a block (level in [block_noise_min,
    block_noise_max]). Labels are never used, so the noise level carries no class information.

    ``per_device=False`` (augmentation): every ROW draws its own damage.
    ``per_device=True`` (robustness tests): the damage is drawn ONCE and applied to every row,
    like one phone's calibration; only the noise values differ per row.
    With the defaults the output is identical to the original per-row version.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    d = X.shape[1]

    def block():
        return random_block(rng, d, block_width)

    def damage(Z):  # Z: 2-D view (one row, or all rows), changed in place
        if rng.random() < p:
            Z *= rng.uniform(1 - gain_range, 1 + gain_range)
        for _ in range(n_offset_blocks):
            if rng.random() < p:
                s, _ = block()
                Z[:, s] += random_signed(rng, offset_min, offset_max)
        if rng.random() < p:
            s, w = block()
            Z[:, s] += np.linspace(0.0, random_signed(rng, drift_min, drift_max), w)
        if rng.random() < p:
            s, w = block()
            Z[:, s] += rng.normal(0.0, 1.0, (len(Z), w)) * rng.uniform(block_noise_min,
                                                                       block_noise_max)

    if per_device:
        damage(X)
    else:
        for i in range(len(X)):
            damage(X[i:i + 1])
    return X


def augment_dataset(X, y, n_copies: int = 1, gain_std: float = 0.1, offset_std: float = 0.1,
                    noise_std: float = 0.01, columns=None, random_state: int | None = None,
                    include_original: bool = True, mode: str = "feature",
                    block_params: dict | None = None):
    """Stack ``n_copies`` simulated-device copies (plus the original) of (X, y).

    ``mode="feature"``: simulate_device (gain_std, offset_std, noise_std, columns).
    ``mode="block"``: simulate_block_damage (``block_params``); the other strengths are unused.
    """
    if mode not in ("feature", "block"):
        raise ValueError(f"Unknown augmentation mode {mode!r}; choose 'feature' or 'block'")
    rng = np.random.default_rng(get_seed() if random_state is None else random_state)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    feat_sd = X.std(axis=0)
    Xs = [X] if include_original else []
    ys = [y] if include_original else []
    for _ in range(n_copies):
        if mode == "block":
            Xs.append(simulate_block_damage(X, rng, **(block_params or {})))
        else:
            Xs.append(simulate_device(X, rng, gain_std, offset_std, noise_std, columns, feat_sd))
        ys.append(y)
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


class AugmentWrapper(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on device-augmented data; predict with the fitted copy.

    ``fit_preprocess_on_original=True`` (needs a Pipeline whose first step is "preprocess"):
    the preprocess step is fitted on the ORIGINAL rows only, so statistics such as the
    corrector's "normal range", clip bounds and scaling describe clean data. The augmented
    rows are then passed through that fitted step, and only the later steps (select, model)
    are fitted on them. This mirrors test time: damaged row -> repair -> classify.
    With False (default) the whole pipeline is fitted on original + augmented rows.
    """

    def __init__(self, estimator, n_copies: int = 1, gain_std: float = 0.1,
                 offset_std: float = 0.1, noise_std: float = 0.01, columns=None,
                 random_state: int | None = None, mode: str = "feature",
                 block_params: dict | None = None, fit_preprocess_on_original: bool = False):
        self.estimator = estimator
        self.n_copies = n_copies
        self.gain_std = gain_std
        self.offset_std = offset_std
        self.noise_std = noise_std
        self.columns = columns
        self.random_state = random_state
        self.mode = mode
        self.block_params = block_params
        self.fit_preprocess_on_original = fit_preprocess_on_original

    def fit(self, X, y):
        Xa, ya = augment_dataset(X, y, self.n_copies, self.gain_std, self.offset_std,
                                 self.noise_std, self.columns, self.random_state,
                                 mode=self.mode, block_params=self.block_params)
        if self.fit_preprocess_on_original:
            self.estimator_ = self._fit_preprocess_first(X, y, Xa, ya)
        else:
            self.estimator_ = clone(self.estimator).fit(Xa, ya)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _fit_preprocess_first(self, X, y, Xa, ya):
        est = clone(self.estimator)
        steps = dict(getattr(est, "steps", []))
        if "preprocess" not in steps or est.steps[0][0] != "preprocess":
            raise ValueError("fit_preprocess_on_original needs a Pipeline whose first step is "
                             "'preprocess' (use src.pipeline.build_pipeline)")
        pre = steps["preprocess"]
        if pre in (None, "passthrough"):
            return est.fit(Xa, ya)
        pre.fit(X, y)  # clean statistics only
        # est[1:] is a view sharing the step objects, so fitting it fits them inside est
        est[1:].fit(pre.transform(Xa), ya)
        return est

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
