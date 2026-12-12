"""Device-simulation augmentation.

A sklearn transformer cannot add rows, so augmentation is a meta-estimator:
``AugmentWrapper(pipeline)`` augments X in RAW feature space during ``fit`` and then fits the
wrapped pipeline. ``predict`` simply delegates, so inference cost is unchanged. ``train.py``
unwraps it and saves only the inner fitted Pipeline.

Simulated device = per-feature gain (shared by all rows of one copy, like one phone's
sensitivity) + per-feature offset (calibration) + per-sample Gaussian noise. Offsets and
noise are scaled by each feature's training std.

Modes: ``mode="block"`` simulates what the current data shows (one offset shared by a
contiguous block, plus block noise, gain and drift, at random positions and independent of the
class). ``mode="wide"`` (used in the final model) alternates block copies with copies that also
get scattered offsets, a dead block, spikes or a block gain. ``row_params`` (also used in the
final model) additionally shifts whole augmented rows and adds noise to all their features.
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


def simulate_block_damage(X: np.ndarray, rng: np.random.Generator, offset_max: float = 20.0,
                          block_noise_max: float = 5.0, gain_range: float = 0.2,
                          drift_max: float = 1.0, block_width: tuple[int, int] = (40, 200),
                          p: float = 0.7) -> np.ndarray:
    """Return a copy of X where every ROW gets its own random damage, in raw feature units.

    Each of these is applied with probability ``p``: gain on the whole row (1 +- gain_range);
    one offset on a random contiguous block; a linear drift (0 to +-drift_max) across a block;
    Gaussian noise with a random level on a block. Labels are never used, so the noise level
    carries no class information.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    d = X.shape[1]
    lo, hi = min(block_width[0], d), min(block_width[1], d)

    def block():
        w = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(0, d - w + 1))
        return slice(start, start + w), w

    for row in X:
        if rng.random() < p:
            row *= rng.uniform(1 - gain_range, 1 + gain_range)
        if rng.random() < p:
            s, _ = block()
            row[s] += rng.uniform(-offset_max, offset_max)
        if rng.random() < p:
            s, w = block()
            row[s] += np.linspace(0.0, rng.uniform(-drift_max, drift_max), w)
        if rng.random() < p:
            s, w = block()
            row[s] += rng.normal(0.0, 1.0, w) * rng.uniform(0.0, block_noise_max)
    return X


def _scattered_offsets(row, rng):
    hit = rng.random(row.size) < rng.uniform(0.05, 0.4)
    row[hit] += rng.uniform(-10.0, 10.0, hit.sum())


def _dead_block(row, rng):
    w = int(rng.integers(min(40, row.size), min(200, row.size) + 1))
    start = int(rng.integers(0, row.size - w + 1))
    row[start:start + w] = rng.choice([0.0, rng.uniform(-1.0, 1.0)])


def _spikes(row, rng):
    hit = rng.random(row.size) < rng.uniform(0.01, 0.1)
    row[hit] += rng.choice([-1.0, 1.0], hit.sum()) * rng.uniform(3.0, 30.0, hit.sum())


def _block_gain(row, rng):
    w = int(rng.integers(min(40, row.size), min(200, row.size) + 1))
    start = int(rng.integers(0, row.size - w + 1))
    row[start:start + w] *= np.exp(rng.uniform(-1.1, 1.1))   # x0.33 .. x3


EXTRA_DAMAGE = (_scattered_offsets, _dead_block, _spikes, _block_gain)


def simulate_wide_damage(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lighter block damage (p=0.35) plus ONE extra damage type per row, chosen at random."""
    X = simulate_block_damage(X, rng, p=0.35)
    for row in X:
        EXTRA_DAMAGE[rng.integers(len(EXTRA_DAMAGE))](row, rng)
    return X


def simulate_row_damage(X: np.ndarray, rng: np.random.Generator, shift_max: float = 1.0,
                        shift_p: float = 0.5, noise_range: tuple[float, float] = (0.02, 0.2),
                        noise_p: float = 0.3) -> np.ndarray:
    """Return a copy of X with damage that hits ALL features of a row, in raw feature units.

    With probability ``shift_p`` a row gets one constant shift in +-shift_max; with probability
    ``noise_p`` it gets Gaussian noise whose sd is drawn from ``noise_range``.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    hit = rng.random(len(X)) < shift_p
    X[hit] += rng.uniform(-shift_max, shift_max, size=(hit.sum(), 1))
    hit = rng.random(len(X)) < noise_p
    X[hit] += rng.normal(size=(hit.sum(), X.shape[1])) * rng.uniform(*noise_range, size=(hit.sum(), 1))
    return X


def augment_dataset(X, y, n_copies: int = 1, gain_std: float = 0.1, offset_std: float = 0.1,
                    noise_std: float = 0.01, columns=None, random_state: int | None = None,
                    include_original: bool = True, mode: str = "feature",
                    block_params: dict | None = None, row_params: dict | None = None):
    """Stack ``n_copies`` simulated-device copies (plus the original) of (X, y).

    ``mode="feature"``: simulate_device (gain_std, offset_std, noise_std, columns).
    ``mode="block"``: simulate_block_damage (``block_params``); the other strengths are unused.
    ``mode="wide"``: even copies as ``block``, odd copies simulate_wide_damage.
    ``row_params`` (any mode): also apply simulate_row_damage(**row_params) to the copies, never
    to the originals. None (default) = off. It has its own random stream, so switching it on does
    not change the other damage.
    """
    if mode not in ("feature", "block", "wide"):
        raise ValueError(f"Unknown augmentation mode {mode!r}; choose 'feature', 'block' or 'wide'")
    seed = get_seed() if random_state is None else random_state
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    feat_sd = X.std(axis=0)
    Xs = [X] if include_original else []
    ys = [y] if include_original else []
    for i in range(n_copies):
        if mode == "wide" and i % 2 == 1:
            Xs.append(simulate_wide_damage(X, rng))
        elif mode in ("block", "wide"):
            Xs.append(simulate_block_damage(X, rng, **(block_params or {})))
        else:
            Xs.append(simulate_device(X, rng, gain_std, offset_std, noise_std, columns, feat_sd))
        ys.append(y)
    Xa = np.vstack(Xs).astype(np.float32)
    if row_params is not None:
        n_orig = len(X) if include_original else 0
        Xa[n_orig:] = simulate_row_damage(Xa[n_orig:], np.random.default_rng([seed, 777]), **row_params)
    return Xa, np.concatenate(ys)


class AugmentWrapper(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on device-augmented data; predict with the fitted copy.

    ``fit_preprocess_on_original=True`` (Ruaa, ruaa-trial 26d0853; needs a Pipeline whose first
    step is "preprocess"): the preprocess step is fitted on the ORIGINAL rows only, so its
    statistics (the corrector's normal range, clip bounds, scaling) describe clean data. The
    augmented rows are then passed through that fitted step, and only the later steps (select,
    model) are fitted on them. This mirrors test time: damaged row -> repair -> classify.
    With False (default) the whole pipeline is fitted on original + augmented rows.
    """

    def __init__(self, estimator, n_copies: int = 1, gain_std: float = 0.1,
                 offset_std: float = 0.1, noise_std: float = 0.01, columns=None,
                 random_state: int | None = None, mode: str = "feature",
                 block_params: dict | None = None, fit_preprocess_on_original: bool = False,
                 row_params: dict | None = None):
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
        self.row_params = row_params

    def fit(self, X, y):
        Xa, ya = augment_dataset(X, y, self.n_copies, self.gain_std, self.offset_std,
                                 self.noise_std, self.columns, self.random_state,
                                 mode=self.mode, block_params=self.block_params,
                                 row_params=self.row_params)
        if self.fit_preprocess_on_original:
            self.estimator_ = self._fit_preprocess_first(X, y, Xa, ya)
        else:
            self.estimator_ = clone(self.estimator).fit(Xa, ya)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _fit_preprocess_first(self, X, y, Xa, ya):
        est = clone(self.estimator)
        if not getattr(est, "steps", None) or est.steps[0][0] != "preprocess":
            raise ValueError("fit_preprocess_on_original needs a Pipeline whose first step is "
                             "'preprocess' (use src.pipeline.build_pipeline)")
        pre = est.steps[0][1]
        if pre in (None, "passthrough"):
            return est.fit(Xa, ya)
        pre.fit(np.asarray(X, dtype=np.float64), y)  # clean statistics only
        # est[1:] is a view sharing the step objects, so fitting it fits them inside est
        est[1:].fit(pre.transform(Xa), ya)
        return est

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
