"""Preprocessing transformers. Used as the "preprocess" pipeline step.

**CONSTRAINT (docs/CONTRACTS.md): everything here must be a fitted transformer that works on a
SINGLE ROW at inference time. The test devices are unseen, so no per-device statistics may be
needed at test time.** Statistics learned in ``fit`` (pooled over training devices) are fine;
statistics computed within one row (per-sample normalisation) are fine.

Each registry entry is ``name -> factory(**params)``; the name is what goes into
configs/final.yaml and into the ``preprocess`` column of results/experiments.csv.

Current data: columns 15-135 carry a +12.5 offset on Device_A; columns 65-265 carry noise on
both devices whose level follows the class label. ``BlockCenterDrop`` (registry names
``block_fix*``) handles both. ``BlockOffsetCorrector`` (Ruaa) additionally finds and removes
offset blocks anywhere in a row, and ``RowShiftRemover`` removes a shift of the whole row that
is too small for the corrector to see. The final model uses ``block_fix_corr_shift_clip_robust``
with block + wide + whole-row augmentation (src/augment.py) for unseen devices.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data


class PerSampleStandardizer(TransformerMixin, BaseEstimator):
    """Z-score each ROW across its features (or across ``columns`` only). Stateless, so it
    removes per-sample offset/gain without any test-time device statistics."""

    def __init__(self, columns=None, eps: float = 1e-8):
        self.columns = columns
        self.eps = eps

    def fit(self, X, y=None):
        validate_data(self, X, reset=True)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=True)
        cols = slice(None) if self.columns is None else np.asarray(self.columns)
        block = X[:, cols]
        mu = block.mean(axis=1, keepdims=True)
        sd = block.std(axis=1, keepdims=True)
        X[:, cols] = (block - mu) / (sd + self.eps)
        return X


class FiniteGuard(TransformerMixin, BaseEstimator):
    """Replace NaN / +-inf with the training median of that column, so one broken value in a
    test file still gets a real prediction. A no-op on clean data."""

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64, ensure_all_finite=False)
        self.median_ = np.nan_to_num(np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0))
        return self

    def transform(self, X):
        check_is_fitted(self, "median_")
        X = validate_data(self, X, reset=False, dtype=np.float64, ensure_all_finite=False, copy=True)
        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = np.broadcast_to(self.median_, X.shape)[bad]
        return X


# Damaged blocks measured on the current Device_A / Device_B data.
OFFSET_ONLY_COLUMNS = range(15, 65)   # offset but no noise: repairable by centring
NOISE_COLUMNS = range(65, 266)        # class-dependent noise (65-135 also have the offset): dropped


class BlockCenterDrop(TransformerMixin, BaseEstimator):
    """Subtract each row's own mean over ``center_columns`` from those columns, then remove
    ``drop_columns``. Stateless per row, so it cancels an offset of any size shared by
    ``center_columns``. Must run BEFORE scaling: scaling divides each column by a different
    number, after which the offset is no longer equal across the row.

    Indices beyond the input width are ignored.
    """

    def __init__(self, center_columns=OFFSET_ONLY_COLUMNS, drop_columns=NOISE_COLUMNS):
        self.center_columns = center_columns
        self.drop_columns = drop_columns

    def fit(self, X, y=None):
        validate_data(self, X, reset=True)
        d = self.n_features_in_
        center = np.asarray(self.center_columns, dtype=int)
        drop = np.asarray(self.drop_columns, dtype=int)
        self.center_ = center[center < d]
        self.keep_ = np.setdiff1d(np.arange(d), drop)
        if len(self.keep_) == 0:
            raise ValueError("drop_columns removes every feature")
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=True)
        if len(self.center_):
            X[:, self.center_] -= X[:, self.center_].mean(axis=1, keepdims=True)
        return X[:, self.keep_]


class BlockOffsetCorrector(TransformerMixin, BaseEstimator):
    """Generic, position-free offset repair for ONE row at a time (does not need to know where
    a device is damaged). Written by Ruaa (branch ruaa-trial, commit 26d0853).

    fit: learn each column's training median and a "normal range" per column
    (training [0.5%, 99.5%] quantiles, widened by ``margin`` x their width).
    transform, per row:
      1. flag cells outside the normal range, positive and negative excursions separately;
      2. join flagged cells that are at most ``gap`` columns apart into one run (an offset
         usually hits a contiguous block, and a few cells of the block may stay in range);
      3. for every run with at least ``min_len`` flagged cells, estimate the offset as the
         median of (value - training median) over the whole run and subtract it from the run.
    Offsets too small to leave the normal range are NOT detected; clipping and augmentation
    have to cover those.
    """

    def __init__(self, margin: float = 0.5, gap: int = 8, min_len: int = 5):
        self.margin = margin
        self.gap = gap
        self.min_len = min_len

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64)
        self.median_ = np.median(X, axis=0)
        lo, hi = np.quantile(X, [0.005, 0.995], axis=0)
        width = hi - lo
        self.lower_ = lo - self.margin * width
        self.upper_ = hi + self.margin * width
        return self

    def transform(self, X):
        from scipy import ndimage

        check_is_fitted(self, "median_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=True)
        resid = X - self.median_
        outside = (X > self.upper_) | (X < self.lower_)
        horizontal = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], bool)  # never join two rows
        for sign in (1.0, -1.0):
            flagged = outside & (np.sign(resid) == sign)
            if not flagged.any():
                continue
            runs = ndimage.binary_closing(flagged, structure=np.ones((1, self.gap + 1), bool))
            runs |= flagged
            labels, n = ndimage.label(runs, structure=horizontal)
            idx = np.arange(1, n + 1)
            n_flagged = np.asarray(ndimage.sum(flagged, labels, idx))
            offset = np.asarray(ndimage.median(resid, labels, idx), dtype=np.float64)
            per_label = np.zeros(n + 1)
            ok = n_flagged >= self.min_len
            per_label[1:][ok] = offset[ok]
            X -= per_label[labels]
            resid = X - self.median_
        return X


class RowShiftRemover(TransformerMixin, BaseEstimator):
    """Remove one constant shift shared by a whole row, whatever its size. Complements
    BlockOffsetCorrector, which only reacts to values outside the normal range.

    fit: learn each column's training median.
    transform, per row: shift = median over the columns of (value - training median); subtract it.
    ``skip_columns`` are positions in the INPUT of this step that are already centred per row
    (BlockCenterDrop keeps columns 15-64 at positions 15-64), so a row shift never reaches them.
    """

    def __init__(self, skip_columns=OFFSET_ONLY_COLUMNS):
        self.skip_columns = skip_columns

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64)
        self.median_ = np.median(X, axis=0)
        self.cols_ = np.setdiff1d(np.arange(X.shape[1]), np.asarray(self.skip_columns, dtype=int))
        return self

    def transform(self, X):
        check_is_fitted(self, "median_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=True)
        if len(self.cols_):
            X[:, self.cols_] -= np.median(X[:, self.cols_] - self.median_[self.cols_],
                                          axis=1, keepdims=True)
        return X


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Clip each feature to training quantiles [lower_q, upper_q] (outlier control)."""

    def __init__(self, lower_q: float = 0.005, upper_q: float = 0.995):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64)
        self.lower_ = np.quantile(X, self.lower_q, axis=0)
        self.upper_ = np.quantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return np.clip(X, self.lower_, self.upper_)


def make_none(**_):
    return "passthrough"


def make_standard(**params):
    return StandardScaler(**params)


def make_robust(**params):
    return RobustScaler(**params)


def make_clip_standard(lower_q: float = 0.005, upper_q: float = 0.995):
    return Pipeline([("clip", QuantileClipper(lower_q, upper_q)), ("scale", StandardScaler())])


def make_clip_robust(lower_q: float = 0.005, upper_q: float = 0.995):
    return Pipeline([("clip", QuantileClipper(lower_q, upper_q)), ("scale", RobustScaler())])


def make_per_sample(columns=None):
    return PerSampleStandardizer(columns=columns)


def make_block_fix():
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop())])


def make_block_fix_standard():
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop()), ("scale", StandardScaler())])


def make_block_fix_robust():
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop()), ("scale", RobustScaler())])


def make_block_fix_clip_robust(lower_q: float = 0.005, upper_q: float = 0.995):
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop()),
                     ("clip", QuantileClipper(lower_q, upper_q)), ("scale", RobustScaler())])


def make_block_fix_corr_clip_robust(lower_q: float = 0.005, upper_q: float = 0.995,
                                    margin: float = 0.5, gap: int = 8, min_len: int = 5):
    """Known damage (block fix) + generic offset repair anywhere else (BlockOffsetCorrector),
    then clip + robust scale."""
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop()),
                     ("correct", BlockOffsetCorrector(margin, gap, min_len)),
                     ("clip", QuantileClipper(lower_q, upper_q)), ("scale", RobustScaler())])


def make_block_fix_corr_shift_clip_robust(lower_q: float = 0.005, upper_q: float = 0.995,
                                          margin: float = 0.5, gap: int = 8, min_len: int = 5):
    """``block_fix_corr_clip_robust`` + RowShiftRemover after the corrector. The final model uses
    lower_q=0.05, upper_q=0.95 and fits this on the original rows only
    (AugmentWrapper(fit_preprocess_on_original=True))."""
    return Pipeline([("finite", FiniteGuard()), ("fix", BlockCenterDrop()),
                     ("correct", BlockOffsetCorrector(margin, gap, min_len)),
                     ("shift", RowShiftRemover()),
                     ("clip", QuantileClipper(lower_q, upper_q)), ("scale", RobustScaler())])


PREPROCESSORS = {
    "none": make_none,
    "standard": make_standard,
    "robust": make_robust,
    "clip_standard": make_clip_standard,
    "clip_robust": make_clip_robust,
    "per_sample": make_per_sample,
    "block_fix": make_block_fix,
    "block_fix_standard": make_block_fix_standard,
    "block_fix_robust": make_block_fix_robust,
    "block_fix_clip_robust": make_block_fix_clip_robust,
    "block_fix_corr_clip_robust": make_block_fix_corr_clip_robust,
    "block_fix_corr_shift_clip_robust": make_block_fix_corr_shift_clip_robust,
}
