# Copied unchanged from branch ruaa-trial (commit 26d0853, by Ruaa) for experiments/compare_ruaa_hybrid.py.
# Only the import lines were redirected to this folder. Do not edit; merge her branch instead.
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

class BlockOffsetCorrector(TransformerMixin, BaseEstimator):
    """Generic, position-free offset repair for ONE row at a time (does not need to know where
    a device is damaged).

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


