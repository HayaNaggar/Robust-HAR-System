"""Preprocessing transformers (owner: Asmahan). Used as the "preprocess" pipeline step.

**CONSTRAINT (docs/CONTRACTS.md): everything here must be a fitted transformer that works on a
SINGLE ROW at inference time. The test devices are unseen, so no per-device statistics may be
needed at test time.** Statistics learned in ``fit`` (pooled over training devices) are fine;
statistics computed within one row (per-sample normalisation) are fine.

Each registry entry is ``name -> factory(**params)``; the name is what goes into
configs/final.yaml and into the ``preprocess`` column of results/experiments.csv.

TODO (Asmahan, member 1). Workload items in this file:
- Calibration-offset handling (7 h): per-sample / per-device standardisation, mean removal
  -> transformer + comparison.
  * current data: columns 15-135 carry a +12.5 offset on Device_A; columns 65-265 carry noise
    on BOTH devices whose level follows the class label (a shortcut that LODO cannot expose).
    ``BlockCenterDrop`` (registry names ``block_fix*``) handles both. It only knows these
    blocks, so pair it with block augmentation (src/augment.py) for unseen devices
  * per-device standardisation is allowed as a TRAINING-ONLY step; the test-time path must
    stay single-row (docs/CONTRACTS.md section 2)
- Robust scaling + outliers (5 h): RobustScaler, QuantileTransformer, outlier
  detection/clipping -> transformer + comparison (watch per-row latency)
- Package preprocessing as one Pipeline step used by everyone and by infer.py (3 h): every
  final option registered in PREPROCESSORS and passing tests/test_pipeline_contract.py
- comparison/ablation: experiments/ablation_scaling.py (none / standard / robust /
  clip+robust / per-sample) under LODO, logged to results/experiments.csv; this becomes
  the robustness ablation table in the report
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
    return BlockCenterDrop()


def make_block_fix_standard():
    return Pipeline([("fix", BlockCenterDrop()), ("scale", StandardScaler())])


def make_block_fix_robust():
    return Pipeline([("fix", BlockCenterDrop()), ("scale", RobustScaler())])


def make_block_fix_clip_robust(lower_q: float = 0.005, upper_q: float = 0.995):
    return Pipeline([("fix", BlockCenterDrop()), ("clip", QuantileClipper(lower_q, upper_q)),
                     ("scale", RobustScaler())])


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
}
