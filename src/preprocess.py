"""Preprocessing transformers (owner: Asmahan). Used as the "preprocess" pipeline step.

**CONSTRAINT (docs/CONTRACTS.md): everything here must be a fitted transformer that works on a
SINGLE ROW at inference time. The test devices are unseen, so no per-device statistics may be
needed at test time.** Statistics learned in ``fit`` (pooled over training devices) are fine;
statistics computed within one row (per-sample normalisation) are fine.

Each registry entry is ``name -> factory(**params)``; the name is what goes into
configs/final.yaml and into the ``preprocess`` column of results/experiments.csv.

TODO (Asmahan):
- columns 0-100 carry a large constant offset that changes across devices (docs/DATA.md):
  try offset-invariant handling for that block (per-sample centring of the block, dropping
  the block's level information, or per-sample z-score of the block only)
- per-device standardisation as a TRAINING-ONLY step (standardise each training device
  separately before fitting) plus a single-row-compatible equivalent at test time
- outlier handling: compare quantile clipping vs winsorising vs IsolationForest filtering
  of training rows
- QuantileTransformer / PowerTransformer comparison (watch per-row latency)
- ablation study experiments/ablation_scaling.py: none / standard / robust / clip+robust /
  per-sample, all under LODO, logged to results/experiments.csv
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


PREPROCESSORS = {
    "none": make_none,
    "standard": make_standard,
    "robust": make_robust,
    "clip_standard": make_clip_standard,
    "clip_robust": make_clip_robust,
    "per_sample": make_per_sample,
}
