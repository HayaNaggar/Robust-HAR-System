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
  * columns 0-100 carry a calibration offset (docs/DATA.md, notebooks/HA_01_eda.ipynb).
    NOTE: the EDA numbers there (per-sample CENTRING of the block raising LogReg LODO from
    0.761 to ~0.917, z-scoring collapsing to ~0.36) came from the discarded archive
    (Device_B vs Eval) and must be re-checked on the current Device_A/Device_B data. Add a
    with_std=False option to PerSampleStandardizer, register it (columns=range(101)), and
    run it in the ablation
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
