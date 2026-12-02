"""Feature selection / dimensionality reduction (owner: Farah). Used as the "select" step.

Same single-row constraint as preprocessing: everything is fitted on training data and
applied row-by-row at inference.

Registry ``SELECTORS``: name -> factory(**params). The name goes into configs/final.yaml and
into the ``selector`` column of results/experiments.csv.

TODO (Farah, member 3). Workload items in this file:
- Filtering (4 h): near-zero variance + highly correlated features ("variance", "corr")
  -> report the feature count before/after each filter
- MI / model-importance selection (5 h): MI k sweep (k = 25, 50, 100, 200, 300, all) plus
  model-importance selection (SelectFromModel on RF/LightGBM importances, to add); keep
  features whose ranking is stable across both devices (rank per group, intersect)
  -> selector + ranked list
- PCA / LDA projection comparison (4 h): PCA variance sweep vs LDA -> comparison table
- Accuracy-vs-runtime study (4 h): plot number of features vs accuracy vs ms/sample from
  results/experiments.csv (n_features_selected, infer_ms_per_sample columns;
  experiments/make_report_tables.py) -> report figure
"""
from __future__ import annotations

from functools import partial

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import (SelectKBest, SelectorMixin, VarianceThreshold,
                                       f_classif, mutual_info_classif)
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted, validate_data

from src.config import get_seed


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """Greedy filter: walk features left to right, keep one only if its |Pearson r| with
    every already-kept feature is <= ``threshold``."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        keep: list[int] = []
        for j in range(X.shape[1]):
            if not keep or corr[j, keep].max() <= self.threshold:
                keep.append(j)
        mask = np.zeros(X.shape[1], dtype=bool)
        mask[keep] = True
        self.support_ = mask
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_


def make_none(**_):
    return "passthrough"


def make_variance(threshold: float = 0.0):
    return VarianceThreshold(threshold=threshold)


def make_corr(threshold: float = 0.95):
    return CorrelationFilter(threshold=threshold)


def make_kbest_f(k: int = 100):
    return SelectKBest(f_classif, k=k)


def make_mi_kbest(k: int = 100, random_state: int | None = None):
    rs = get_seed() if random_state is None else random_state
    return SelectKBest(partial(mutual_info_classif, random_state=rs), k=k)


def make_pca(n_components=0.95, whiten: bool = False, random_state: int | None = None):
    rs = get_seed() if random_state is None else random_state
    return PCA(n_components=n_components, whiten=whiten, random_state=rs)


def make_lda(n_components: int = 5):
    return LinearDiscriminantAnalysis(n_components=n_components)


SELECTORS = {
    "none": make_none,
    "variance": make_variance,
    "corr": make_corr,
    "kbest_f": make_kbest_f,
    "mi_kbest": make_mi_kbest,
    "pca": make_pca,
    "lda": make_lda,
}
