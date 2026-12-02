"""SVM family (owner: Haya): linear SVM and RBF SVM.

TODO (Haya):
- tune C (linear) and C x gamma (RBF) with the stratified protocol, report under LODO
- class_weight="balanced" vs None (Eval has fewer Walking Downstairs samples)
- runtime: RBF predict cost grows with the number of support vectors; record
  infer_ms_per_sample and n_support_ for the accuracy-vs-runtime study
- probability calibration only if an ensemble needs predict_proba (it slows fit)
"""
from __future__ import annotations

from sklearn.svm import SVC, LinearSVC

from src.config import get_seed


def make_svm_linear(random_state: int | None = None, C: float = 1.0, max_iter: int = 5000, **params):
    rs = get_seed() if random_state is None else random_state
    return LinearSVC(C=C, max_iter=max_iter, random_state=rs, **params)


def make_svm_rbf(random_state: int | None = None, C: float = 10.0, gamma="scale", **params):
    rs = get_seed() if random_state is None else random_state
    return SVC(kernel="rbf", C=C, gamma=gamma, random_state=rs, **params)


SVM_LINEAR_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}
SVM_RBF_GRID = {"model__C": [1.0, 10.0, 100.0], "model__gamma": ["scale", 1e-3, 1e-2]}

MODELS = {
    "svm_linear": (make_svm_linear, SVM_LINEAR_GRID),
    "svm_rbf": (make_svm_rbf, SVM_RBF_GRID),
}
