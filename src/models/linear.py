"""Linear / statistical family (owner: Asmahan, member 1): Logistic Regression, LDA, QDA, KNN.

TODO (Asmahan). Workload: "Linear family: Logistic Regression, LDA/QDA, KNN -> Tuned models
+ results table" (7 h). Tune with the stratified protocol, report under LODO, log to
results/experiments.csv:
- LogReg: C sweep, L1 vs L2 (L1 doubles as feature selection, compare with Farah's selectors)
- LDA: shrinkage "auto" vs fixed; LDA is also a strong, very fast baseline for the runtime axis
- QDA: singular covariances with 561 features; sweep shrinkage, or use after PCA/LDA
- KNN: k and distance weighting; predict time grows with the training-set size, so measure it
"""
from __future__ import annotations

from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.config import get_seed


def make_logreg(random_state: int | None = None, C: float = 1.0, max_iter: int = 2000, **params):
    rs = get_seed() if random_state is None else random_state
    return LogisticRegression(C=C, max_iter=max_iter, random_state=rs, **params)


def make_lda(random_state: int | None = None, solver: str = "lsqr", shrinkage="auto", **params):
    # deterministic, so random_state is accepted for a uniform factory signature only
    return LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage, **params)


def make_qda(random_state: int | None = None, solver: str = "eigen", shrinkage="auto", **params):
    # sklearn>=1.9: the default 'svd' solver refuses classes with fewer rows than features
    # (our case: ~600 rows/class vs 561 features), so use the shrinkage-regularised 'eigen' solver.
    return QuadraticDiscriminantAnalysis(solver=solver, shrinkage=shrinkage, **params)


def make_knn(random_state: int | None = None, n_neighbors: int = 5, weights: str = "distance", **params):
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, **params)


LOGREG_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}
LDA_GRID = {"model__shrinkage": ["auto", 0.1, 0.5]}
QDA_GRID = {"model__shrinkage": ["auto", 0.1, 0.5, 0.9]}
KNN_GRID = {"model__n_neighbors": [3, 5, 9, 15], "model__weights": ["uniform", "distance"]}

MODELS = {
    "logreg": (make_logreg, LOGREG_GRID),
    "lda": (make_lda, LDA_GRID),
    "qda": (make_qda, QDA_GRID),
    "knn": (make_knn, KNN_GRID),
}
