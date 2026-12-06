"""SVM family (owner: Haya, member 2): linear SVM and RBF SVM.

Workload (Haya): "SVM family: linear & RBF, grid/random search on C, gamma -> Tuned SVM +
results table" (8 h). Done in experiments/run_svm.py: grid under both protocols ->
results/svm_grid.csv (report hyperparameter table), tuned rows -> results/experiments.csv,
RBF C x gamma heatmaps -> results/figures/svm_rbf_grid_*.png.

TODO (Haya):
- re-run run_svm.py once Asmahan's final preprocessing lands (block_centre is provisional)
- decide with the team how to select (stratified vs LODO; docs/DECISIONS.md D6)
- only if the final ensemble needs predict_proba: probability=True (slows fit)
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


# Searched by experiments/run_svm.py. After StandardScaler on 561 features, gamma="scale"
# is ~1/561 = 1.8e-3. Wide kernels (small gamma) matter: under LODO a narrow RBF
# (gamma=1e-3) collapses to ~0.47 while gamma=1e-4 reaches ~0.85, although stratified CV
# prefers 1e-3. So the grid goes down to 1e-5.
SVM_LINEAR_GRID = {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]}
SVM_RBF_GRID = {"model__C": [0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2]}

MODELS = {
    "svm_linear": (make_svm_linear, SVM_LINEAR_GRID),
    "svm_rbf": (make_svm_rbf, SVM_RBF_GRID),
}
