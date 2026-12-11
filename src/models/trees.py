"""Tree ensembles (owner: Farah): RandomForest, ExtraTrees, XGBoost, LightGBM.

xgboost / lightgbm are optional imports: if one is missing its models are simply not
registered (a warning is printed) so the rest of the repo keeps working.

TODO (Farah, member 3). Workload: "Tree family: Random Forest, XGBoost / LightGBM tuning ->
Tuned models + results table" (10 h). Tune with stratified, report under LODO, log to
results/experiments.csv:
- RF: n_estimators x max_depth vs per-row latency. Baseline RF is the WORST under LODO
  (0.62) although it is the best stratified (0.97); find out why (axis-aligned splits on
  the offset block 0-100?)
- XGBoost / LightGBM: learning_rate x n_estimators x max_depth/num_leaves with early stopping
  on a stratified validation split
- feature importances -> model-importance selection in src/features.py
- single-row latency: n_jobs is forced to 1 at inference (src.pipeline.optimise_for_single_row);
  for LightGBM/XGBoost also compare predict on numpy vs the native booster
"""
from __future__ import annotations

import warnings

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.config import get_seed


def make_rf(random_state: int | None = None, n_estimators: int = 100, n_jobs: int = -1, **params):
    rs = get_seed() if random_state is None else random_state
    return RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=rs, **params)


def make_extratrees(random_state: int | None = None, n_estimators: int = 100, n_jobs: int = -1,
                    **params):
    """Extremely randomised trees: like RF, but each split point is drawn at random (then the
    best of those random splits is kept), so decisions depend less on exact thresholds."""
    rs = get_seed() if random_state is None else random_state
    return ExtraTreesClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=rs, **params)


RF_GRID = {"model__n_estimators": [100, 300], "model__max_depth": [None, 20, 10],
           "model__min_samples_leaf": [1, 3]}
EXTRATREES_GRID = RF_GRID

MODELS = {"rf": (make_rf, RF_GRID), "extratrees": (make_extratrees, EXTRATREES_GRID)}

try:
    from xgboost import XGBClassifier

    def make_xgb(random_state: int | None = None, n_estimators: int = 300, max_depth: int = 6,
                 learning_rate: float = 0.1, n_jobs: int = -1, **params):
        rs = get_seed() if random_state is None else random_state
        return XGBClassifier(n_estimators=n_estimators, max_depth=max_depth,
                             learning_rate=learning_rate, tree_method="hist", n_jobs=n_jobs,
                             random_state=rs, eval_metric="mlogloss", **params)

    XGB_GRID = {"model__n_estimators": [200, 500], "model__max_depth": [4, 6, 8],
                "model__learning_rate": [0.05, 0.1]}
    MODELS["xgb"] = (make_xgb, XGB_GRID)
except ImportError as e:  # pragma: no cover
    warnings.warn(f"xgboost not installed, 'xgb' not registered: {e}", stacklevel=1)

try:
    from lightgbm import LGBMClassifier

    def make_lgbm(random_state: int | None = None, n_estimators: int = 300,
                  learning_rate: float = 0.05, num_leaves: int = 31, n_jobs: int = -1, **params):
        rs = get_seed() if random_state is None else random_state
        return LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                              num_leaves=num_leaves, n_jobs=n_jobs, random_state=rs,
                              verbose=-1, **params)

    LGBM_GRID = {"model__n_estimators": [200, 500], "model__num_leaves": [15, 31, 63],
                 "model__learning_rate": [0.03, 0.1]}
    MODELS["lgbm"] = (make_lgbm, LGBM_GRID)
except ImportError as e:  # pragma: no cover
    warnings.warn(f"lightgbm not installed, 'lgbm' not registered: {e}", stacklevel=1)
