"""Pipeline construction (shared; changes need 2 reviewers). CONTRACT, docs/CONTRACTS.md section 2:

    Pipeline([("preprocess", ...), ("select", ...), ("model", ...)])

Any step may be "passthrough". Steps may be given as estimator objects, as registry names
(str), or as ``{"name": ..., "params": {...}}`` dicts:

    build_pipeline("standard", "none", "logreg")
    build_pipeline(RobustScaler(), {"name": "mi_kbest", "params": {"k": 150}}, "svm_rbf")
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

STEP_NAMES = ("preprocess", "select", "model")


def _resolve(spec: Any, registry: dict, kind: str):
    if spec is None or spec == "passthrough":
        return "passthrough"
    if isinstance(spec, str):
        spec = {"name": spec, "params": {}}
    if isinstance(spec, dict):
        name, params = spec["name"], spec.get("params") or {}
        if name not in registry:
            raise KeyError(f"Unknown {kind} {name!r}. Available: {sorted(registry)}")
        entry = registry[name]
        factory = entry[0] if isinstance(entry, tuple) else entry
        return factory(**params)
    return spec  # already an estimator


def build_pipeline(preprocess: Any = "passthrough", select: Any = "passthrough",
                   model: Any = None, augment: dict | None = None):
    """Return the 3-step Pipeline (or an AugmentWrapper around it if ``augment`` is given)."""
    from src.features import SELECTORS
    from src.models import REGISTRY
    from src.preprocess import PREPROCESSORS

    if model is None:
        raise ValueError("build_pipeline needs a model")
    pipe = Pipeline([
        ("preprocess", _resolve(preprocess, PREPROCESSORS, "preprocessor")),
        ("select", _resolve(select, SELECTORS, "selector")),
        ("model", _resolve(model, REGISTRY, "model")),
    ])
    if augment:
        from src.augment import AugmentWrapper
        return AugmentWrapper(pipe, **augment)
    return pipe


def build_from_config(cfg: dict):
    """Build from a configs/final.yaml-style dict (keys preprocess/select/model/augment)."""
    return build_pipeline(cfg.get("preprocess"), cfg.get("select"), cfg["model"],
                          augment=cfg.get("augment"))


def unwrap(estimator):
    """Return the fitted inner Pipeline if ``estimator`` is an AugmentWrapper."""
    return getattr(estimator, "estimator_", estimator)


def optimise_for_single_row(estimator):
    """Set every ``n_jobs`` parameter to 1 (in place). Parallel predict on ONE row is slower
    than serial because of thread start-up cost. Called by train.py and cv.evaluate."""
    est = unwrap(estimator)
    try:
        keys = [k for k in est.get_params(deep=True) if k == "n_jobs" or k.endswith("__n_jobs")]
    except Exception:  # noqa: BLE001 - estimators without get_params
        return estimator
    for k in keys:
        try:
            est.set_params(**{k: 1})
        except Exception:  # noqa: BLE001
            pass
    return estimator


def n_features_after_preprocessing(fitted, x_row: np.ndarray) -> int | None:
    """Number of features reaching the model step (for the accuracy-vs-runtime study)."""
    est = unwrap(fitted)
    if not isinstance(est, Pipeline):
        return None
    try:
        return int(est[:-1].transform(x_row).shape[1])
    except Exception:  # noqa: BLE001
        return None
