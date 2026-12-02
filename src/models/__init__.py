"""Model registry (shared). CONTRACT, docs/CONTRACTS.md section 3:

    REGISTRY[name] = (factory, param_grid)

- ``factory(random_state=None, **params)`` returns an UNFITTED estimator; ``random_state``
  defaults to the seed in configs/cv.yaml.
- ``param_grid`` is a dict for GridSearchCV/RandomizedSearchCV over the MODEL step, so keys
  are prefixed ``model__`` (use it directly on a build_pipeline() Pipeline).
- ``FAMILY[name]`` is the family file the model lives in (goes into experiments.csv).

Owners only edit their own family file. Each family file exposes ``MODELS = {name: (factory,
grid)}``; this module merges them. Optional dependencies (xgboost, lightgbm, torch) are
skipped with a warning if they are not installed.
"""
from __future__ import annotations

import importlib
import warnings
from typing import Callable

REGISTRY: dict[str, tuple[Callable, dict]] = {}
FAMILY: dict[str, str] = {}

_FAMILY_MODULES = ("svm", "linear", "trees", "nn")

for _fam in _FAMILY_MODULES:
    try:
        _mod = importlib.import_module(f"{__name__}.{_fam}")
    except ImportError as _e:  # e.g. torch missing
        warnings.warn(f"Model family {_fam!r} unavailable: {_e}", stacklevel=1)
        continue
    for _name, _entry in _mod.MODELS.items():
        if _name in REGISTRY:
            raise KeyError(f"Duplicate model name {_name!r} in family {_fam!r}")
        REGISTRY[_name] = _entry
        FAMILY[_name] = _fam


def get_model(name: str, **params):
    """Convenience: build an unfitted estimator from the registry."""
    if name not in REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Available: {sorted(REGISTRY)}")
    return REGISTRY[name][0](**params)
