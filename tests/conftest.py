"""Shared fixtures. Tests NEVER need the real data: they build a synthetic dataset with the
same on-disk layout (src/synthetic.py). Tests on real data are skipped when it is absent."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.data import data_root  # noqa: E402
from src.synthetic import make_synthetic_arrays, make_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    """Device_A + Device_B (15 rows/class each) + Eval (4 rows/class), 561 features."""
    return make_synthetic_dataset(tmp_path_factory.mktemp("har_data"), n_per_class=15,
                                  n_eval_per_class=4, seed=0)


@pytest.fixture(scope="session")
def small_arrays():
    """In-memory (180, 150) dataset with two groups, for fast model/pipeline contract tests."""
    import numpy as np
    Xa, ya, ga = make_synthetic_arrays(15, 150, group="Device_A", offset=10.0, seed=1)
    Xb, yb, gb = make_synthetic_arrays(15, 150, group="Device_B", offset=9.0, gain=1.3, seed=2)
    return np.vstack([Xa, Xb]), np.concatenate([ya, yb]), np.concatenate([ga, gb])


def real_data_available() -> bool:
    root = data_root()
    return (root / "student_realease").is_dir()


requires_real_data = pytest.mark.skipif(not real_data_available(),
                                        reason="real dataset not extracted under data/raw")
