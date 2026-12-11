"""Every registered model / preprocessor / selector must honour the shared contracts:
fit + predict through build_pipeline, single-row predict, joblib round-trip, and
row-by-row transforms identical to batch transforms (the infer.py situation)."""
import io

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from src.augment import AugmentWrapper
from src.features import SELECTORS
from src.models import FAMILY, REGISTRY
from src.pipeline import build_from_config, build_pipeline, unwrap
from src.preprocess import PREPROCESSORS


def test_registry_covers_all_families():
    assert set(FAMILY.values()) == {"svm", "linear", "trees", "nn"}
    for name, (factory, grid) in REGISTRY.items():
        assert callable(factory) and isinstance(grid, dict)
        assert all(k.startswith("model__") for k in grid), name


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_model_contract(name, small_arrays):
    X, y, _ = small_arrays
    pipe = build_pipeline("standard", "none", name)
    assert isinstance(pipe, Pipeline) and [s for s, _ in pipe.steps] == ["preprocess", "select", "model"]
    pipe.fit(X, y)
    pred = pipe.predict(X[:1])
    assert pred.shape == (1,) and int(pred[0]) in range(6)
    batch = pipe.predict(X[:20])
    assert set(np.unique(batch)) <= set(range(6))
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    buf.seek(0)
    np.testing.assert_array_equal(joblib.load(buf).predict(X[:20]), batch)


def test_factories_are_seeded():
    for name, (factory, _) in REGISTRY.items():
        est = factory()
        if "random_state" in est.get_params():
            assert est.get_params()["random_state"] is not None, name


@pytest.mark.parametrize("name", sorted(PREPROCESSORS))
def test_preprocessor_single_row(name, small_arrays):
    X, y, _ = small_arrays
    step = PREPROCESSORS[name]()
    if step == "passthrough":
        return
    step.fit(X, y)
    batch = step.transform(X[:8])
    rows = np.vstack([step.transform(X[i:i + 1]) for i in range(8)])
    np.testing.assert_allclose(rows, batch, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", sorted(SELECTORS))
def test_selector_single_row(name, small_arrays):
    X, y, _ = small_arrays
    Xs = PREPROCESSORS["standard"]().fit_transform(X)
    step = SELECTORS[name]()
    if step == "passthrough":
        return
    step.fit(Xs, y)
    batch = step.transform(Xs[:8])
    rows = np.vstack([step.transform(Xs[i:i + 1]) for i in range(8)])
    np.testing.assert_allclose(rows, batch, rtol=1e-4, atol=1e-5)
    assert batch.shape[1] <= Xs.shape[1]


def test_augment_wrapper_unwraps_to_pipeline(small_arrays):
    X, y, _ = small_arrays
    est = build_from_config({"preprocess": {"name": "standard"}, "select": {"name": "none"},
                             "model": {"name": "logreg"},
                             "augment": {"n_copies": 2, "gain_std": 0.1, "offset_std": 0.2}})
    assert isinstance(est, AugmentWrapper)
    est.fit(X, y)
    inner = unwrap(est)
    assert isinstance(inner, Pipeline)
    np.testing.assert_array_equal(inner.predict(X[:10]), est.predict(X[:10]))


def test_augment_fit_preprocess_on_original(small_arrays):
    """The preprocess step must see ONLY the original rows (clean statistics); the model is
    still trained on original + augmented rows."""
    X, y, _ = small_arrays
    aug = {"n_copies": 2, "mode": "block", "fit_preprocess_on_original": True}
    est = build_pipeline("standard", "none", "logreg", augment=aug).fit(X, y)
    inner = unwrap(est)
    np.testing.assert_allclose(inner.named_steps["preprocess"].mean_, X.astype(np.float64).mean(axis=0),
                               rtol=1e-6, atol=1e-6)
    assert inner.named_steps["model"].n_features_in_ == X.shape[1]
    np.testing.assert_array_equal(inner.predict(X[:10]), est.predict(X[:10]))
    joblib.load(io.BytesIO(_dumps(inner))).predict(X[:1])  # still one picklable Pipeline


def _dumps(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()
