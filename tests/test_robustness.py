"""Block offset fix (src.preprocess.BlockCenterDrop) and block augmentation (src.augment)."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.augment import augment_dataset, simulate_block_damage
from src.pipeline import build_pipeline, unwrap
from src.preprocess import BlockCenterDrop


@pytest.fixture
def X561():
    return np.random.default_rng(0).uniform(-1, 1, size=(12, 561))


@pytest.mark.parametrize("offset", [12.5, -7.0, 100.0])
def test_block_fix_cancels_any_offset(X561, offset):
    shifted = X561.copy()
    shifted[:, 15:136] += offset
    fix = BlockCenterDrop().fit(X561)
    out = fix.transform(X561)
    assert out.shape == (12, 360)
    np.testing.assert_allclose(fix.transform(shifted), out, atol=1e-9)


def test_block_fix_ignores_noise_columns_and_input_is_untouched(X561):
    noisy = X561.copy()
    noisy[:, 65:266] += 50.0
    before = noisy.copy()
    fix = BlockCenterDrop().fit(X561)
    np.testing.assert_allclose(fix.transform(noisy), fix.transform(X561), atol=1e-9)
    np.testing.assert_array_equal(noisy, before)


def test_block_damage_is_contiguous_and_copies():
    X = np.zeros((30, 561))
    out = simulate_block_damage(X, np.random.default_rng(0), block_noise_max=0.0, drift_max=0.0, p=1.0)
    assert (X == 0).all()
    starts = set()
    for row in out:
        hit = np.flatnonzero(row)
        assert 40 <= len(hit) <= 200 and hit[-1] - hit[0] + 1 == len(hit)
        assert np.ptp(row[hit]) == 0, "one shared offset per block"
        starts.add(int(hit[0]))
    assert len(starts) > 5, "position must vary between rows"


def test_block_augment_is_seeded_and_keeps_labels(X561):
    y = np.arange(12) % 6
    Xa, ya = augment_dataset(X561, y, n_copies=2, mode="block", random_state=1)
    Xb, _ = augment_dataset(X561, y, n_copies=2, mode="block", random_state=1)
    np.testing.assert_array_equal(Xa, Xb)
    np.testing.assert_array_equal(ya, np.tile(y, 3))
    np.testing.assert_allclose(Xa[:12], X561, rtol=1e-5)
    with pytest.raises(ValueError, match="mode"):
        augment_dataset(X561, y, mode="typo")


def test_block_augment_through_build_pipeline(small_arrays):
    X, y, _ = small_arrays
    est = clone(build_pipeline("block_fix_standard", "none", "logreg",
                               augment={"n_copies": 1, "mode": "block", "block_params": {"p": 0.5}}))
    est.fit(X, y)
    assert isinstance(unwrap(est), Pipeline)
    assert est.predict(X[:1]).shape == (1,)


def test_wide_augment_alternates_and_is_seeded(X561):
    y = np.arange(12) % 6
    Xa, ya = augment_dataset(X561, y, n_copies=4, mode="wide", random_state=3)
    Xb, _ = augment_dataset(X561, y, n_copies=4, mode="wide", random_state=3)
    np.testing.assert_array_equal(Xa, Xb)
    np.testing.assert_array_equal(ya, np.tile(y, 5))
    assert Xa.shape == (60, 561) and np.isfinite(Xa).all()
    np.testing.assert_allclose(Xa[:12], X561, rtol=1e-5)
    assert all(not np.allclose(Xa[12 * k:12 * (k + 1)], X561) for k in range(1, 5))


def test_final_preprocessor_survives_broken_values(X561):
    from src.preprocess import PREPROCESSORS
    step = PREPROCESSORS["block_fix_clip_robust"]().fit(X561)
    broken = X561[:3].copy()
    broken[0, 5], broken[1, 300], broken[2, 400] = np.nan, np.inf, -np.inf
    out = step.transform(broken)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(step.transform(X561[3:6]), step.transform(X561)[3:6])
