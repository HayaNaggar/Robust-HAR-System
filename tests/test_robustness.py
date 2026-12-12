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


@pytest.mark.parametrize("name", ["block_fix_clip_robust", "block_fix_corr_clip_robust",
                                  "block_fix_corr_shift_clip_robust"])
def test_preprocessors_survive_broken_values(X561, name):
    from src.preprocess import PREPROCESSORS
    step = PREPROCESSORS[name]().fit(X561)
    broken = X561[:3].copy()
    broken[0, 5], broken[1, 300], broken[2, 400] = np.nan, np.inf, -np.inf
    assert np.isfinite(step.transform(broken)).all()


def test_offset_corrector_removes_offset_anywhere_single_row():
    from src.preprocess import BlockOffsetCorrector
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(400, 360))
    corr = BlockOffsetCorrector().fit(X)
    row = X[:1].copy()
    damaged = row.copy()
    damaged[:, 200:260] += 15.0                     # an offset block the block fix knows nothing about
    out = corr.transform(damaged)
    assert out.shape == (1, 360)
    assert np.abs(out[:, 200:260] - row[:, 200:260]).mean() < 1.0
    np.testing.assert_allclose(out[:, :200], row[:, :200])   # untouched columns stay untouched
    np.testing.assert_allclose(corr.transform(row), row)     # clean row: nothing flagged


def test_fit_preprocess_on_original_uses_clean_statistics(small_arrays):
    X, y = small_arrays[:2]
    aug = {"n_copies": 2, "mode": "wide", "block_params": {"offset_max": 30},
           "fit_preprocess_on_original": True}
    est = build_pipeline("block_fix_corr_clip_robust", "none", {"name": "logreg", "params": {}},
                         augment=aug).fit(X, y)
    pre = unwrap(est).named_steps["preprocess"]
    ref = clone(pre).fit(X)                           # same step fitted on the original rows only
    np.testing.assert_allclose(pre.named_steps["clip"].upper_, ref.named_steps["clip"].upper_)
    assert est.predict(X[:1]).shape == (1,)


@pytest.mark.parametrize("shift", [0.5, -0.3, 3.0])
def test_row_shift_is_removed_single_row(X561, shift):
    """A constant shift of the whole row, inside or outside the normal range, has no effect."""
    from src.preprocess import RowShiftRemover

    pre = Pipeline([("fix", BlockCenterDrop()), ("shift", RowShiftRemover())]).fit(X561)
    row = X561[:1]
    np.testing.assert_allclose(pre.transform(row + shift), pre.transform(row), atol=1e-9)


def test_row_damage_hits_only_the_copies(X561):
    y = np.arange(12) % 6
    kw = dict(n_copies=2, mode="wide", random_state=1)
    plain, _ = augment_dataset(X561, y, **kw)
    shifted, _ = augment_dataset(X561, y, row_params={"shift_p": 1.0, "noise_p": 0.0}, **kw)
    np.testing.assert_array_equal(shifted[:12], plain[:12])  # originals untouched
    diff = (shifted[12:] - plain[12:]).astype(np.float64)
    assert (np.ptp(diff, axis=1) < 1e-4).all(), "one constant shift per row"
    assert (np.abs(diff) <= 1.0 + 1e-4).all() and len(np.unique(diff[:, 0].round(3))) > 5
