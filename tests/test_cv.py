import json

import numpy as np
import pytest

from src.cv import evaluate, get_splits
from src.data import load_all
from src.pipeline import build_pipeline
from src.results_log import COLUMNS, append_result, load_results


def test_lodo_holds_out_each_group_once(synthetic_root):
    X, y, groups, _ = load_all(synthetic_root)
    splits = get_splits("lodo", X, y, groups)
    assert len(splits) == 2
    held = []
    for name, tr, te in splits:
        assert len(set(groups[te])) == 1, "test fold must be exactly one group"
        assert groups[te][0] not in set(groups[tr]), "held-out group leaked into training"
        held.append(groups[te][0])
    assert sorted(held) == sorted(set(groups))


def test_lodo_needs_two_groups(small_arrays):
    X, y, _ = small_arrays
    with pytest.raises(ValueError, match="LODO needs"):
        get_splits("lodo", X, y, np.full(len(y), "Device_B"))


def test_stratified_is_seeded_and_partitions(small_arrays):
    X, y, g = small_arrays
    a = get_splits("stratified", X, y, g)
    b = get_splits("stratified", X, y, g)
    assert len(a) == 5
    assert all(np.array_equal(x[2], z[2]) for x, z in zip(a, b))
    assert np.array_equal(np.sort(np.concatenate([s[2] for s in a])), np.arange(len(y)))


@pytest.mark.parametrize("protocol", ["lodo", "stratified"])
def test_evaluate_returns_contract_keys(small_arrays, protocol):
    X, y, g = small_arrays
    m = evaluate(build_pipeline("standard", "none", "logreg"), X, y, g, protocol=protocol,
                 timing_rows=10, return_predictions=True)
    for k in ["accuracy", "accuracy_std", "macro_f1", "fold_scores", "per_device_accuracy",
              "infer_ms_per_sample", "fit_time_s", "n_features_selected", "oof_pred"]:
        assert k in m
    assert 0 <= m["accuracy"] <= 1 and m["infer_ms_per_sample"] > 0
    assert set(m["per_device_accuracy"]) == {"Device_A", "Device_B"}
    assert (m["oof_pred"] >= 0).all()


def test_results_log_roundtrip(tmp_path, small_arrays):
    X, y, g = small_arrays
    m = evaluate(build_pipeline("standard", "none", "lda"), X, y, g, protocol="lodo", timing_rows=5)
    path = tmp_path / "exp.csv"
    append_result("haya", "linear", "lda", "standard", "none", "lodo", m, {"C": 1}, notes="t", path=path)
    append_result("Ruaa", "linear", "lda", "standard", "none", "lodo", m, path=path)
    df = load_results(path)
    assert list(df.columns) == COLUMNS and len(df) == 2
    assert json.loads(df.loc[0, "per_device_accuracy"]).keys() == {"Device_A", "Device_B"}
    with pytest.raises(ValueError):
        append_result("someone", "linear", "lda", "standard", "none", "lodo", m, path=path)
