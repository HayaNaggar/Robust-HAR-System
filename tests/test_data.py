import warnings

import numpy as np
import pytest

from src.data import N_FEATURES, load_all, load_device
from src.sample_io import numeric_csv_files, read_sample_csv
from tests.conftest import requires_real_data


def test_load_all_contract(synthetic_root):
    X, y, groups, names = load_all(synthetic_root)
    assert X.dtype == np.float32 and X.ndim == 2 and X.shape[1] == N_FEATURES
    assert y.dtype == np.int64 and y.shape == (len(X),)
    assert groups.shape == (len(X),) and groups.dtype.kind == "U"
    assert set(groups) == {"Device_A", "Device_B"}
    assert set(np.unique(y)) <= set(range(6))
    assert names == [str(i) for i in range(N_FEATURES)]


def test_load_device(synthetic_root):
    X, y, names = load_device("Device_B", synthetic_root)
    assert X.shape == (90, N_FEATURES) and len(y) == 90 and "target" not in names


def test_missing_device_is_skipped_with_warning(synthetic_root):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, _, groups, _ = load_all(synthetic_root, devices=["Device_A", "Device_Z"])
    assert set(groups) == {"Device_A"}
    assert any("Device_Z" in str(x.message) for x in w)


def test_no_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            load_all(tmp_path)


def test_numeric_sort(tmp_path):
    for i in [1, 2, 10, 11, 3, 20]:
        (tmp_path / f"{i}.csv").write_text("0,1\n0.5,0.6\n")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.stem for p in numeric_csv_files(tmp_path)] == ["1", "2", "3", "10", "11", "20"]


@pytest.mark.parametrize("content,expected", [
    ("0,1,2\n0.5,1.5,2.5\n", [0.5, 1.5, 2.5]),           # index header (real format)
    ("a,b,c\n0.5,1.5,2.5\n", [0.5, 1.5, 2.5]),           # named header
    ("0.5,1.5,2.5\n", [0.5, 1.5, 2.5]),                  # no header
    ("0,1,2,target\n0.5,1.5,2.5,3\n", [0.5, 1.5, 2.5]),  # label column dropped
])
def test_read_sample_csv_formats(tmp_path, content, expected):
    p = tmp_path / "1.csv"
    p.write_text(content)
    out = read_sample_csv(p)
    assert out.dtype == np.float32 and out.shape == (1, 3)
    np.testing.assert_allclose(out[0], expected, rtol=1e-6)


@pytest.mark.parametrize("content,expected", [
    ("0,1,2\n0.5,1.5,2.5,\n", [0.5, 1.5, 2.5]),                # trailing comma
    ("0;1;2\n0.5;1.5;2.5\n", [0.5, 1.5, 2.5]),                 # semicolon separated
    (",0,1,2\n0,0.5,1.5,2.5\n", [0.5, 1.5, 2.5]),              # pandas index column first
    ("﻿0,1,2\n0.5,1.5,2.5\n", [0.5, 1.5, 2.5]),           # UTF-8 BOM
    ("0,1,2\n0.5,,2.5\n", [0.5, np.nan, 2.5]),                 # empty cell -> NaN
])
def test_read_sample_csv_messy_formats(tmp_path, content, expected):
    p = tmp_path / "1.csv"
    p.write_text(content, encoding="utf-8")
    out = read_sample_csv(p, n_features=3)
    assert out.shape == (1, 3)
    np.testing.assert_allclose(out[0], expected, rtol=1e-6)


@requires_real_data
def test_real_data_shape():
    X, y, groups, names = load_all()
    assert X.shape[1] == N_FEATURES == len(names)
    assert set(np.unique(y)) == set(range(6))
    assert "Device_B" in set(groups)
