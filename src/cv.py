"""Shared cross-validation protocol (owner: Haya). Same for everyone, see docs/CONTRACTS.md section 4.

Protocols
---------
- ``lodo``: leave-one-device-out. Train on every group but one, test on the held-out group,
  once per group. This is the HEADLINE robustness number (test devices are unseen).
- ``stratified``: StratifiedKFold(5) on pooled data. Use it for tuning only.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from threadpoolctl import threadpool_limits

from src.config import cv_config
from src.pipeline import n_features_after_preprocessing, optimise_for_single_row

PROTOCOLS = ("lodo", "stratified")


def get_splits(protocol: str, X, y, groups, n_splits: int | None = None,
               seed: int | None = None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return ``[(fold_name, train_idx, test_idx), ...]`` for a protocol."""
    cfg = cv_config()
    seed = cfg["seed"] if seed is None else seed
    groups = np.asarray(groups)
    if protocol == "lodo":
        uniq = np.unique(groups)
        if len(uniq) < 2:
            raise ValueError(
                f"LODO needs >= 2 groups, got {uniq.tolist()}. Both Device_A and Device_B must "
                "be present (see data/README.md).")
        return [(f"test={groups[te][0]}", tr, te)
                for tr, te in LeaveOneGroupOut().split(X, y, groups)]
    if protocol == "stratified":
        k = n_splits or cfg["cv"]["stratified_folds"]
        skf = StratifiedKFold(n_splits=k, shuffle=cfg["cv"].get("shuffle", True), random_state=seed)
        return [(f"fold{i}", tr, te) for i, (tr, te) in enumerate(skf.split(X, y))]
    raise ValueError(f"Unknown protocol {protocol!r}; choose from {PROTOCOLS}")


def time_single_rows(fitted, X_rows: np.ndarray) -> np.ndarray:
    """Predict one row at a time like infer.py and return per-row latency in ms.

    Runs with every BLAS/OpenMP pool limited to 1 thread, like the Dockerfile
    (OMP_NUM_THREADS=1), so laptop timings match the graded container."""
    if len(X_rows) == 0:
        return np.array([])
    out = np.empty(len(X_rows))
    with threadpool_limits(limits=1):
        fitted.predict(X_rows[:1])  # warm-up (infer.py also warms up before its loop)
        for i in range(len(X_rows)):
            row = X_rows[i:i + 1]
            t0 = time.perf_counter()
            fitted.predict(row)
            out[i] = (time.perf_counter() - t0) * 1000.0
    return out


def evaluate(pipeline, X, y, groups, protocol: str = "lodo", seed: int | None = None,
             timing_rows: int | None = None, n_splits: int | None = None,
             return_predictions: bool = False, verbose: bool = False,
             fold_callback=None) -> dict:
    """Run ``protocol`` on an UNFITTED estimator and return a metrics dict.

    Keys: protocol, n_folds, accuracy (mean over folds), accuracy_std, macro_f1 (mean over
    folds), fold_scores (list of dicts), per_device_accuracy (out-of-fold, per group),
    infer_ms_per_sample (mean of one-row predicts on a fixed subset of the last fold's test
    rows), infer_ms_p95, fit_time_s (mean per fold), n_features_selected.
    With ``return_predictions=True`` also ``oof_pred`` (out-of-fold prediction for every row).
    ``fold_callback(fitted, X_test, y_test)``, if given, runs after every fold on that fold's
    fitted model; its return values are collected in ``fold_extra`` (fold name -> value). Used by
    src/robustness.py so extra tests reuse the same fit.
    """
    cfg = cv_config()
    seed = cfg["seed"] if seed is None else seed
    timing_rows = cfg["cv"]["timing_rows"] if timing_rows is None else timing_rows
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups).astype(str)

    splits = get_splits(protocol, X, y, groups, n_splits=n_splits, seed=seed)
    oof = np.full(len(y), -1, dtype=np.int64)
    fold_scores, fit_times, fold_extra = [], [], {}
    fitted = None
    test_idx_last = None
    for name, tr, te in splits:
        est = clone(pipeline)
        t0 = time.perf_counter()
        est.fit(X[tr], y[tr])
        fit_times.append(time.perf_counter() - t0)
        pred = np.asarray(est.predict(X[te])).astype(np.int64)
        oof[te] = pred
        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro")
        fold_scores.append({"fold": name, "n_train": int(len(tr)), "n_test": int(len(te)),
                            "accuracy": round(float(acc), 5), "macro_f1": round(float(f1), 5)})
        if verbose:
            print(f"  [{protocol}] {name}: acc={acc:.4f} macro_f1={f1:.4f} "
                  f"fit={fit_times[-1]:.1f}s")
        if fold_callback is not None:
            fold_extra[name] = fold_callback(est, X[te], y[te])
        fitted, test_idx_last = est, te

    per_device = {}
    for g in np.unique(groups):
        m = groups == g
        per_device[str(g)] = round(float(accuracy_score(y[m], oof[m])), 5)

    optimise_for_single_row(fitted)
    rng = np.random.default_rng(seed)
    k = min(timing_rows, len(test_idx_last))
    sub = np.sort(rng.choice(test_idx_last, size=k, replace=False))
    lat = time_single_rows(fitted, X[sub])

    accs = [f["accuracy"] for f in fold_scores]
    out = {
        "protocol": protocol,
        "n_folds": len(splits),
        "accuracy": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1": float(np.mean([f["macro_f1"] for f in fold_scores])),
        "fold_scores": fold_scores,
        "per_device_accuracy": per_device,
        "infer_ms_per_sample": float(lat.mean()) if len(lat) else float("nan"),
        "infer_ms_p95": float(np.percentile(lat, 95)) if len(lat) else float("nan"),
        "fit_time_s": float(np.mean(fit_times)),
        "n_features_selected": n_features_after_preprocessing(fitted, X[:1]),
    }
    if fold_callback is not None:
        out["fold_extra"] = fold_extra
    if return_predictions:
        out["oof_pred"] = oof
    return out
