#!/usr/bin/env python
"""Nested tuning of the final LightGBM pipeline, with no information from the test device.

    python experiments/tune_lgbm.py            # writes results/tuning_lgbm_*.csv
    python experiments/tune_lgbm.py --quick    # tiny grid, for a smoke test

Outer loop: LODO (train on one device, test on the other).
Inner loop, inside the training device only: 75 % to fit (augmented, mode "wide"), 25 % to
validate, clean and with block damage (experiments/ablation_robustness.SCENARIOS, seeds that
are not used anywhere else). Score = (clean + damaged) / 2.

Rules fixed BEFORE running:
- pick the highest inner score; among settings within 0.002 of it, the fastest one
- the 3-seed average is used only if it beats the single model by >= 0.003 in the inner loop
- the outer test device is used once per fold, after the choice
- reported robustness uses damage TYPES that are in neither training nor tuning
  (scattered offsets, dead block, spikes, block gain, huge offsets, 3 blocks, heavy tails)

The final settings (for configs/final.yaml) are chosen with the same rule from the mean inner
score of both folds. Each fold's inner score saw only its own training device, but together
they saw both devices, so the honest estimate is the NESTED outer score printed here, not a
LODO run of the final settings.
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import product
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from experiments.ablation_robustness import SCENARIOS  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.config import get_seed  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402
from src.preprocess import PREPROCESSORS  # noqa: E402

SEED = get_seed()
TREES = [150, 300, 500, 800]
GRID = [dict(learning_rate=lr, num_leaves=nl, colsample_bytree=cs)
        for lr, nl, cs in product([0.05, 0.1], [15, 31, 63], [0.5, 1.0])]
DEFAULT = dict(learning_rate=0.05, num_leaves=31, colsample_bytree=1.0, n_estimators=300)


# ---- unseen damage types: used ONLY for the final report -------------------------------
def _blk(r, d, w):
    a = int(r.integers(0, d - w + 1))
    return slice(a, a + w)


def _scattered(Z, r):
    c = r.random(Z.shape[1]) < .25
    Z[:, c] += r.uniform(-10, 10, c.sum())


def _dead(Z, r):
    Z[:, _blk(r, Z.shape[1], 120)] = 0.0


def _spikes(Z, r):
    m = r.random(Z.shape) < .05
    Z[m] += r.choice([-1, 1], m.sum()) * r.uniform(3, 30, m.sum())


def _bgain(Z, r):
    Z[:, _blk(r, Z.shape[1], 120)] *= r.choice([.4, 2.5])


def _huge(Z, r):
    Z[:, _blk(r, Z.shape[1], 120)] += r.choice([-1, 1]) * r.uniform(40, 100)


def _three(Z, r):
    for _ in range(3):
        Z[:, _blk(r, Z.shape[1], 60)] += r.choice([-1, 1]) * r.uniform(3, 20)


def _heavy(Z, r):
    s = _blk(r, Z.shape[1], 200)
    Z[:, s] += r.standard_t(2, size=Z[:, s].shape) * 2


UNSEEN = {"scattered offsets": _scattered, "dead block": _dead, "spikes": _spikes,
          "block gain": _bgain, "huge offset": _huge, "3 offset blocks": _three,
          "heavy-tailed noise": _heavy}


# ---- helpers ----------------------------------------------------------------------------
def prep():
    return PREPROCESSORS["block_fix_clip_robust"]()


def fit_model(Xtr, ytr, params, copies, seed):
    Xa, ya = augment_dataset(Xtr, ytr, n_copies=copies, mode="wide", random_state=seed)
    p = prep().fit(Xa)
    m = make_lgbm(random_state=seed, **params).fit(p.transform(Xa), ya)
    return p, m


def proba(models, Z, k=None):
    return np.mean([m.predict_proba(p.transform(Z), num_iteration=k) for p, m in models], axis=0)


def ms_per_row(models, Z, k=None):
    for p, m in models:
        m.set_params(n_jobs=1)
    rows = Z[:60]
    proba(models, rows[:1], k)
    t0 = time.perf_counter()
    for i in range(len(rows)):
        proba(models, rows[i:i + 1], k)
    return (time.perf_counter() - t0) / len(rows) * 1000


def pick(df):
    best = df["score"].max()
    return df[df["score"] >= best - 0.002].sort_values("ms").iloc[0]


def inner_tuning(X, y, tr, grid, trees, copies):
    fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    vals = [X[val_i]] + [SCENARIOS[s](X[val_i], y[val_i], np.random.default_rng([SEED, 5000 + k]))
                         for s in SCENARIOS for k in range(3)]
    rows = []
    for params in grid:
        models = [fit_model(X[fit_i], y[fit_i], {**params, "n_estimators": max(trees)}, copies, SEED)]
        for k in trees:
            acc = [(proba(models, v, k).argmax(1) == y[val_i]).mean() for v in vals]
            rows.append({**params, "n_estimators": k, "clean": acc[0], "damaged": np.mean(acc[1:]),
                         "ms": ms_per_row(models, X[val_i], k)})
    df = pd.DataFrame(rows)
    df["score"] = (df["clean"] + df["damaged"]) / 2
    best = pick(df)
    params = {c: best[c] for c in ["learning_rate", "num_leaves", "colsample_bytree", "n_estimators"]}
    params["num_leaves"], params["n_estimators"] = int(params["num_leaves"]), int(params["n_estimators"])
    # 3-seed average, decided inside the training device too
    ens = [fit_model(X[fit_i], y[fit_i], params, copies, SEED + s) for s in range(3)]
    acc = [(proba(ens, v).argmax(1) == y[val_i]).mean() for v in vals]
    ens_score = (acc[0] + np.mean(acc[1:])) / 2
    return df, params, ens_score - best["score"]


def outer_test(X, y, tr, te, params, n_seeds, copies):
    models = [fit_model(X[tr], y[tr], params, copies, SEED + s) for s in range(n_seeds)]
    pred = proba(models, X[te]).argmax(1)
    out = {"LODO acc": (pred == y[te]).mean(), "LODO macro-F1": f1_score(y[te], pred, average="macro")}
    sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
    worst = 1.0
    for name, damage in UNSEEN.items():
        accs = []
        for k in range(10):
            Z = X[sub].copy()
            damage(Z, np.random.default_rng([SEED, 31000 + k]))
            accs.append((proba(models, Z).argmax(1) == y[sub]).mean())
        out[name], worst = np.mean(accs), min(worst, min(accs))
    out["unseen worst"] = worst
    out["ms/sample"] = ms_per_row(models, X[te])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies-tune", type=int, default=4)
    ap.add_argument("--copies-final", type=int, default=10)
    args = ap.parse_args(argv)
    grid, trees = (GRID[:2], [100, 200]) if args.quick else (GRID, TREES)

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    inner_all, outer = [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        df, params, ens_gain = inner_tuning(X, y, tr, grid, trees, args.copies_tune)
        df["fold"] = fold
        inner_all.append(df)
        n_seeds = 3 if ens_gain >= 0.003 else 1
        print(f"[{fold}] inner choice {params}, 3-seed gain {ens_gain:+.4f} -> {n_seeds} model(s)", flush=True)
        for label, p, n in [("default (current final)", DEFAULT, 1), ("tuned, nested", params, n_seeds)]:
            r = outer_test(X, y, tr, te, p, n, args.copies_final)
            outer.append({"fold": fold, "model": label, "params": str(p), "seeds": n, **r})
            print(f"  {label:24s} LODO {r['LODO acc']:.4f} | unseen worst {r['unseen worst']:.3f} | "
                  f"{r['ms/sample']:.2f} ms", flush=True)

    inner = pd.concat(inner_all)
    keys = ["learning_rate", "num_leaves", "colsample_bytree", "n_estimators"]
    mean_inner = inner.groupby(keys, as_index=False)[["score", "ms"]].mean()
    final = pick(mean_inner)
    out = pd.DataFrame(outer)
    res = REPO / "results"
    inner.to_csv(res / "tuning_lgbm_inner.csv", index=False)
    out.to_csv(res / "tuning_lgbm_outer.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nOuter test (held-out device used once per fold):")
    print(out.drop(columns=["params"]).groupby("model").mean(numeric_only=True).T.round(4).to_string())
    print("\nFinal settings for configs/final.yaml (same rule, mean inner score of both folds):")
    chosen = {k: (int(final[k]) if k in ("num_leaves", "n_estimators") else float(final[k])) for k in keys}
    print(chosen, f"inner score {final['score']:.4f}, {final['ms']:.2f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
