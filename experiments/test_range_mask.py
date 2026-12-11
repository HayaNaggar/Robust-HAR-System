#!/usr/bin/env python
"""Does masking out-of-range values as missing make the final model more robust? Nested test.

    python experiments/test_range_mask.py            # writes results/range_mask_*.csv
    python experiments/test_range_mask.py --quick    # smoke test

Idea: after the block fix, clean values stay inside a narrow range per column (|x| <= 1 for the
untouched features, <= ~1.55 for the centred block). A value far outside that range is almost
certainly damage, wherever it is. RangeMask sets it to NaN; LightGBM handles missing values
natively, and the augmented training copies are masked the same way, so it learns to classify
from what is left.

Rules fixed BEFORE running (same protocol as tune_lgbm.py / ensemble_lgbm_mlp.py):
- column bounds = max |x| per column on the CLEAN training device of that fold only
- candidates: no mask, or mask |x| > factor * bound for factor in FACTORS
- inner loop on the training device only (75/25, 4 "wide" copies, clean + damaged score);
  pick the best; the mask is adopted only if it beats "no mask" by >= 0.003, else no mask
- outer device used once per fold; robustness on the UNSEEN damage types (10 draws per type)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

from experiments.ablation_robustness import SCENARIOS  # noqa: E402
from experiments.ensemble_lgbm_mlp import LGBM_BY_FOLD  # noqa: E402
from experiments.tune_lgbm import SEED, UNSEEN  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402
from src.preprocess import PREPROCESSORS  # noqa: E402

FACTORS = [1.02, 1.2, 1.5, 2.0]
MIN_GAIN = 0.003


class RangeMask(TransformerMixin, BaseEstimator):
    """Set |x| > factor * bound (per column) to NaN. Bounds are given, not learned in fit,
    because fit sees augmented (damaged) data."""

    def __init__(self, bounds=None, factor=1.2):
        self.bounds = bounds
        self.factor = factor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        X[np.abs(X) > self.factor * np.asarray(self.bounds)] = np.nan
        return X


class NanQuantileClipper(TransformerMixin, BaseEstimator):
    """QuantileClipper that ignores NaN (np.clip keeps NaN as NaN)."""

    def __init__(self, lower_q=0.005, upper_q=0.995):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.lower_ = np.nanquantile(X, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


def make_prep(bounds, factor):
    """block fix -> [RangeMask] -> clip -> RobustScaler (the final preprocessing when factor is None)."""
    steps = [("blockfix", PREPROCESSORS["block_fix"]())]
    if factor is not None:
        steps.append(("mask", RangeMask(bounds=bounds, factor=factor)))
    steps += [("clip", NanQuantileClipper()), ("scale", RobustScaler())]
    return Pipeline(steps)


def clean_bounds(Xclean):
    z = PREPROCESSORS["block_fix"]().fit_transform(Xclean)
    return np.abs(z).max(axis=0)


class Model:
    def __init__(self, Xtr, ytr, bounds, factor, lgbm_params, copies, seed):
        Xa, ya = augment_dataset(Xtr, ytr, n_copies=copies, mode="wide", random_state=seed)
        self.p = make_prep(bounds, factor).fit(Xa)
        self.m = make_lgbm(random_state=seed, **lgbm_params).fit(self.p.transform(Xa), ya)
        self.m.set_params(n_jobs=1)

    def predict(self, Z):
        return self.m.predict(self.p.transform(Z))


def ms_per_row(model, Z):
    rows = Z[:60]
    model.predict(rows[:1])
    t0 = time.perf_counter()
    for i in range(len(rows)):
        model.predict(rows[i:i + 1])
    return (time.perf_counter() - t0) / len(rows) * 1000


def inner(X, y, tr, lp, factors, copies):
    fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    bounds = clean_bounds(X[fit_i])
    vals = [X[val_i]] + [SCENARIOS[s](X[val_i], y[val_i], np.random.default_rng([SEED, 5000 + k]))
                         for s in SCENARIOS for k in range(3)]
    rows = []
    for f in [None] + factors:
        m = Model(X[fit_i], y[fit_i], bounds, f, lp, copies, SEED)
        acc = [(m.predict(v) == y[val_i]).mean() for v in vals]
        rows.append({"factor": "none" if f is None else f, "clean": acc[0], "damaged": np.mean(acc[1:])})
        print(f"    inner factor {rows[-1]['factor']}: clean {acc[0]:.4f} damaged {np.mean(acc[1:]):.4f}", flush=True)
    df = pd.DataFrame(rows)
    df["score"] = (df["clean"] + df["damaged"]) / 2
    base = df.loc[df["factor"] == "none", "score"].iloc[0]
    best = df.loc[df["score"].idxmax()]
    use = best["factor"] != "none" and best["score"] - base >= MIN_GAIN
    return df, (float(best["factor"]) if use else None), best, best["score"] - base


def outer(X, y, tr, te, lp, factor, copies, draws):
    bounds = clean_bounds(X[tr])
    m = Model(X[tr], y[tr], bounds, factor, lp, copies, SEED)
    pred = m.predict(X[te])
    out = {"LODO acc": (pred == y[te]).mean(), "LODO macro-F1": f1_score(y[te], pred, average="macro")}
    sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
    worst = 1.0
    for name, damage in UNSEEN.items():
        accs = []
        for k in range(draws):
            Z = X[sub].copy()
            damage(Z, np.random.default_rng([SEED, 31000 + k]))
            accs.append((m.predict(Z) == y[sub]).mean())
        out[name], worst = np.mean(accs), min(worst, min(accs))
    out["unseen mean"] = np.mean([out[k] for k in UNSEEN])
    out["unseen worst"] = worst
    out["ms/sample"] = ms_per_row(m, X[te])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    factors = FACTORS[:1] if args.quick else FACTORS
    copies_tune, copies_final, draws = (1, 1, 2) if args.quick else (4, 10, 10)

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    inner_all, outer_all = [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        lp = LGBM_BY_FOLD[fold] if not args.quick else {"n_estimators": 60}
        print(f"[{fold}]", flush=True)
        df, factor, best, gain = inner(X, y, tr, lp, factors, copies_tune)
        df["fold"] = fold
        inner_all.append(df)
        print(f"  inner best factor {best['factor']}, gain over no mask {gain:+.4f} -> "
              f"{'MASK ' + str(factor) if factor else 'no mask'}", flush=True)
        runs = [("no mask (current final)", None)]
        masked = df[df["factor"] != "none"]
        bf = float(masked.loc[masked["score"].idxmax(), "factor"])  # best mask setting, shown either way
        if True:
            runs.append((f"mask x{bf} ({'chosen' if factor else 'rejected, for report'})", bf))
        for label, f in runs:
            r = outer(X, y, tr, te, lp, f, copies_final, draws)
            outer_all.append({"fold": fold, "model": label.split(" (")[0], "detail": label, **r})
            print(f"  {label:34s} LODO {r['LODO acc']:.4f} | unseen mean {r['unseen mean']:.4f} "
                  f"worst {r['unseen worst']:.3f} | {r['ms/sample']:.2f} ms", flush=True)

    res = REPO / "results"
    tag = "_quick" if args.quick else ""
    pd.concat(inner_all).to_csv(res / f"range_mask_inner{tag}.csv", index=False)
    out = pd.DataFrame(outer_all)
    out.to_csv(res / f"range_mask_outer{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nInner scores per fold:")
    print(pd.concat(inner_all).pivot(index="factor", columns="fold", values="score").round(4).to_string())
    print("\nOuter, per fold (held-out device used once):")
    print(out.drop(columns=["model"]).set_index(["fold", "detail"]).T.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
