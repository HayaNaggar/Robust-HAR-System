#!/usr/bin/env python
"""Fix the weak spot found by experiments/stress_hidden.py: a small shift of the WHOLE row
(+0.5 -> C2 drops to 0.62 LODO). Values stay inside the normal [-1, 1] range, so the
BlockOffsetCorrector (out-of-range runs) never sees it.

    python experiments/fix_global_shift.py            # writes results/global_shift_*.csv
    python experiments/fix_global_shift.py --quick    # smoke test

Candidates (all = C2 = the current final pipeline, plus):
  C2  unchanged
  G1  + RowShiftRemover after the corrector: per row, shift = median over the not-centred kept
      columns of (x_j - training median_j); subtract it. A constant shift of the row is removed
      exactly, whatever its size.
  G2  + augmentation: on each augmented copy, with p=0.5 a whole-row shift U(-1, 1), and with
      p=0.3 gaussian noise on every feature, sd U(0.02, 0.2)
  G3  G1 + G2

Rule fixed BEFORE running (inner loop on the training device only, 75/25, seeds 42-44):
  a candidate replaces C2 only if, averaged over folds and seeds,
   (1) inner clean accuracy >= C2 - 0.003
   (2) inner old-damage accuracy (our 7 types + Ruaa's dev set) >= C2 - 0.003
   (3) inner whole-row-shift accuracy >= C2 + 0.05, AND better than C2 in BOTH folds
  among the candidates that pass, the highest (clean + old damage + shift) / 3 wins.
NOTE: G2/G3 are trained on whole-row shifts, so (3) is not an unseen-damage test for them;
the outer stress table (stress_hidden.SCENARIOS) shows the damage types nobody trained on.
The outer device is used once per fold (seed 42), for reporting only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# LightGBM only: a stand-in for the MLP module keeps PyTorch (and its GPU libraries) out of every
# parallel process; loading it in each one exhausted the Windows paging file.
_nn = types.ModuleType("src.models.nn")
_nn.MODELS, _nn.make_mlp_torch = {}, None
sys.modules["src.models.nn"] = _nn

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402
from sklearn.utils.validation import check_is_fitted, validate_data  # noqa: E402

from experiments.compare_ruaa_hybrid import RUAA_STRONGER, inner_sets  # noqa: E402
from experiments.stress_hidden import SCENARIOS  # noqa: E402
from experiments.tune_lgbm import SEED  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.config import load_yaml  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402
from src.preprocess import PREPROCESSORS, BlockOffsetCorrector, QuantileClipper  # noqa: E402

SEEDS = [SEED, SEED + 1, SEED + 2]
TOL, MIN_SHIFT_GAIN = 0.003, 0.05
CENTRED = np.arange(15, 65)   # BlockCenterDrop centres these per row already
DROPPED = np.arange(65, 266)  # and drops these


class RowShiftRemover(TransformerMixin, BaseEstimator):
    """Remove a constant shift of the whole row (single-row, stateless at test time apart from
    the training column medians). Works on the BlockCenterDrop output (360 columns)."""

    def __init__(self, skip_columns=tuple(range(15, 65))):
        self.skip_columns = skip_columns

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True, dtype=np.float64)
        self.med_ = np.median(X, axis=0)
        self.cols_ = np.setdiff1d(np.arange(X.shape[1]), np.asarray(self.skip_columns, int))
        return self

    def transform(self, X):
        check_is_fitted(self, "med_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=True)
        shift = np.median(X[:, self.cols_] - self.med_[self.cols_], axis=1, keepdims=True)
        X[:, self.cols_] -= shift
        return X


def make_prep(remove_shift: bool, q=0.05):
    steps = [("blockfix", PREPROCESSORS["block_fix"]()), ("correct", BlockOffsetCorrector())]
    if remove_shift:
        # after BlockCenterDrop, original columns 15-64 sit at positions 15-64 as well
        steps.append(("shift", RowShiftRemover(skip_columns=tuple(CENTRED))))
    steps += [("clip", QuantileClipper(q, 1 - q)), ("scale", RobustScaler())]
    return Pipeline(steps)


def global_aug(Xa, n_orig, rng):
    """Whole-row shift / global noise on the augmented copies (rows after the originals)."""
    Xa = Xa.astype(np.float64)
    copies = Xa[n_orig:]
    n = len(copies)
    s = rng.random(n) < 0.5
    copies[s] += rng.uniform(-1, 1, size=(s.sum(), 1))
    g = rng.random(n) < 0.3
    copies[g] += rng.normal(size=(g.sum(), Xa.shape[1])) * rng.uniform(0.02, 0.2, size=(g.sum(), 1))
    return Xa.astype(np.float32)


CANDIDATES = {"C2": (False, False), "G1 remove shift": (True, False),
              "G2 train on shift": (False, True), "G3 both": (True, True)}


class Model:
    def __init__(self, cand, Xtr, ytr, seed, params, copies):
        remove, aug = CANDIDATES[cand]
        Xa, ya = augment_dataset(Xtr, ytr, n_copies=copies, mode="wide", random_state=seed,
                                 block_params=RUAA_STRONGER)
        if aug:
            Xa = global_aug(Xa, len(Xtr), np.random.default_rng([seed, 777]))
        self.p = make_prep(remove).fit(Xtr)  # fitted on clean rows (C2: cleanprep)
        self.m = make_lgbm(random_state=seed, **params).fit(self.p.transform(Xa), ya)
        self.m.set_params(n_jobs=1)

    def predict(self, Z):
        return self.m.predict(self.p.transform(Z))


def shift_sets(Xv, seed):
    """Whole-row damage for the inner score: fixed shifts and a random per-row shift."""
    r = np.random.default_rng([seed, 4242])
    out = [Xv + v for v in (0.25, 0.5, -0.5, 1.0)]
    out.append(Xv + r.uniform(-1, 1, size=(len(Xv), 1)))
    return out


WORKERS, THREADS = 3, 8


def inner_job(X, y, fold, tr, cand, seed, params, copies):
    fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    clean, ours, hers = inner_sets(X, y, val_i)
    shifts = shift_sets(X[val_i], SEED)
    yv = y[val_i]
    t0 = time.time()
    m = Model(cand, X[fit_i], y[fit_i], seed, params, copies)
    acc = lambda Z: float((m.predict(Z) == yv).mean())  # noqa: E731
    a_clean = acc(clean)
    a_old = (np.mean([acc(Z) for Z in ours]) + np.mean([acc(Z) for Z in hers])) / 2
    a_shift = float(np.mean([acc(Z) for Z in shifts]))
    print(f"[{fold}] inner seed {seed} {cand:18s} clean {a_clean:.4f} old {a_old:.4f} "
          f"shift {a_shift:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return dict(fold=fold, seed=seed, candidate=cand, clean=a_clean, old_damage=a_old, row_shift=a_shift)


def outer_job(X, y, fold, tr, te, cand, params, copies):
    m = Model(cand, X[tr], y[tr], SEED, params, copies)
    rows = []
    for i, (grp, name, in_aug, dmg) in enumerate(SCENARIOS):
        Z = X[te].copy()
        if dmg is not None:
            Z = dmg(Z, np.random.default_rng(2026 + i))
        rows.append(dict(fold=fold, candidate=cand, group=grp, scenario=name,
                         accuracy=float((m.predict(Z) == y[te]).mean())))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--job", type=int, help="internal: run one fit and write its result")
    ap.add_argument("--job-dir", help="where per-fit results are kept (give it again to resume)")
    args = ap.parse_args(argv)
    cfg = load_yaml(REPO / "configs" / "final.yaml")
    params = dict(cfg["model"]["params"])
    copies = cfg["augment"]["n_copies"]
    seeds = SEEDS
    if args.quick:
        params["n_estimators"], copies, seeds = 40, 1, SEEDS[:1]

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    folds = list(get_splits("lodo", X, y, groups))
    # every (fold, seed, candidate) fit is independent: one process each, WORKERS at a time
    params = {**params, "n_jobs": THREADS}
    jobs = [("inner", f, seed, cand) for f in range(len(folds)) for seed in seeds for cand in CANDIDATES]
    jobs += [("outer", f, SEED, cand) for f in range(len(folds)) for cand in CANDIDATES]
    if args.job is not None:
        kind, f, seed, cand = jobs[args.job]
        fold, tr, te = folds[f]
        r = (inner_job(X, y, fold, tr, cand, seed, params, copies) if kind == "inner"
             else outer_job(X, y, fold, tr, te, cand, params, copies))
        tmp = Path(args.job_dir) / f"{args.job}.tmp"
        tmp.write_text(json.dumps(r, default=float), encoding="utf-8")
        tmp.replace(tmp.with_suffix(".json"))
        return 0

    job_dir = Path(args.job_dir or tempfile.mkdtemp(prefix="global_shift_"))
    job_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def launch(k):
        out = job_dir / f"{k}.json"
        if not out.exists():
            cmd = [sys.executable, "-u", __file__, "--job", str(k), "--job-dir", str(job_dir)]
            p = subprocess.run(cmd + (["--quick"] if args.quick else []), cwd=REPO,
                               capture_output=True, text=True)
            if p.returncode:
                print(f"job {k} {jobs[k]} FAILED:\n{p.stderr[-1500:]}", flush=True)
                return None
        print(f"[{time.time() - t0:5.0f}s] job {k} {jobs[k]} done", flush=True)
        return json.loads(out.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(launch, range(len(jobs))))
    if any(r is None for r in res):
        print(f"Some fits failed; rerun with --job-dir {job_dir} to resume")
        return 1
    inner_rows = [r for r in res if isinstance(r, dict)]
    outer_rows = [row for r in res if isinstance(r, list) for row in r]
    inner = pd.DataFrame(inner_rows)
    tag = "_quick" if args.quick else ""
    inner.to_csv(REPO / "results" / f"global_shift_inner{tag}.csv", index=False)
    mean = inner.groupby("candidate")[["clean", "old_damage", "row_shift"]].mean()
    by_fold = inner.groupby(["candidate", "fold"])["row_shift"].mean().unstack()
    base = mean.loc["C2"]
    mean["overall"] = mean[["clean", "old_damage", "row_shift"]].mean(axis=1)
    mean["pass"] = ((mean.clean >= base.clean - TOL) & (mean.old_damage >= base.old_damage - TOL)
                    & (mean.row_shift >= base.row_shift + MIN_SHIFT_GAIN)
                    & (by_fold.sub(by_fold.loc["C2"], axis=1) > 0).all(axis=1))
    mean.loc["C2", "pass"] = False
    winner = mean[mean["pass"]]["overall"].idxmax() if mean["pass"].any() else "C2"
    print("\nInner (training device only, mean of folds x seeds):")
    print(mean.round(4).to_string())
    print(f"\nRULE -> {winner}")

    outer = pd.DataFrame(outer_rows)
    outer.to_csv(REPO / "results" / f"global_shift_outer{tag}.csv", index=False)
    table = outer.groupby(["group", "scenario", "candidate"], sort=False)["accuracy"].mean().unstack()
    table = table[list(CANDIDATES)]
    pd.set_option("display.width", 220)
    print("\nOuter (held-out device, mean of both folds):")
    print(table.round(4).to_string())
    print("\nmean over all scenarios:", table.mean().round(4).to_dict())
    print("worst scenario:", table.min().round(4).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
