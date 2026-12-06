#!/usr/bin/env python
"""SVM family study (owner: Haya, member 2): grid search for linear and RBF SVMs.

    python experiments/run_svm.py                       # full study, logs the tuned rows
    python experiments/run_svm.py --quick --no-log      # 2x2 RBF grid, smoke test
    python experiments/run_svm.py --preprocess block_centre --models svm_rbf

Protocol (docs/DECISIONS.md D1):
1. Every grid point (src/models/svm.py grids) is scored under BOTH protocols. Grid points
   run in parallel and only accuracy/F1 is recorded (latency under parallel load would be
   wrong). The full table goes to results/svm_grid.csv, which is the hyperparameter table
   for the report.
2. For each (model, preprocess), the winner is the best STRATIFIED mean accuracy (D1); ties
   go to the smaller C. If the best point under LODO is different, it is ALSO re-run and
   logged, with notes "selected by LODO". Its LODO score is optimistic (chosen on the same
   folds), but it shows whether tuning on pooled data picks the right settings under
   device shift. For the RBF it does not (gamma).
3. Selected configs are re-run sequentially through src.cv.evaluate (both protocols, with
   single-row latency) and logged to results/experiments.csv.
Figure: results/figures/svm_rbf_grid_<preprocess>.png (C x gamma heatmaps, stratified vs LODO).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.cv import evaluate, get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models import REGISTRY  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402
from src.results_log import append_result, current_git_commit  # noqa: E402

GRID_PATH = REPO / "results" / "svm_grid.csv"
FIG_DIR = REPO / "results" / "figures"
QUICK_GRIDS = {"svm_linear": {"model__C": [0.01, 1.0]},
               "svm_rbf": {"model__C": [1.0, 10.0], "model__gamma": ["scale", 1e-3]}}


def expand(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def score_config(pipe, X, y, splits_by_protocol: dict) -> dict:
    """Fit/predict every fold of every protocol; accuracy and macro-F1 only (no timing)."""
    warnings.filterwarnings("ignore")  # ConvergenceWarning from LinearSVC at large C
    out = {}
    for proto, splits in splits_by_protocol.items():
        accs, f1s, folds = [], [], {}
        t0 = time.perf_counter()
        for name, tr, te in splits:
            pred = clone(pipe).fit(X[tr], y[tr]).predict(X[te])
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
            folds[name] = round(accs[-1], 4)
        out[f"{proto}_acc"] = float(np.mean(accs))
        out[f"{proto}_acc_std"] = float(np.std(accs))
        out[f"{proto}_f1"] = float(np.mean(f1s))
        out[f"{proto}_folds"] = folds
        out[f"{proto}_fit_s"] = (time.perf_counter() - t0) / len(splits)
    return out


def fmt_params(cfg: dict) -> str:
    return ", ".join(f"{k.removeprefix('model__')}={v}" for k, v in cfg.items())


def plot_rbf(df: pd.DataFrame, preprocess: str) -> Path | None:
    d = df[(df.model == "svm_rbf") & (df.preprocess == preprocess)]
    if d.empty:
        return None
    Cs = sorted(d.C.unique())
    gammas = sorted(d.gamma.astype(str).unique(), key=lambda g: (g != "scale", float(g) if g != "scale" else 0))
    fig = Figure(figsize=(10, 4), layout="constrained")
    for k, (col, title) in enumerate([("stratified_acc", "stratified (tuning)"), ("lodo_acc", "LODO (headline)")]):
        ax = fig.add_subplot(1, 2, k + 1)
        M = np.full((len(Cs), len(gammas)), np.nan)
        for _, r in d.iterrows():
            M[Cs.index(r.C), gammas.index(str(r.gamma))] = r[col]
        im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M), vmax=np.nanmax(M), aspect="auto")
        for i in range(len(Cs)):
            for j in range(len(gammas)):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < np.nanmean(M) else "black")
        ax.set_xticks(range(len(gammas)), gammas)
        ax.set_yticks(range(len(Cs)), [f"{c:g}" for c in Cs])
        ax.set_xlabel("gamma")
        ax.set_ylabel("C")
        ax.set_title(f"RBF SVM accuracy, {title}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"preprocess = {preprocess}")
    path = FIG_DIR / f"svm_rbf_grid_{preprocess}.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["svm_linear", "svm_rbf"])
    ap.add_argument("--preprocess", nargs="+", default=["standard", "block_centre"])
    ap.add_argument("--quick", action="store_true", help="tiny grid (smoke test)")
    ap.add_argument("--n-jobs", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--no-log", action="store_true", help="do not write experiments.csv / svm_grid.csv")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args(argv)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y, groups, _ = load_all(args.data_root)
    print(f"[data] X={X.shape}, groups={ {g: int((groups == g).sum()) for g in sorted(set(groups))} }")
    splits = {p: get_splits(p, X, y, groups) for p in ("stratified", "lodo")}

    jobs = []
    for pre in args.preprocess:
        for model in args.models:
            grid = QUICK_GRIDS[model] if args.quick else REGISTRY[model][1]
            for cfg in expand(grid):
                jobs.append((pre, model, cfg))
    print(f"[grid] {len(jobs)} configs x {sum(len(s) for s in splits.values())} fits, n_jobs={args.n_jobs}")

    t0 = time.perf_counter()
    scores = Parallel(n_jobs=args.n_jobs, verbose=0)(
        delayed(score_config)(build_pipeline(pre, "none", model).set_params(**cfg), X, y, splits)
        for pre, model, cfg in jobs)
    print(f"[grid] done in {time.perf_counter() - t0:.0f}s")

    commit, stamp = current_git_commit(), datetime.now().isoformat(timespec="seconds")
    rows = []
    for (pre, model, cfg), s in zip(jobs, scores):
        rows.append({"timestamp": stamp, "model": model, "preprocess": pre,
                     "C": cfg.get("model__C"), "gamma": cfg.get("model__gamma", ""),
                     **{k: v for k, v in s.items() if not k.endswith("_folds")},
                     "lodo_folds": s["lodo_folds"], "git_commit": commit})
    df = pd.DataFrame(rows)

    show = ["model", "preprocess", "C", "gamma", "stratified_acc", "lodo_acc", "lodo_f1", "stratified_fit_s"]
    with pd.option_context("display.width", 160, "display.max_rows", 200, "display.precision", 4):
        print(df[show].assign(gamma=df.gamma.map(lambda g: g if isinstance(g, str) else f"{g:g}"))
              .sort_values(["model", "preprocess", "stratified_acc"], ascending=[True, True, False])
              .to_string(index=False))

    if not args.no_log:
        GRID_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(GRID_PATH, mode="a", header=not GRID_PATH.exists(), index=False)
        print(f"[grid] appended {len(df)} rows to {GRID_PATH.relative_to(REPO)}")
    for pre in args.preprocess:
        p = plot_rbf(df, pre)
        if p:
            print(f"[fig] {p.relative_to(REPO)}")

    def to_cfg(row) -> dict:
        cfg = {"model__C": float(row.C)}
        if row.model == "svm_rbf":
            cfg["model__gamma"] = row.gamma if row.gamma == "scale" else float(row.gamma)
        return cfg

    print("\n== Selection (D1: by stratified accuracy; LODO-best also run if different)")
    summary = []
    for (model, pre), d in df.groupby(["model", "preprocess"]):
        strat_best = d.sort_values(["stratified_acc", "C"], ascending=[False, True]).iloc[0]
        lodo_best = d.sort_values(["lodo_acc", "C"], ascending=[False, True]).iloc[0]
        picks = [("stratified", strat_best)]
        if to_cfg(lodo_best) != to_cfg(strat_best):
            picks.append(("LODO", lodo_best))
        for how, row in picks:
            cfg = to_cfg(row)
            print(f"{model:<10} {pre:<13} by {how:<10} [{fmt_params(cfg)}] "
                  f"grid strat={row.stratified_acc:.4f} lodo={row.lodo_acc:.4f}")
            pipe = build_pipeline(pre, "none", model).set_params(**cfg)
            for proto in ("lodo", "stratified"):
                m = evaluate(pipe, X, y, groups, protocol=proto)
                summary.append((model, pre, how, proto, fmt_params(cfg), m["accuracy"], m["macro_f1"],
                                m["infer_ms_per_sample"], m["per_device_accuracy"]))
                if not args.no_log:
                    note = (f"tuned in run_svm.py ({len(d)}-config grid), selected by {how} "
                            f"accuracy: {fmt_params(cfg)}")
                    if how == "LODO":
                        note += "; LODO score optimistic (selected on the same folds)"
                    append_result("haya", "svm", model, pre, "none", proto, m,
                                  params=pipe.named_steps["model"].get_params(), notes=note)

    print("\nmodel      preprocess    selected_by protocol    params                    acc     macroF1  ms/row  per-device")
    for r in summary:
        print(f"{r[0]:<10} {r[1]:<13} {r[2]:<11} {r[3]:<11} {r[4]:<25} {r[5]:.4f}  {r[6]:.4f}   "
              f"{r[7]:.3f}   {r[8]}")
    if not args.no_log:
        print("\nlogged tuned rows to results/experiments.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
