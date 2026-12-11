#!/usr/bin/env python
"""Does averaging LightGBM with an MLP beat LightGBM alone? Nested, no test-device information.

    python experiments/ensemble_lgbm_mlp.py            # writes results/ensemble_lgbm_mlp_*.csv
    python experiments/ensemble_lgbm_mlp.py --quick    # smoke test

Outer loop: LODO. Inner loop, inside the training device only (same split, seeds and score as
experiments/tune_lgbm.py): 75 % to fit (4 "wide" copies), 25 % to validate, clean + damaged.

Rules fixed BEFORE running:
- LightGBM uses the settings that fold's own nested tuning chose (tune_lgbm.py output)
- candidates: MLP net in NETS x MLP weight w in WEIGHTS; prediction = (1-w)*P_lgbm + w*P_mlp
- pick the highest inner score; the ensemble is used only if it beats LightGBM alone (w=0)
  by >= 0.003 in the inner loop, otherwise LightGBM alone stays
- the outer test device is used once per fold, after the choice; robustness is reported on the
  UNSEEN damage types from tune_lgbm.py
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
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from experiments.ablation_robustness import SCENARIOS  # noqa: E402
from experiments.tune_lgbm import SEED, UNSEEN, prep  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.nn import make_mlp_torch  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402

# Chosen by each fold's own inner tuning in tune_lgbm.py (training device only).
LGBM_BY_FOLD = {
    "test=Device_A": dict(learning_rate=0.05, num_leaves=31, colsample_bytree=0.5, n_estimators=500),
    "test=Device_B": dict(learning_rate=0.05, num_leaves=63, colsample_bytree=0.5, n_estimators=800),
}
NETS = [((256, 128), 0.2), ((256, 128), 0.5), ((512, 256), 0.5)]
WEIGHTS = [0.0, 0.2, 0.3, 0.4, 0.5]
MIN_GAIN = 0.003


class Combo:
    """One shared preprocessor, LightGBM + optional MLP, weighted probability average."""

    def __init__(self, Xtr, ytr, lgbm_params, net, w, copies, seed):
        Xa, ya = augment_dataset(Xtr, ytr, n_copies=copies, mode="wide", random_state=seed)
        self.p = prep().fit(Xa)
        Za = self.p.transform(Xa)
        self.lgbm = make_lgbm(random_state=seed, **lgbm_params).fit(Za, ya)
        self.lgbm.set_params(n_jobs=1)
        self.mlp = None
        if net is not None:
            hidden, dropout = net
            self.mlp = make_mlp_torch(hidden_sizes=hidden, dropout=dropout, batch_size=256,
                                      random_state=seed).fit(Za, ya)
        self.w = w

    def parts(self, Z):
        z = self.p.transform(Z)
        return self.lgbm.predict_proba(z), (self.mlp.predict_proba(z) if self.mlp else None)

    def proba(self, Z, w=None):
        w = self.w if w is None else w
        pl, pm = self.parts(Z)
        return pl if (pm is None or w == 0) else (1 - w) * pl + w * pm


def ms_per_row(model, Z):
    import torch
    torch.set_num_threads(1)
    rows = Z[:60]
    model.proba(rows[:1])
    t0 = time.perf_counter()
    for i in range(len(rows)):
        model.proba(rows[i:i + 1])
    return (time.perf_counter() - t0) / len(rows) * 1000


def inner(X, y, tr, lgbm_params, nets, copies):
    fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
    vals = [X[val_i]] + [SCENARIOS[s](X[val_i], y[val_i], np.random.default_rng([SEED, 5000 + k]))
                         for s in SCENARIOS for k in range(3)]
    rows = []
    for net in nets:
        m = Combo(X[fit_i], y[fit_i], lgbm_params, net, 0.0, copies, SEED)
        parts = [m.parts(v) for v in vals]
        for w in WEIGHTS:
            acc = [(((1 - w) * pl + w * pm).argmax(1) == y[val_i]).mean() for pl, pm in parts]
            rows.append({"net": str(net), "w": w, "clean": acc[0], "damaged": np.mean(acc[1:])})
    df = pd.DataFrame(rows)
    df["score"] = (df["clean"] + df["damaged"]) / 2
    base = df[df["w"] == 0]["score"].iloc[0]          # LightGBM alone (same for every net)
    best = df.loc[df["score"].idxmax()]
    use = best["score"] - base >= MIN_GAIN and best["w"] > 0
    net = next(n for n in nets if str(n) == best["net"]) if use else None
    return df, net, (best["w"] if use else 0.0), best["score"] - base, best


def outer(X, y, tr, te, lgbm_params, net, w, copies):
    m = Combo(X[tr], y[tr], lgbm_params, net, w, copies, SEED)
    pred = m.proba(X[te]).argmax(1)
    out = {"LODO acc": (pred == y[te]).mean(), "LODO macro-F1": f1_score(y[te], pred, average="macro")}
    sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
    worst = 1.0
    for name, damage in UNSEEN.items():
        accs = []
        for k in range(10):
            Z = X[sub].copy()
            damage(Z, np.random.default_rng([SEED, 31000 + k]))
            accs.append((m.proba(Z).argmax(1) == y[sub]).mean())
        out[name], worst = np.mean(accs), min(worst, min(accs))
    out["unseen worst"] = worst
    out["ms/sample"] = ms_per_row(m, X[te])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--copies-tune", type=int, default=4)
    ap.add_argument("--copies-final", type=int, default=10)
    ap.add_argument("--force-outer", action="store_true",
                    help="also run the best ensemble on the outer device even if the rule rejects it "
                         "(for the report only; it can never change the choice)")
    args = ap.parse_args(argv)
    nets = NETS[:1] if args.quick else NETS

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    inner_all, outer_all = [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        lp = LGBM_BY_FOLD[fold]
        if args.quick:
            lp = {**lp, "n_estimators": 100}
        df, net, w, gain, best = inner(X, y, tr, lp, nets, args.copies_tune)
        df["fold"] = fold
        inner_all.append(df)
        print(f"[{fold}] inner best: net {best['net']}, w {best['w']}, gain over LightGBM {gain:+.4f} "
              f"-> {'ENSEMBLE' if net else 'LightGBM alone'}", flush=True)
        runs = [("LightGBM alone", None, 0.0)]
        if net is not None:
            runs.append((f"LGBM+MLP (chosen, w={w})", net, w))
        elif args.force_outer and best["w"] > 0:
            n = next(x for x in nets if str(x) == best["net"])
            runs.append((f"LGBM+MLP (rejected, w={best['w']})", n, best["w"]))
        for label, n, ww in runs:
            r = outer(X, y, tr, te, lp, n, ww, args.copies_final)
            outer_all.append({"fold": fold, "model": label.split(" (")[0], "detail": label, **r})
            print(f"  {label:32s} LODO {r['LODO acc']:.4f} | unseen worst {r['unseen worst']:.3f} | "
                  f"{r['ms/sample']:.2f} ms", flush=True)

    res = REPO / "results"
    tag = "_quick" if args.quick else ""
    pd.concat(inner_all).to_csv(res / f"ensemble_lgbm_mlp_inner{tag}.csv", index=False)
    out = pd.DataFrame(outer_all)
    out.to_csv(res / f"ensemble_lgbm_mlp_outer{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nInner scores (mean of both folds):")
    print(pd.concat(inner_all).groupby(["net", "w"])["score"].mean().unstack().round(4).to_string())
    print("\nOuter test (held-out device used once per fold):")
    print(out.groupby("model").mean(numeric_only=True).T.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
