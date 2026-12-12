#!/usr/bin/env python
"""Stress test of the FINAL pipeline against hidden sets the graders might plausibly use.

    python experiments/stress_hidden.py            # writes results/stress_hidden.csv
    python experiments/stress_hidden.py --quick    # smoke test (small model)

Honest protocol: for each fold the pipeline of configs/final.yaml is built exactly as
train.py builds it (build_from_config) and fitted on ONE device only; every scenario is a
damaged copy of the OTHER device's rows, which the model never saw. Accuracy is the mean of
both folds. The damage is drawn once with a fixed seed, so every row of the table uses the
same test rows.

Columns of the table:
  in_aug  = "yes" if this kind of damage is (roughly) also produced by the training
            augmentation ("wide" mode: block offsets/noise/gain/drift, scattered offsets,
            dead blocks, spikes, block gain), "no" if the model never saw anything like it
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

from src.config import load_yaml  # noqa: E402
from src.data import load_all  # noqa: E402
from src.pipeline import build_from_config, optimise_for_single_row, unwrap  # noqa: E402

SEED = 2026
D = 561


def cols(a, b):
    return np.arange(a, b)


def offset(c, v):
    def f(Z, r):
        Z[:, c] += v
        return Z
    return f


def row_offset_random(c, lo, hi):
    """Each row gets its own offset (a different phone per sample)."""
    def f(Z, r):
        Z[:, c] += r.uniform(lo, hi, size=(len(Z), 1))
        return Z
    return f


def gain(c, g):
    def f(Z, r):
        Z[:, c] *= g
        return Z
    return f


def noise(c, s):
    def f(Z, r):
        Z[:, c] += r.normal(0, s, size=(len(Z), len(c)))
        return Z
    return f


def heavy_noise(s):
    def f(Z, r):
        Z += s * r.standard_t(2, size=Z.shape)
        return Z
    return f


def flip(c):
    def f(Z, r):
        Z[:, c] *= -1
        return Z
    return f


def frac_mask(p, value):
    def f(Z, r):
        m = r.random(Z.shape) < p
        Z[m] = value if value is not None else np.nan
        return Z
    return f


def set_block(c, value):
    def f(Z, r):
        Z[:, c] = value
        return Z
    return f


def spikes(p, mag):
    def f(Z, r):
        m = r.random(Z.shape) < p
        Z[m] = r.choice([-mag, mag], size=m.sum())
        return Z
    return f


def round_to(dec):
    def f(Z, r):
        return np.round(Z, dec)
    return f


def random_blocks_offset(n_blocks, width, lo, hi):
    """Each row: n_blocks random contiguous blocks shifted by a random offset."""
    def f(Z, r):
        for i in range(len(Z)):
            for _ in range(n_blocks):
                s = r.integers(0, D - width)
                Z[i, s:s + width] += r.uniform(lo, hi) * r.choice([-1, 1])
        return Z
    return f


def chain(*fs):
    def f(Z, r):
        for g in fs:
            Z = g(Z, r)
        return Z
    return f


A_BLOCK = cols(15, 136)        # where Device_A carries its +12.5 offset
NOISE_BLOCK = cols(65, 266)    # class-dependent noise block of the training devices

# (group, name, in_aug, damage)
SCENARIOS = [
    ("baseline", "unseen device as-is (LODO)", "-", None),
    # --- same kind of device shift as A vs B, other strengths ---
    ("device offset", "A-block offset +5", "yes", offset(A_BLOCK, 5)),
    ("device offset", "A-block offset +25", "yes", offset(A_BLOCK, 25)),
    ("device offset", "A-block offset -12.5", "yes", offset(A_BLOCK, -12.5)),
    ("device offset", "A-block offset +60 (huge)", "no", offset(A_BLOCK, 60)),
    ("device offset", "A-block offset, random per row 0..30", "yes", row_offset_random(A_BLOCK, 0, 30)),
    # --- the offset moves to another place ---
    ("moved offset", "offset +12.5 on cols 300-420", "yes", offset(cols(300, 421), 12.5)),
    ("moved offset", "offset +12.5 on cols 440-560", "yes", offset(cols(440, 561), 12.5)),
    ("moved offset", "offset +12.5 on cols 0-14 + 266-400", "yes",
     chain(offset(cols(0, 15), 12.5), offset(cols(266, 401), 12.5))),
    ("moved offset", "3 random blocks x 40 cols, +-5..20 per row", "no", random_blocks_offset(3, 40, 5, 20)),
    ("moved offset", "whole row offset +0.5", "no", offset(cols(0, D), 0.5)),
    ("moved offset", "whole row offset +3", "no", offset(cols(0, D), 3)),
    # --- scale / sign ---
    ("scale", "whole row gain x0.8", "no", gain(cols(0, D), 0.8)),
    ("scale", "whole row gain x1.25", "no", gain(cols(0, D), 1.25)),
    ("scale", "block gain x1.5 on cols 300-420", "yes", gain(cols(300, 421), 1.5)),
    ("scale", "sign flip cols 300-420 (axis inverted)", "no", flip(cols(300, 421))),
    # --- noise ---
    ("noise", "gaussian sd 0.05 everywhere", "no", noise(cols(0, D), 0.05)),
    ("noise", "gaussian sd 0.2 everywhere", "no", noise(cols(0, D), 0.2)),
    ("noise", "gaussian sd 2 on cols 300-450 (new noisy block)", "yes", noise(cols(300, 451), 2)),
    ("noise", "noise-block sd 10 (cols 65-265, stronger)", "yes", noise(NOISE_BLOCK, 10)),
    ("noise", "heavy-tailed t(2) x0.1 everywhere", "no", heavy_noise(0.1)),
    # --- broken values ---
    ("broken", "5% values missing (NaN)", "no", frac_mask(0.05, None)),
    ("broken", "30% values missing (NaN)", "no", frac_mask(0.30, None)),
    ("broken", "dead sensor block cols 300-350 = 0", "yes", set_block(cols(300, 351), 0.0)),
    ("broken", "block cols 300-350 missing (NaN)", "no", set_block(cols(300, 351), np.nan)),
    ("broken", "10% random values = 0", "no", frac_mask(0.10, 0.0)),
    ("broken", "1% spikes +-50", "yes", spikes(0.01, 50)),
    ("broken", "values +-inf (0.5%)", "no", frac_mask(0.005, np.inf)),
    # --- precision ---
    ("precision", "rounded to 2 decimals", "no", round_to(2)),
    ("precision", "rounded to 1 decimal", "no", round_to(1)),
    # --- combinations ---
    ("combo", "offset elsewhere + sd 0.1 noise + 5% NaN", "no",
     chain(offset(cols(300, 421), 12.5), noise(cols(0, D), 0.1), frac_mask(0.05, None))),
    ("combo", "A-block +25 + row gain x1.2 + spikes", "no",
     chain(offset(A_BLOCK, 25), gain(cols(0, D), 1.2), spikes(0.01, 50))),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(REPO / "results" / "stress_hidden.csv"))
    args = ap.parse_args(argv)

    cfg = load_yaml(REPO / "configs" / "final.yaml")
    if args.quick:
        cfg["model"]["params"] = {**cfg["model"]["params"], "n_estimators": 40}
        cfg["augment"] = {**cfg["augment"], "n_copies": 1}
    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    devices = sorted(set(groups))

    rows = []
    for test_dev in devices:
        tr, te = groups != test_dev, groups == test_dev
        t0 = time.perf_counter()
        est = build_from_config(cfg)
        est.fit(X[tr], y[tr])
        model = optimise_for_single_row(unwrap(est))
        print(f"[stress] fold test={test_dev}: fitted in {time.perf_counter() - t0:.0f}s", flush=True)
        for i, (grp, name, in_aug, dmg) in enumerate(SCENARIOS):
            Z = X[te].copy()
            if dmg is not None:
                Z = dmg(Z, np.random.default_rng(SEED + i))
            try:
                p = model.predict(Z.astype(np.float32))
                acc, f1, err = float((p == y[te]).mean()), float(f1_score(y[te], p, average="macro")), ""
            except Exception as e:  # noqa: BLE001
                acc, f1, err = np.nan, np.nan, f"{type(e).__name__}: {e}"
            rows.append(dict(group=grp, scenario=name, in_aug=in_aug, fold=f"test={test_dev}",
                             accuracy=acc, macro_f1=f1, error=err))
            print(f"  {name:55s} {acc:.4f} {err}", flush=True)

    df = pd.DataFrame(rows)
    summary = (df.groupby(["group", "scenario", "in_aug"], sort=False)
                 .agg(accuracy=("accuracy", "mean"), worst_fold=("accuracy", "min"),
                      macro_f1=("macro_f1", "mean"), error=("error", "first"))
                 .reset_index())
    base = summary.loc[summary.group == "baseline", "accuracy"].iloc[0]
    summary["drop_vs_baseline"] = summary["accuracy"] - base
    out = Path(args.out)
    if not args.quick:
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.round(4).to_csv(out, index=False)
        df.round(5).to_csv(out.with_name(out.stem + "_per_fold.csv"), index=False)
        print(f"[stress] wrote {out}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(summary.drop(columns="error").round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
