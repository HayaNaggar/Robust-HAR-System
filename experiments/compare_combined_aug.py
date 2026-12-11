#!/usr/bin/env python
"""Cover both kinds of damage: Ruaa's stronger BLOCK augmentation + our scattered/spike/dead-block
extras ("wide" mode). Nested, 3 seeds for the decision.

    python experiments/compare_combined_aug.py            # writes results/combined_aug_*.csv
    python experiments/compare_combined_aug.py --quick    # smoke test

Candidates (all tuned LightGBM, 10 augmented copies):
  A   ours (current final): block fix + clip 0.5/99.5 % + robust; wide augmentation, default block strength
  C1  same preprocessing; wide augmentation whose block copies use Ruaa's "stronger" settings
      (offset up to 30, block noise up to 8, gain +-40 %, drift up to 2)
  C2  Ruaa's preprocessing (block fix + BlockOffsetCorrector + clip 5/95 %, fitted on clean rows)
      + the C1 augmentation
(Ruaa's own pipeline was already measured in experiments/compare_ruaa_hybrid.py with the same
seed, splits and damage draws, so it is not refitted here.)

Rules fixed BEFORE running:
- inner loop on the training device only (75/25), seeds 42, 43, 44 (augmentation + model);
  score = (clean + mean(our training-type damage, Ruaa's dev damage)) / 2
- C1/C2 replaces A only if its inner score, averaged over both folds and the 3 seeds, beats A by
  >= 0.003 AND it is ahead of A in BOTH folds; the higher of C1/C2 if both qualify; else A stays
- outer device used once per fold (seed 42), for reporting on both damage suites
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

from experiments.compare_ruaa_hybrid import RUAA_STRONGER, inner_sets, ms_per_row, prep  # noqa: E402
from experiments.ensemble_lgbm_mlp import LGBM_BY_FOLD  # noqa: E402
from experiments.ruaa_vendor.ruaa_robustness import robustness_report  # noqa: E402
from experiments.tune_lgbm import SEED, UNSEEN  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402

MIN_GAIN = 0.003
SEEDS = [SEED, SEED + 1, SEED + 2]
CANDIDATES = {
    "A ours (final)": dict(corrector=False, q=0.005, cleanprep=False, block=None),
    "C1 ours + stronger blocks": dict(corrector=False, q=0.005, cleanprep=False, block=RUAA_STRONGER),
    "C2 ruaa prep + stronger blocks + wide": dict(corrector=True, q=0.05, cleanprep=True, block=RUAA_STRONGER),
}


class Model:
    def __init__(self, c, Xtr, ytr, fold, seed, quick=False):
        Xa, ya = augment_dataset(Xtr, ytr, n_copies=1 if quick else 10, mode="wide",
                                 random_state=seed, block_params=c["block"])
        self.p = prep(c["corrector"], c["q"]).fit(Xtr if c["cleanprep"] else Xa)
        params = {**LGBM_BY_FOLD[fold], **({"n_estimators": 60} if quick else {})}
        self.m = make_lgbm(random_state=seed, **params).fit(self.p.transform(Xa), ya)
        self.m.set_params(n_jobs=1)

    def predict(self, Z):
        return self.m.predict(self.p.transform(Z))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    seeds = SEEDS[:1] if args.quick else SEEDS
    draws, n_dev = (2, 2) if args.quick else (10, 10)

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    inner_rows, outer_rows = [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
        clean, ours, hers = inner_sets(X, y, val_i)
        yv = y[val_i]
        for seed in seeds:
            for name, c in CANDIDATES.items():
                t0 = time.time()
                m = Model(c, X[fit_i], y[fit_i], fold, seed, args.quick)
                acc = lambda Z: (m.predict(Z) == yv).mean()  # noqa: E731
                a_clean, a_ours, a_hers = acc(clean), np.mean([acc(Z) for Z in ours]), np.mean([acc(Z) for Z in hers])
                score = (a_clean + (a_ours + a_hers) / 2) / 2
                inner_rows.append({"fold": fold, "seed": seed, "candidate": name, "clean": a_clean,
                                   "our damage": a_ours, "ruaa damage": a_hers, "score": score})
                print(f"[{fold}] inner seed {seed} {name:38s} clean {a_clean:.4f} ours {a_ours:.4f} "
                      f"ruaa {a_hers:.4f} -> {score:.4f} ({time.time() - t0:.0f}s)", flush=True)

        for name, c in CANDIDATES.items():
            t0 = time.time()
            m = Model(c, X[tr], y[tr], fold, SEED, args.quick)
            pred = m.predict(X[te])
            r = {"fold": fold, "candidate": name, "LODO acc": (pred == y[te]).mean(),
                 "macro-F1": f1_score(y[te], pred, average="macro")}
            sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
            accs_all = []
            for dn, damage in UNSEEN.items():
                accs = []
                for k in range(draws):
                    Z = X[sub].copy()
                    damage(Z, np.random.default_rng([SEED, 31000 + k]))
                    accs.append((m.predict(Z) == y[sub]).mean())
                r[f"ours: {dn}"] = np.mean(accs)
                accs_all += accs
            r["ours mean"], r["ours worst"] = np.mean(accs_all), np.min(accs_all)
            rep = robustness_report(m, X[te], y[te], n_devices=n_dev, seed=SEED, scenario_set="final")
            for row in rep:
                if row["scenario"] not in ("clean", "shortcut_broken"):
                    r[f"ruaa: {row['scenario']}"] = row["acc_mean"]
            allsim = next(row for row in rep if row["scenario"] == "ALL_simulated")
            r["ruaa p10"], r["ruaa worst"] = allsim["acc_p10"], allsim["acc_worst"]
            r["ms/sample"] = ms_per_row(m, X[te])
            outer_rows.append(r)
            print(f"[{fold}] outer {name:38s} LODO {r['LODO acc']:.4f} | ours {r['ours mean']:.4f} "
                  f"(worst {r['ours worst']:.3f}) | ruaa p10 {r['ruaa p10']:.4f} (worst {r['ruaa worst']:.3f}) "
                  f"| {r['ms/sample']:.2f} ms ({time.time() - t0:.0f}s)", flush=True)

    tag = "_quick" if args.quick else ""
    inner, outer = pd.DataFrame(inner_rows), pd.DataFrame(outer_rows)
    inner.to_csv(REPO / "results" / f"combined_aug_inner{tag}.csv", index=False)
    outer.to_csv(REPO / "results" / f"combined_aug_outer{tag}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    by_fold = inner.groupby(["candidate", "fold"])["score"].mean().unstack()
    gain = by_fold.sub(by_fold.loc["A ours (final)"], axis=1)
    summary = pd.DataFrame({"inner score": by_fold.mean(1), "gain vs A": gain.mean(1),
                            "ahead in both folds": (gain > 0).all(1),
                            "seed std": inner.groupby(["candidate", "seed"])["score"].mean().groupby("candidate").std()})
    print("\nInner (training device only; mean over folds and seeds):")
    print(summary.round(4).to_string())
    ok = summary[(summary.index != "A ours (final)") & (summary["gain vs A"] >= MIN_GAIN)
                 & summary["ahead in both folds"]]
    print(f"\nRULE -> {ok['inner score'].idxmax() if len(ok) else 'A ours (final)'}")
    cols = ["LODO acc", "ours mean", "ours worst", "ruaa: ALL_simulated", "ruaa p10", "ruaa worst", "ms/sample"]
    print("\nOuter (held-out device used once per fold), mean of both folds:")
    print(outer.groupby("candidate")[cols].mean().round(4).to_string())
    print("\nOuter per damage type (mean of folds):")
    print(outer.groupby("candidate")[[c for c in outer.columns if c.startswith(("ours: ", "ruaa: "))]].mean().T.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
