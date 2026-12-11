#!/usr/bin/env python
"""Head-to-head: our final model vs Ruaa's best pipeline (ruaa-trial) vs hybrids. Nested.

    python experiments/compare_ruaa_hybrid.py            # writes results/compare_ruaa_*.csv
    python experiments/compare_ruaa_hybrid.py --quick    # smoke test

Candidates (all LightGBM; preprocessing always starts with FiniteGuard + block fix):
  A   ours (current final): clip 0.5/99.5 % + robust, wide augmentation x10, tuned LightGBM
  R   Ruaa's best: + BlockOffsetCorrector + clip 5/95 % + robust, preprocessing fitted on CLEAN
      rows, block augmentation "stronger" x4, default LightGBM (300 trees, 31 leaves)
  H1  ours + Ruaa's corrector + clip 5/95 %                      (wide x10, tuned)
  H2  H1 with preprocessing fitted on clean rows ("cleanprep")    (wide x10, tuned)
  H3  ours with cleanprep only                                    (wide x10, tuned)

Rules fixed BEFORE running:
- inner loop on the training device only (75/25 split): score = (clean + damaged) / 2, damaged =
  mean of our training-type scenarios (3 draws each) and Ruaa's dev scenarios (3 fake phones each)
- a candidate replaces A only if its inner score, averaged over both folds, beats A by >= 0.003;
  among several, the highest; otherwise A stays
- outer device used once per fold, for reporting: clean LODO, our 7 UNSEEN damage types
  (10 draws), and Ruaa's locked "final" scenario set (10 fake phones per scenario)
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
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

from experiments.ablation_robustness import SCENARIOS  # noqa: E402
from experiments.ensemble_lgbm_mlp import LGBM_BY_FOLD  # noqa: E402
from experiments.ruaa_vendor import ruaa_augment  # noqa: E402
from experiments.ruaa_vendor.ruaa_corrector import BlockOffsetCorrector  # noqa: E402
from experiments.ruaa_vendor.ruaa_robustness import DEV_SCENARIOS, robustness_report  # noqa: E402
from experiments.tune_lgbm import SEED, UNSEEN  # noqa: E402
from src.augment import augment_dataset  # noqa: E402
from src.cv import get_splits  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models.trees import make_lgbm  # noqa: E402
from src.preprocess import PREPROCESSORS, QuantileClipper  # noqa: E402

MIN_GAIN = 0.003
RUAA_LGBM = dict(n_estimators=300, learning_rate=0.05, num_leaves=31)   # her registry defaults
RUAA_STRONGER = dict(offset_max=30, block_noise_max=8, gain_range=0.4, drift_max=2)


def prep(corrector: bool, q: float):
    steps = [("blockfix", PREPROCESSORS["block_fix"]())]
    if corrector:
        steps.append(("correct", BlockOffsetCorrector()))
    steps += [("clip", QuantileClipper(q, 1 - q)), ("scale", RobustScaler())]
    return Pipeline(steps)


CANDIDATES = {
    "A ours (final)": dict(corrector=False, q=0.005, cleanprep=False, aug="wide", copies=10, lgbm="tuned"),
    "R ruaa best": dict(corrector=True, q=0.05, cleanprep=True, aug="ruaa_stronger", copies=4, lgbm="ruaa"),
    "H1 ours+corrector": dict(corrector=True, q=0.05, cleanprep=False, aug="wide", copies=10, lgbm="tuned"),
    "H2 ours+corrector+cleanprep": dict(corrector=True, q=0.05, cleanprep=True, aug="wide", copies=10, lgbm="tuned"),
    "H3 ours+cleanprep": dict(corrector=False, q=0.005, cleanprep=True, aug="wide", copies=10, lgbm="tuned"),
}


class Model:
    def __init__(self, c, Xtr, ytr, fold, seed, quick=False):
        copies = 1 if quick else c["copies"]
        if c["aug"] == "wide":
            Xa, ya = augment_dataset(Xtr, ytr, n_copies=copies, mode="wide", random_state=seed)
        else:
            Xa, ya = ruaa_augment.augment_dataset(Xtr, ytr, n_copies=copies, mode="block",
                                                  random_state=seed, block_params=RUAA_STRONGER)
        self.p = prep(c["corrector"], c["q"]).fit(Xtr if c["cleanprep"] else Xa)
        params = LGBM_BY_FOLD[fold] if c["lgbm"] == "tuned" else RUAA_LGBM
        if quick:
            params = {**params, "n_estimators": 60}
        self.m = make_lgbm(random_state=seed, **params).fit(self.p.transform(Xa), ya)
        self.m.set_params(n_jobs=1)

    def predict(self, Z):
        return self.m.predict(self.p.transform(Z))


def ms_per_row(model, Z):
    rows = Z[:80]
    model.predict(rows[:1])
    t0 = time.perf_counter()
    for i in range(len(rows)):
        model.predict(rows[i:i + 1])
    return (time.perf_counter() - t0) / len(rows) * 1000


def inner_sets(X, y, val_i):
    ours = [SCENARIOS[s](X[val_i], y[val_i], np.random.default_rng([SEED, 5000 + k]))
            for s in SCENARIOS for k in range(3)]
    hers = [dmg(X[val_i], np.random.default_rng([SEED, 6000 + i, k]))
            for i, dmg in enumerate(DEV_SCENARIOS.values()) for k in range(3)]
    return X[val_i], ours, hers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    draws, n_dev = (2, 2) if args.quick else (10, 10)

    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    inner_rows, outer_rows = [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        print(f"[{fold}]", flush=True)
        fit_i, val_i = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=SEED)
        clean, ours, hers = inner_sets(X, y, val_i)
        yv = y[val_i]
        for name, c in CANDIDATES.items():
            t0 = time.time()
            m = Model(c, X[fit_i], y[fit_i], fold, SEED, args.quick)
            acc = lambda Z: (m.predict(Z) == yv).mean()  # noqa: E731
            a_clean = acc(clean)
            a_ours = np.mean([acc(Z) for Z in ours])
            a_hers = np.mean([acc(Z) for Z in hers])
            score = (a_clean + (a_ours + a_hers) / 2) / 2
            inner_rows.append({"fold": fold, "candidate": name, "clean": a_clean, "our damage": a_ours,
                               "ruaa damage": a_hers, "score": score})
            print(f"  inner {name:30s} clean {a_clean:.4f} ours {a_ours:.4f} ruaa {a_hers:.4f} "
                  f"-> {score:.4f} ({time.time() - t0:.0f}s)", flush=True)

        for name, c in CANDIDATES.items():
            t0 = time.time()
            m = Model(c, X[tr], y[tr], fold, SEED, args.quick)
            pred = m.predict(X[te])
            r = {"fold": fold, "candidate": name, "LODO acc": (pred == y[te]).mean(),
                 "macro-F1": f1_score(y[te], pred, average="macro")}
            sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
            worst, accs_all = 1.0, []
            for dn, damage in UNSEEN.items():
                accs = []
                for k in range(draws):
                    Z = X[sub].copy()
                    damage(Z, np.random.default_rng([SEED, 31000 + k]))
                    accs.append((m.predict(Z) == y[sub]).mean())
                r[f"ours: {dn}"] = np.mean(accs)
                accs_all += accs
            r["ours unseen mean"], r["ours unseen worst"] = np.mean(accs_all), np.min(accs_all)
            rep = robustness_report(m, X[te], y[te], n_devices=n_dev, seed=SEED, scenario_set="final")
            for row in rep:
                if row["scenario"] not in ("clean", "shortcut_broken"):
                    r[f"ruaa: {row['scenario']}"] = row["acc_mean"]
            allsim = next(row for row in rep if row["scenario"] == "ALL_simulated")
            r["ruaa final p10"], r["ruaa final worst"] = allsim["acc_p10"], allsim["acc_worst"]
            r["ms/sample"] = ms_per_row(m, X[te])
            outer_rows.append(r)
            print(f"  outer {name:30s} LODO {r['LODO acc']:.4f} | ours unseen {r['ours unseen mean']:.4f} "
                  f"(worst {r['ours unseen worst']:.3f}) | ruaa final mean {r['ruaa: ALL_simulated']:.4f} "
                  f"p10 {r['ruaa final p10']:.4f} | {r['ms/sample']:.2f} ms ({time.time() - t0:.0f}s)", flush=True)

    tag = "_quick" if args.quick else ""
    inner = pd.DataFrame(inner_rows)
    outer = pd.DataFrame(outer_rows)
    inner.to_csv(REPO / "results" / f"compare_ruaa_inner{tag}.csv", index=False)
    outer.to_csv(REPO / "results" / f"compare_ruaa_outer{tag}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    mean_inner = inner.groupby("candidate")[["clean", "our damage", "ruaa damage", "score"]].mean()
    base = mean_inner.loc["A ours (final)", "score"]
    mean_inner["gain vs A"] = mean_inner["score"] - base
    print("\nInner (training device only), mean of both folds:")
    print(mean_inner.sort_values("score", ascending=False).round(4).to_string())
    ok = mean_inner[(mean_inner.index != "A ours (final)") & (mean_inner["gain vs A"] >= MIN_GAIN)]
    choice = ok["score"].idxmax() if len(ok) else "A ours (final)"
    print(f"\nRULE -> {choice}")
    cols = ["LODO acc", "macro-F1", "ours unseen mean", "ours unseen worst", "ruaa: ALL_simulated",
            "ruaa final p10", "ruaa final worst", "ms/sample"]
    print("\nOuter (held-out device used once per fold), mean of both folds:")
    print(outer.groupby("candidate")[cols].mean().round(4).to_string())
    print("\nOuter per fold:")
    print(outer.set_index(["candidate", "fold"])[cols].round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
