#!/usr/bin/env python
"""Every number and figure in the report, regenerated on the CURRENT data (Device_A, Device_B).

    python experiments/report_numbers.py            # -> results/report/*.csv, results/figures/report_*.png
    python experiments/report_numbers.py --quick    # smoke test

All scores are leave-one-device-out (LODO): train on one device, test on the other, mean of the
two folds. "Unseen damage" re-damages the held-out device with damage TYPES that are in neither
training augmentation nor tuning (experiments/tune_lgbm.UNSEEN), 3 draws per type on 1,000 rows.
Nothing here is tuned; settings come from configs/final.yaml and experiments/tune_lgbm.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from experiments.tune_lgbm import SEED, UNSEEN  # noqa: E402
from src.cv import evaluate, get_splits  # noqa: E402
from src.data import CLASS_NAMES, load_all  # noqa: E402
from src.pipeline import build_pipeline, n_features_after_preprocessing, optimise_for_single_row  # noqa: E402

OUT = REPO / "results" / "report"
FIG = REPO / "results" / "figures"
FINAL_LGBM = {"name": "lgbm", "params": dict(learning_rate=0.05, num_leaves=63,
                                             colsample_bytree=0.5, n_estimators=800)}
WIDE10 = {"n_copies": 10, "mode": "wide"}


def ms_per_row(est, X, n=100):
    optimise_for_single_row(est)
    rows = X[:n]
    est.predict(rows[:1])
    t0 = time.perf_counter()
    for i in range(len(rows)):
        est.predict(rows[i:i + 1])
    return (time.perf_counter() - t0) / len(rows) * 1000


def lodo_with_damage(make, X, y, groups, draws=3, keep_pred=False):
    """Fit per LODO fold; clean accuracy, macro-F1, unseen-damage accuracy, ms/sample."""
    res, oof = {"acc": [], "f1": []}, np.full(len(y), -1)
    dmg = {k: [] for k in UNSEEN}
    worst, ms, nfeat = 1.0, [], []
    for fold, tr, te in get_splits("lodo", X, y, groups):
        est = make(fold).fit(X[tr], y[tr])
        pred = est.predict(X[te])
        oof[te] = pred
        res["acc"].append((pred == y[te]).mean())
        res["f1"].append(f1_score(y[te], pred, average="macro"))
        sub = np.random.default_rng(SEED).choice(te, 1000, replace=False)
        for name, damage in UNSEEN.items():
            for k in range(draws):
                Z = X[sub].copy()
                damage(Z, np.random.default_rng([SEED, 31000 + k]))
                a = (est.predict(Z) == y[sub]).mean()
                dmg[name].append(a)
                worst = min(worst, a)
        ms.append(ms_per_row(est, X[te]))
        nfeat.append(n_features_after_preprocessing(est, X[:1]))
    out = {"LODO acc": np.mean(res["acc"]), "acc A": res["acc"][0], "acc B": res["acc"][1],
           "macro-F1": np.mean(res["f1"]),
           "unseen mean": np.mean([np.mean(v) for v in dmg.values()]), "unseen worst": worst,
           **{f"dmg: {k}": np.mean(v) for k, v in dmg.items()}, "ms/sample": np.mean(ms),
           "n features": int(np.mean(nfeat))}
    return (out, oof) if keep_pred else out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, groups, _ = load_all()
    X = X.astype(np.float64)
    copies = 1 if args.quick else 10
    aug = {"n_copies": copies, "mode": "wide"}
    lgbm = FINAL_LGBM if not args.quick else {"name": "lgbm", "params": {"n_estimators": 50}}
    tag = "_quick" if args.quick else ""

    # ---- data facts -------------------------------------------------------------------
    facts = {"rows": {g: int((groups == g).sum()) for g in np.unique(groups)},
             "class counts": {CLASS_NAMES[c]: int((y == c).sum()) for c in range(6)},
             "dup rows A-B": int(len(set(map(bytes, X[groups == "Device_A"].astype(np.float32))) &
                                     set(map(bytes, X[groups == "Device_B"].astype(np.float32)))))}
    A, B = X[groups == "Device_A"], X[groups == "Device_B"]
    diff = A.mean(0) - B.mean(0)
    facts["mean A-B cols 15-135"] = float(diff[15:136].mean())
    facts["mean |A-B| other cols"] = float(np.abs(np.r_[diff[:15], diff[136:]]).mean())
    rowstd = X[:, 136:266].std(1)
    facts["row std 136-265 by class"] = {CLASS_NAMES[c]: round(float(rowstd[y == c].mean()), 2)
                                         for c in range(6)}
    clean = np.r_[0:15, 266:561]
    facts["clean cols range"] = [float(X[:, clean].min()), float(X[:, clean].max())]
    # one-feature shortcut: logistic regression on the row std of the noise block only
    sc = [(LogisticRegression(max_iter=2000).fit(rowstd[tr, None], y[tr]).predict(rowstd[te, None])
           == y[te]).mean() for _, tr, te in get_splits("lodo", X, y, groups)]
    facts["shortcut 1-feature LODO acc"] = float(np.mean(sc))
    (OUT / f"facts{tag}.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2), flush=True)

    # figure: device shift + class-dependent noise
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(diff, lw=.8, color="#3b6ea5")
    ax[0].axvspan(15, 135, color="#e8a33d", alpha=.2, label="offset block 15-135")
    ax[0].axvspan(65, 265, color="#c0504d", alpha=.12, label="noise block 65-265")
    ax[0].set(xlabel="feature index", ylabel="mean(Device_A) - mean(Device_B)",
              title="Per-feature mean difference between devices")
    ax[0].legend(fontsize=8)
    for g, c in (("Device_A", "#3b6ea5"), ("Device_B", "#e8a33d")):
        m = groups == g
        ax[1].plot(range(6), [rowstd[m & (y == k)].mean() for k in range(6)], "o-", color=c, label=g)
    ax[1].set_xticks(range(6), [CLASS_NAMES[k] for k in range(6)], rotation=30, ha="right", fontsize=8)
    ax[1].set(ylabel="row std, columns 136-265", title="Noise level follows the class label")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"report_device_shift{tag}.png", dpi=170)
    plt.close(fig)

    # ---- 1. baselines + preprocessing ablation (no augmentation) -------------------------
    rows = []
    models = ["logreg", "svm_linear", "rf", "mlp_torch", "lgbm"]
    preps = ["standard", "robust", "block_fix_standard", "block_fix_robust", "block_fix_clip_robust"]
    if args.quick:
        models, preps = ["logreg", "lgbm"], ["standard", "block_fix_clip_robust"]
    for prep in preps:
        for m in models:
            spec = m if m != "lgbm" or not args.quick else lgbm
            r = evaluate(build_pipeline(prep, "none", spec), X, y, groups, protocol="lodo")
            rows.append({"preprocess": prep, "model": m, "LODO acc": r["accuracy"],
                         "macro-F1": r["macro_f1"], **{f"acc {k}": v for k, v in r["per_device_accuracy"].items()},
                         "ms/sample": r["infer_ms_per_sample"]})
            print(f"[ablation] {prep:22s} {m:10s} {r['accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"preprocess_ablation{tag}.csv", index=False)

    # ---- 2. model families, final preprocessing + wide augmentation, with unseen damage ---
    rows = []
    fam = {"logreg": "logreg", "svm_linear": "svm_linear", "rf": "rf", "mlp_torch": "mlp_torch",
           "lgbm (final)": lgbm}
    if args.quick:
        fam = {"logreg": "logreg", "lgbm (final)": lgbm}
    for label, spec in fam.items():
        r = lodo_with_damage(lambda f, s=spec: build_pipeline("block_fix_clip_robust", "none", s, augment=aug),
                             X, y, groups)
        rows.append({"model": label, **r})
        print(f"[families] {label:14s} LODO {r['LODO acc']:.4f} unseen {r['unseen mean']:.3f} "
              f"worst {r['unseen worst']:.3f} {r['ms/sample']:.2f} ms", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"families{tag}.csv", index=False)

    # ---- 3. feature selection on the final model ------------------------------------------
    rows = []
    sels = {"none (360)": "none", "variance": "variance", "corr 0.95": {"name": "corr", "params": {"threshold": 0.95}},
            "k-best F, k=200": {"name": "kbest_f", "params": {"k": 200}},
            "k-best F, k=100": {"name": "kbest_f", "params": {"k": 100}},
            "PCA 95% var": {"name": "pca", "params": {"n_components": 0.95}},
            "LDA (5)": "lda"}
    if args.quick:
        sels = {"none (360)": "none", "PCA 95% var": {"name": "pca", "params": {"n_components": 0.95}}}
    for label, s in sels.items():
        r = lodo_with_damage(lambda f, s=s: build_pipeline("block_fix_clip_robust", s, lgbm, augment=aug),
                             X, y, groups)
        rows.append({"selector": label, **r})   # n features: as fitted (on augmented data)
        print(f"[select] {label:16s} n={r['n features']:3d} LODO {r['LODO acc']:.4f} worst {r['unseen worst']:.3f} "
              f"{r['ms/sample']:.2f} ms", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"feature_selection{tag}.csv", index=False)

    # ---- 4. final model: nested settings per fold, confusion matrix ----------------------
    by_fold = {"test=Device_A": dict(learning_rate=0.05, num_leaves=31, colsample_bytree=0.5, n_estimators=500),
               "test=Device_B": dict(learning_rate=0.05, num_leaves=63, colsample_bytree=0.5, n_estimators=800)}
    mk = (lambda f: build_pipeline("block_fix_clip_robust", "none", {"name": "lgbm", "params": by_fold[f]},
                                   augment=aug)) if not args.quick else \
        (lambda f: build_pipeline("block_fix_clip_robust", "none", lgbm, augment=aug))
    r, oof = lodo_with_damage(mk, X, y, groups, keep_pred=True)
    pd.DataFrame([r]).to_csv(OUT / f"final_nested{tag}.csv", index=False)
    cm = confusion_matrix(y, oof)
    pd.DataFrame(cm, index=[CLASS_NAMES[c] for c in range(6)],
                 columns=[CLASS_NAMES[c] for c in range(6)]).to_csv(OUT / f"final_confusion{tag}.csv")
    pc = []
    for c in range(6):
        tp = cm[c, c]
        prec, rec = tp / cm[:, c].sum(), tp / cm[c].sum()
        pc.append({"class": CLASS_NAMES[c], "precision": prec, "recall": rec,
                   "f1": 2 * prec * rec / (prec + rec), "support": int(cm[c].sum())})
    pd.DataFrame(pc).to_csv(OUT / f"final_per_class{tag}.csv", index=False)
    print("[final nested]", {k: round(v, 4) for k, v in r.items()}, flush=True)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    names = [CLASS_NAMES[c] for c in range(6)]
    ax.set_xticks(range(6), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(6), names, fontsize=8)
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > .5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title="Final model, held-out device (LODO, both folds)")
    fig.tight_layout()
    fig.savefig(FIG / f"report_confusion{tag}.png", dpi=170)
    plt.close(fig)

    # robustness figure from the families table
    fdf = pd.read_csv(OUT / f"families{tag}.csv")
    cols = [c for c in fdf.columns if c.startswith("dmg: ")]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = .8 / len(fdf)
    palette = ["#9aa5b1", "#c0504d", "#e8a33d", "#6a9f58", "#3b6ea5"]
    for i, (_, row) in enumerate(fdf.iterrows()):
        vals = [row["LODO acc"]] + [row[c] for c in cols]
        ax.bar(np.arange(len(vals)) + i * w, vals, w, label=row["model"], color=palette[i % len(palette)])
    ax.set_xticks(np.arange(len(cols) + 1) + w * (len(fdf) - 1) / 2,
                  ["clean"] + [c[5:] for c in cols], rotation=20, ha="right", fontsize=8)
    ax.set(ylim=(0.5, 1.0), ylabel="accuracy", title="Held-out device: clean and with damage types never seen in training")
    ax.legend(fontsize=8, ncol=5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / f"report_robustness{tag}.png", dpi=170)
    plt.close(fig)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
