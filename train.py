#!/usr/bin/env python
"""Fit the final pipeline and save it (owner: Ruaa). CONTRACT, docs/CONTRACTS.md section 6.

    python train.py                                   # configs/final.yaml -> models/final_model.pkl
    python train.py --config configs/final.yaml --out models/final_model.pkl --data-root <dir>

Reads configs/final.yaml, fits on the groups listed in ``train_groups``, and saves the WHOLE
fitted sklearn Pipeline with joblib. A metadata sidecar (models/final_model.json) records
the config, library versions and git commit for traceability.

TODO (Ruaa, member 4):
- Final model selection & ensembling across all 4 families (5 h): lead the model-freeze
  meeting (Wed 9 Dec) and fill configs/final.yaml. For an ensemble, register a
  VotingClassifier/StackingClassifier factory in src/models/ so it still goes through
  build_pipeline and stays one Pipeline in final_model.pkl
- BONUS: Hugging Face Spaces deployment (2 h): load models/final_model.pkl in a small app;
  put the live link in readme.md and the report
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src.config import load_yaml, resolve_path  # noqa: E402
from src.data import load_all  # noqa: E402
from src.pipeline import build_from_config, optimise_for_single_row, unwrap  # noqa: E402
from src.results_log import current_git_commit  # noqa: E402


def _versions() -> dict:
    import sklearn
    out = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    for mod in ("xgboost", "lightgbm", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/final.yaml")
    p.add_argument("--out", default="models/final_model.pkl")
    p.add_argument("--data-root", default=None, help="dataset root (default: configs/cv.yaml / $HAR_DATA_ROOT)")
    args = p.parse_args(argv)

    cfg = load_yaml(resolve_path(args.config))
    train_groups = list(cfg.get("train_groups") or [])
    X, y, groups, _ = load_all(args.data_root, include_eval=("Eval" in train_groups))
    mask = np.isin(groups, train_groups) if train_groups else np.ones(len(y), bool)
    used = sorted(set(groups[mask].tolist()))
    missing = sorted(set(train_groups) - set(used))
    if not mask.any():
        raise SystemExit(f"None of train_groups={train_groups} found in data (have {sorted(set(groups))})")
    if missing:
        print(f"[train] WARNING: train_groups not found in data, skipped: {missing}", file=sys.stderr)

    est = build_from_config(cfg)
    print(f"[train] {cfg.get('name')}: fitting on {used} ({mask.sum()} rows, {X.shape[1]} features)")
    t0 = time.perf_counter()
    est.fit(X[mask], y[mask])
    fit_s = time.perf_counter() - t0
    final = optimise_for_single_row(unwrap(est))  # ship the plain Pipeline, n_jobs=1

    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out, compress=3)
    meta = {
        "name": cfg.get("name"), "config": cfg, "trained_on": used, "n_rows": int(mask.sum()),
        "n_features": int(X.shape[1]), "fit_time_s": round(fit_s, 3),
        "train_accuracy": float((np.asarray(final.predict(X[mask])) == y[mask]).mean()),
        "git_commit": current_git_commit(), "created": datetime.now().isoformat(timespec="seconds"),
        "versions": _versions(),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"[train] saved {out} ({out.stat().st_size / 1024:.0f} KiB), fit {fit_s:.1f}s, "
          f"train acc {meta['train_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
