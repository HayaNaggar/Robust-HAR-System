#!/usr/bin/env python
"""Evaluate the model in a final.yaml-style config under LODO and log it as evidence.

    python experiments/run_final_candidate.py                       # configs/final.yaml
    python experiments/run_final_candidate.py --config my.yaml --no-log

Prints the timestamp of the logged row: put it in the config's ``evidence`` field. The fitted
pipeline is the same one train.py builds (src.pipeline.build_from_config), so the evidence
matches what is shipped. Robustness to unseen damage is studied separately
(experiments/ablation_robustness.py, notebooks/04_ensemble.ipynb).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import load_yaml, resolve_path  # noqa: E402
from src.cv import evaluate  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models import FAMILY  # noqa: E402
from src.pipeline import build_from_config  # noqa: E402
from src.results_log import append_result, load_results  # noqa: E402


def _name(spec) -> str:
    return spec if isinstance(spec, str) else (spec or {}).get("name", "none")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--member", default="haya")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_yaml(resolve_path(args.config))
    X, y, groups, _ = load_all(args.data_root)
    model = _name(cfg["model"])
    m = evaluate(build_from_config(cfg), X, y, groups, protocol="lodo", verbose=True)
    print(f"[{cfg.get('name')}] LODO acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"per-device={m['per_device_accuracy']} infer={m['infer_ms_per_sample']:.3f} ms/row "
          f"fit={m['fit_time_s']:.1f}s features={m['n_features_selected']}")
    if not args.no_log:
        append_result(args.member, FAMILY[model], model, _name(cfg.get("preprocess")),
                      _name(cfg.get("select")), "lodo", m,
                      params={k: cfg.get(k) for k in ("preprocess", "select", "model", "augment")},
                      notes=f"final candidate {cfg.get('name')} (experiments/run_final_candidate.py)")
        print("evidence timestamp:", load_results()["timestamp"].iloc[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
