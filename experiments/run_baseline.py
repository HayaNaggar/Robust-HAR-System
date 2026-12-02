#!/usr/bin/env python
"""One baseline per model family through BOTH CV protocols, logged to results/experiments.csv.

    python experiments/run_baseline.py                    # all 4 families, lodo + stratified
    python experiments/run_baseline.py --models rf --protocols lodo --no-log

Template for new studies: copy this file to experiments/<study>.py and change the loop.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.cv import evaluate  # noqa: E402
from src.data import load_all  # noqa: E402
from src.models import FAMILY  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402
from src.results_log import append_result  # noqa: E402

OWNER = {"svm": "haya", "linear": "asmahan", "trees": "farah", "nn": "ruaa"}
DEFAULT_MODELS = ["svm_linear", "logreg", "rf", "mlp_torch"]  # one per family


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--protocols", nargs="+", default=["lodo", "stratified"])
    ap.add_argument("--preprocess", default="standard")
    ap.add_argument("--select", default="none")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--no-log", action="store_true", help="do not append to results/experiments.csv")
    ap.add_argument("--notes", default="baseline (experiments/run_baseline.py)")
    args = ap.parse_args(argv)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X, y, groups, _ = load_all(args.data_root)
    for w in caught:
        print(f"[data] {w.message}")
    uniq = sorted(set(groups.tolist()))
    print(f"[data] X={X.shape}, groups={ {g: int((groups == g).sum()) for g in uniq} }")

    rows = []
    for model in args.models:
        family = FAMILY[model]
        for protocol in args.protocols:
            pipe = build_pipeline(args.preprocess, args.select, model)
            print(f"\n== {model} ({family}) | {args.preprocess} + {args.select} | {protocol}")
            try:
                m = evaluate(pipe, X, y, groups, protocol=protocol, verbose=True)
            except ValueError as e:
                print(f"  SKIPPED: {e}")
                continue
            print(f"  -> acc={m['accuracy']:.4f}±{m['accuracy_std']:.4f} macroF1={m['macro_f1']:.4f} "
                  f"per-device={m['per_device_accuracy']} infer={m['infer_ms_per_sample']:.3f} ms/row "
                  f"fit={m['fit_time_s']:.1f}s")
            if not args.no_log:
                append_result(OWNER[family], family, model, args.preprocess, args.select, protocol,
                              m, params=pipe.named_steps["model"].get_params(), notes=args.notes)
            rows.append((model, protocol, m["accuracy"], m["macro_f1"], m["infer_ms_per_sample"]))

    print("\nmodel        protocol    acc     macroF1  ms/row")
    for r in rows:
        print(f"{r[0]:<12} {r[1]:<10}  {r[2]:.4f}  {r[3]:.4f}   {r[4]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
