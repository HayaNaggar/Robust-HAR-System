#!/usr/bin/env python
"""Leaderboard inference script. Spec: project document section 9.

Usage:
    python infer.py <path_to_data_dir>

- reads <data_dir>/1.csv ... N.csv in NUMERIC order (1, 2, ..., 10, 11)
- writes results.txt (one int 0-5 per line) and time.txt (seconds per sample, 3 decimals)
  to the CURRENT WORKING DIRECTORY
- the model is loaded ONCE from models/final_model.pkl, resolved against THIS file's folder
- per sample, the timer starts right after the CSV is in memory and stops right after the
  prediction, so preprocessing + prediction are timed and disk I/O is not
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_model.pkl"
sys.path.insert(0, str(APP_DIR))  # the pickled Pipeline references classes in src/


def _write_lines(path: Path, lines: list[str]) -> None:
    # newline="\n": no CRLF even on Windows
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{ln}\n" for ln in lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HAR inference: writes results.txt and time.txt to the CWD.")
    parser.add_argument("data_dir", help="directory containing 1.csv ... N.csv")
    parser.add_argument("--model", default=str(MODEL_PATH), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    import joblib
    import numpy as np

    from src.sample_io import numeric_csv_files, read_sample_csv

    # ---- load once, outside the loop ----
    model = joblib.load(args.model)
    n_features = getattr(model, "n_features_in_", None)
    classes = getattr(model, "classes_", np.arange(6))
    fallback = int(classes[0])
    files = numeric_csv_files(args.data_dir)
    if n_features is not None:  # warm-up so lazy initialisation is not charged to sample 1
        model.predict(np.zeros((1, n_features), dtype=np.float32))

    predictions: list[str] = []
    times: list[str] = []
    for path in files:
        # ---- disk I/O: not timed ----
        try:
            x = read_sample_csv(path, n_features=n_features)[:1]
        except Exception as e:  # noqa: BLE001, keep line alignment whatever happens
            print(f"[infer] ERROR reading {path.name}: {e}; predicting {fallback}", file=sys.stderr)
            predictions.append(str(fallback))
            times.append("0.000")
            continue
        # wrong width: pad with NaN (filled from training medians by the model) or cut, never skip
        if n_features is not None and x.shape[1] != n_features:
            print(f"[infer] WARNING {path.name}: {x.shape[1]} values, expected {n_features}; "
                  "padding/truncating", file=sys.stderr)
            x = np.pad(x[:, :n_features], ((0, 0), (0, max(0, n_features - x.shape[1]))),
                       constant_values=np.nan)
        # ---- timed: preprocessing + prediction ----
        t0 = time.perf_counter()
        try:
            pred = int(model.predict(x)[0])
        except Exception as e:  # noqa: BLE001
            print(f"[infer] ERROR predicting {path.name}: {e}; predicting {fallback}", file=sys.stderr)
            pred = fallback
        elapsed = time.perf_counter() - t0
        predictions.append(str(pred))
        times.append(f"{elapsed:.3f}")

    cwd = Path.cwd()
    _write_lines(cwd / "results.txt", predictions)
    _write_lines(cwd / "time.txt", times)
    print(f"[infer] {len(files)} samples -> {cwd / 'results.txt'}, {cwd / 'time.txt'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
