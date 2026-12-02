#!/usr/bin/env python
"""Validate results.txt / time.txt against the spec (owner: Ruaa).

    python scripts/check_output_format.py --data-dir <dir with 1..N.csv> [--ground-truth gt.txt]

Checks (spec section 9.2): one prediction per line, each an integer 0-5; one time per line,
each a decimal with exactly 3 places; no header/index/blank lines; no CRLF; same number of
lines in both files and equal to the number of N.csv files. With --ground-truth it also
prints accuracy and timing stats.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_PRED = re.compile(r"^[0-5]$")
_TIME = re.compile(r"^\d+\.\d{3}$")
_NUM_CSV = re.compile(r"^\d+\.csv$", re.IGNORECASE)


def _lines(path: Path, name: str, errors: list[str]) -> list[str] | None:
    if not path.is_file():
        errors.append(f"{name}: file not found at {path}")
        return None
    raw = path.read_bytes()
    if b"\r" in raw:
        errors.append(f"{name}: contains CR characters (CRLF line endings); use LF only")
    text = raw.decode("utf-8", errors="replace").replace("\r", "")
    if text.endswith("\n"):
        text = text[:-1]
    return [] if text == "" else text.split("\n")


def check_outputs(results: str | Path = "results.txt", times: str | Path = "time.txt",
                  data_dir: str | Path | None = None, n_expected: int | None = None) -> list[str]:
    """Return a list of human-readable errors (empty list = valid)."""
    errors: list[str] = []
    preds = _lines(Path(results), "results.txt", errors)
    tms = _lines(Path(times), "time.txt", errors)
    if data_dir is not None and n_expected is None:
        n_expected = sum(1 for p in Path(data_dir).iterdir() if _NUM_CSV.match(p.name))
    for name, lines, rx, what in (("results.txt", preds, _PRED, "an integer 0-5"),
                                  ("time.txt", tms, _TIME, "a decimal with exactly 3 places")):
        if lines is None:
            continue
        bad = [(i + 1, ln) for i, ln in enumerate(lines) if not rx.match(ln)]
        for ln_no, ln in bad[:5]:
            errors.append(f"{name}: line {ln_no} is {ln!r}, expected {what}")
        if len(bad) > 5:
            errors.append(f"{name}: ... {len(bad) - 5} more bad lines")
        if n_expected is not None and len(lines) != n_expected:
            errors.append(f"{name}: {len(lines)} lines but {n_expected} samples")
    if preds is not None and tms is not None and len(preds) != len(tms):
        errors.append(f"results.txt has {len(preds)} lines but time.txt has {len(tms)}")
    return errors


def accuracy_against(results: str | Path, ground_truth: str | Path) -> float:
    pred = Path(results).read_text(encoding="utf-8").split()
    gt = Path(ground_truth).read_text(encoding="utf-8").split()
    if len(pred) != len(gt):
        raise ValueError(f"{len(pred)} predictions vs {len(gt)} ground-truth labels")
    return sum(a == b for a, b in zip(pred, gt)) / max(len(gt), 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results.txt")
    ap.add_argument("--time", default="time.txt")
    ap.add_argument("--data-dir", default=None, help="test dir; used to check the line count")
    ap.add_argument("--n", type=int, default=None, help="expected number of samples")
    ap.add_argument("--ground-truth", default=None, help="optional labels file for accuracy")
    args = ap.parse_args(argv)

    errors = check_outputs(args.results, args.time, args.data_dir, args.n)
    if errors:
        print("FORMAT CHECK: FAIL")
        for e in errors:
            print("  -", e)
        return 1
    n = len(Path(args.results).read_text(encoding="utf-8").split())
    times = [float(t) for t in Path(args.time).read_text(encoding="utf-8").split()]
    print(f"FORMAT CHECK: PASS ({n} samples)")
    if times:
        print(f"  time/sample: mean {sum(times) / len(times) * 1000:.3f} ms, "
              f"max {max(times) * 1000:.0f} ms, total {sum(times):.3f} s")
    if args.ground_truth:
        print(f"  accuracy vs {args.ground_truth}: {accuracy_against(args.results, args.ground_truth):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
