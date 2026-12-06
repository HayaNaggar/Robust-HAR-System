#!/usr/bin/env python
"""Write K single-row CSVs (1.csv ... K.csv) from the training data to exercise infer.py (owner: Ruaa).

    python scripts/make_fake_test_dir.py --k 50                 # K rows from all devices -> out/fake_test
    python scripts/make_fake_test_dir.py --k 50 --group Device_B
    python scripts/make_fake_test_dir.py --k 30 --synthetic     # no real data needed (CI)

Output layout mirrors the hidden test format (spec section 9.1):
    <out>/data/1.csv ... K.csv      (header 0..560, one row, no label)
    <out>/ground_truth.txt          (line i = label of i.csv)

``--group`` is a device name (e.g. Device_B) or ``all`` (default). Note: both devices are in
the shipped model's training data, so accuracy on these files is NOT a generalisation estimate;
the files only check format, ordering and timing.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from src.config import get_seed, resolve_path  # noqa: E402
from src.data import load_all  # noqa: E402


def write_test_dir(X: np.ndarray, y: np.ndarray, feature_names: list[str], out: Path) -> Path:
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    header = ",".join(feature_names)
    # write in shuffled file order so a string/creation-order sort bug would surface
    order = np.random.default_rng(0).permutation(len(X))
    for i in order:
        with open(data / f"{i + 1}.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write(header + "\n" + ",".join(format(float(v), ".9g") for v in X[i]) + "\n")
    with open(out / "ground_truth.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{int(v)}\n" for v in y))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", default="out/fake_test")
    ap.add_argument("--group", default="all", help="device to sample from, or 'all'")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic data instead")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    seed = get_seed() if args.seed is None else args.seed

    tmp = None
    root = args.data_root
    if args.synthetic:
        from src.synthetic import make_synthetic_dataset
        tmp = tempfile.mkdtemp(prefix="har_synth_")
        root = make_synthetic_dataset(tmp, seed=seed)
    try:
        X, y, groups, fnames = load_all(root)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    group = None if args.group == "all" else args.group
    idx = np.arange(len(y)) if group is None else np.flatnonzero(groups == group)
    if len(idx) == 0:
        raise SystemExit(f"group {group!r} not found; available: {sorted(set(groups))}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(args.k, len(idx)), replace=False)
    out = resolve_path(args.out)
    data = write_test_dir(X[pick], y[pick], fnames, out)
    print(f"[fake_test] wrote {len(pick)} files from group {group or 'ALL'} to {data}")
    print(f"[fake_test] ground truth: {out / 'ground_truth.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
