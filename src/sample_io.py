"""Reading test-style sample files (shared by infer.py and src.data). Owner: Ruaa.

Test directory format (spec section 9.1): ``1.csv, 2.csv, ..., N.csv``, one sample per file.
Observed format of the shipped eval files: a header row ``0,1,...,560`` and one data row,
no label column. The reader below also accepts files without a header and files that carry
a label column, so a format surprise in the hidden set does not crash inference.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

_NUMERIC_CSV = re.compile(r"^(\d+)\.csv$", re.IGNORECASE)


def numeric_csv_files(directory: str | Path) -> list[Path]:
    """Return ``<int>.csv`` files sorted by their NUMERIC stem (1, 2, ..., 10, 11, not 1, 10, 11, 2).

    Other files are ignored with a warning on stderr. Gaps in numbering produce a warning
    but do not stop processing.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Data directory not found: {directory}")
    numbered: list[tuple[int, Path]] = []
    for p in directory.iterdir():
        m = _NUMERIC_CSV.match(p.name)
        if m and p.is_file():
            numbered.append((int(m.group(1)), p))
        elif p.suffix.lower() == ".csv":
            print(f"[sample_io] WARNING: ignoring non-numeric CSV {p.name}", file=sys.stderr)
    numbered.sort(key=lambda t: t[0])
    ids = [i for i, _ in numbered]
    if ids and ids != list(range(1, len(ids) + 1)):
        print(f"[sample_io] WARNING: file numbers are not exactly 1..{len(ids)} "
              f"(first={ids[0]}, last={ids[-1]})", file=sys.stderr)
    return [p for _, p in numbered]


def _is_header(tokens: list[str]) -> bool:
    """A row is a header if any token is non-numeric, or if it is exactly 0,1,2,...,n-1
    (the training/eval CSVs use the column indices as header names)."""
    try:
        values = [float(t) for t in tokens]
    except ValueError:
        return True
    return all(v == i for i, v in enumerate(values))


def read_sample_csv(path: str | Path, label_column: str = "target",
                    n_features: int | None = None) -> np.ndarray:
    """Read one sample file into a float32 array of shape (n_rows, n_features).

    - header row auto-detected (see ``_is_header``)
    - a column named ``label_column`` is dropped if present
    - if there is no header and ``n_features`` is given and the row has exactly one extra
      value, the last value is assumed to be a label and dropped
    """
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty sample file: {path}")
    header = None
    first = [t.strip() for t in lines[0].split(",")]
    if _is_header(first):
        header, lines = first, lines[1:]
    if not lines:
        raise ValueError(f"Sample file has a header but no data row: {path}")
    arr = np.array([ln.split(",") for ln in lines], dtype=np.float32)
    if header is not None and label_column in header:
        arr = np.delete(arr, header.index(label_column), axis=1)
    elif header is None and n_features is not None and arr.shape[1] == n_features + 1:
        arr = arr[:, :-1]
    return arr
