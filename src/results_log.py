"""Shared experiment log (owner: Haya). Every number quoted in the report must trace to a row
of ``results/experiments.csv``. Column meanings: docs/EXPERIMENTS.md.
"""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import REPO_ROOT

RESULTS_PATH = REPO_ROOT / "results" / "experiments.csv"
MEMBERS = ("haya", "asmahan", "farah", "ruaa")
COLUMNS = [
    "timestamp", "member", "family", "model", "preprocess", "selector", "protocol",
    "accuracy", "accuracy_std", "macro_f1", "per_device_accuracy", "fold_scores",
    "infer_ms_per_sample", "infer_ms_p95", "fit_time_s", "n_features_selected",
    "params", "git_commit", "notes",
]


def current_git_commit() -> str:
    """Short HEAD hash, with '-dirty' if the working tree has uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, default=str)
    return "" if v is None else v


def append_result(member: str, family: str, model: str, preprocess: str, selector: str,
                  protocol: str, metrics: dict, params: dict | None = None,
                  git_commit: str | None = None, notes: str = "",
                  path: str | Path | None = None) -> dict:
    """Append one row (fixed COLUMNS) and return it. ``metrics`` is the dict from cv.evaluate."""
    member = member.lower()
    if member not in MEMBERS:
        raise ValueError(f"member must be one of {MEMBERS}, got {member!r}")
    path = Path(path) if path else RESULTS_PATH
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "member": member, "family": family, "model": model,
        "preprocess": preprocess, "selector": selector, "protocol": protocol,
        "accuracy": metrics.get("accuracy"),
        "accuracy_std": metrics.get("accuracy_std"),
        "macro_f1": metrics.get("macro_f1"),
        "per_device_accuracy": metrics.get("per_device_accuracy", {}),
        "fold_scores": metrics.get("fold_scores", []),
        "infer_ms_per_sample": metrics.get("infer_ms_per_sample"),
        "infer_ms_p95": metrics.get("infer_ms_p95"),
        "fit_time_s": metrics.get("fit_time_s"),
        "n_features_selected": metrics.get("n_features_selected"),
        "params": params or {},
        "git_commit": git_commit or current_git_commit(),
        "notes": notes,
    }
    row = {k: _fmt(v) for k, v in row.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        with open(path, encoding="utf-8", newline="") as f:
            existing = next(csv.reader(f), [])
        if existing != COLUMNS:
            raise ValueError(f"{path} header does not match COLUMNS; do not edit the header by hand")
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        if new_file:
            w.writeheader()
        w.writerow(row)
    return row


def load_results(path: str | Path | None = None) -> pd.DataFrame:
    """Read the log; JSON columns stay as strings (use json.loads when needed)."""
    return pd.read_csv(Path(path) if path else RESULTS_PATH)
