"""Metrics, confusion matrices and per-device / per-class reports (owner: Ruaa).

TODO (Ruaa, member 4). Workload: "Evaluation module (accuracy, macro-F1, confusion matrix,
per-device/per-class reports) + cross-device experiment: train on Device_A -> test on
Device_B and the reverse; analyse which classes break" (6 h). Metrics, per-class /
per-group reports and the confusion-matrix plot are done. Remaining:
- cross-device experiment (experiments/cross_device_errors.py). With the current archive
  that is Device_B <-> Eval (Device_A is empty, docs/DECISIONS.md D4)
- which classes break: per-device confusion matrices side by side + most-confused class
  pairs (Sitting <-> Standing is the classic one) for the error-analysis section
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import CLASS_NAMES

LABELS = list(CLASS_NAMES)


def compute_metrics(y_true, y_pred) -> dict:
    """accuracy, macro_f1, per_class_f1 {name: f1}, confusion (list of lists, rows=true)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per_cls = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_f1": {CLASS_NAMES[c]: float(v) for c, v in zip(LABELS, per_cls)},
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return pd.DataFrame({"class": [CLASS_NAMES[c] for c in LABELS], "precision": p,
                         "recall": r, "f1": f, "support": s})


def per_group_report(y_true, y_pred, groups) -> pd.DataFrame:
    """Accuracy and macro-F1 per device/group."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    rows = []
    for g in np.unique(groups):
        m = groups == g
        rows.append({"group": g, "n": int(m.sum()),
                     "accuracy": accuracy_score(y_true[m], y_pred[m]),
                     "macro_f1": f1_score(y_true[m], y_pred[m], labels=LABELS,
                                          average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def plot_confusion_matrix(y_true, y_pred, normalize: str | None = "true",
                          title: str | None = None, path=None) -> Figure:
    """Confusion-matrix heatmap. ``normalize`` in {None, 'true', 'pred', 'all'}.

    Uses matplotlib.figure.Figure directly (no pyplot), so it works headless; in a notebook,
    show it with ``display(fig)``.
    """
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize=normalize)
    fig = Figure(figsize=(6.5, 5.5), layout="constrained")
    ax = fig.add_subplot()
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, shrink=0.8)
    names = [CLASS_NAMES[c] for c in LABELS]
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "black")
    if title:
        ax.set_title(title)
    if path:
        fig.savefig(path, dpi=150)
    return fig
