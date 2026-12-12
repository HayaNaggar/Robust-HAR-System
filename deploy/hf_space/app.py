"""Hugging Face Space: live demo of the shipped HAR model (models/final_model.pkl).

Runs entirely in the visitor's browser: index.html loads Pyodide (Python compiled to
WebAssembly), copies this file and the model into it, and calls ``legend_html()`` and
``predict_json()``. Free Hugging Face accounts can only host Static Spaces, hence no server.
The model is the exported, version-independent copy of final_model.pkl (portable_model.py;
identical predictions, checked by scripts/build_hf_space.py).

Upload one or more CSV files in the test format (header 0..560, one row each, like the hidden
test set) or one CSV with many rows (an optional ``target`` column marks predictions right or
wrong). Optionally damage the rows first (offset / gain on a block of columns, like an unseen
phone's calibration error) to see that the predictions hold. Each prediction is shown as a card
with a small animated figure of the activity (inline SVG, animated by style.css).

Local check without a browser:  python app.py out/space_test/data/*.csv
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from portable_model import PortableModel
from src.sample_io import read_sample_csv

APP_DIR = Path(__file__).resolve().parent
MODEL = PortableModel(APP_DIR / "models")
N_FEATURES = MODEL.n_features_in_
MODEL.predict(np.zeros((1, N_FEATURES)))  # warm-up
MAX_CARDS = 60  # cards drawn; the full list is always in the table

# label -> (name, colour, moving?)
ACTIVITIES = {
    0: ("Walking", "#F97316", True),
    1: ("Walking upstairs", "#E11D48", True),
    2: ("Walking downstairs", "#A855F7", True),
    3: ("Sitting", "#0EA5E9", False),
    4: ("Standing", "#14B8A6", False),
    5: ("Laying", "#6366F1", False),
}

# ----------------------------------------------------------------------------- figures
def _person(dx: float = 0, dy: float = 0) -> str:
    """Stick figure standing with its feet at (dx, dy)."""
    return (f'<g transform="translate({dx},{dy})">'
            '<circle class="head" cx="0" cy="-70" r="9"/>'
            '<line x1="0" y1="-60" x2="0" y2="-32"/>'
            '<line class="limb arm-a" x1="0" y1="-56" x2="0" y2="-34"/>'
            '<line class="limb arm-b" x1="0" y1="-56" x2="0" y2="-34"/>'
            '<line class="limb leg-a" x1="0" y1="-32" x2="0" y2="0"/>'
            '<line class="limb leg-b" x1="0" y1="-32" x2="0" y2="0"/>'
            '</g>')


_STAIRS = ('<polyline class="prop" points="0,112 22,112 22,96 46,96 46,80 70,80 70,64 94,64 94,48 120,48"/>'
           f'<g class="climb"><g transform="scale(.66)">{_person()}</g></g>')

FIGURES = {
    0: ('<line class="prop dash" x1="-22" y1="106" x2="142" y2="106"/>'
        f'<g class="bob">{_person(60, 104)}</g>', "walk"),
    1: (_STAIRS, "walk up"),
    2: (f'<g transform="translate(120,0) scale(-1,1)">{_STAIRS}</g>', "walk down"),
    3: ('<path class="prop" d="M44 78 H82 V38 M48 78 V104 M78 78 V104"/>'
        '<line class="prop" x1="16" y1="106" x2="104" y2="106"/>'
        '<g class="breathe"><circle class="head nod" cx="66" cy="30" r="9"/>'
        '<line x1="66" y1="40" x2="68" y2="72"/><polyline points="66,48 54,62 40,64"/></g>'
        '<polyline points="68,74 40,74 40,102"/>', "sit"),
    4: ('<line class="prop" x1="24" y1="106" x2="96" y2="106"/>'
        f'<g class="sway">{_person(60, 104)}</g>', "stand"),
    5: ('<path class="prop" d="M8 92 H112 M12 92 V106 M108 92 V106"/>'
        '<ellipse class="pillow" cx="24" cy="87" rx="13" ry="5"/>'
        '<g class="breathe-h"><circle class="head" cx="26" cy="72" r="9"/>'
        '<line x1="36" y1="78" x2="72" y2="80"/><polyline points="44,79 58,86 70,84"/></g>'
        '<line x1="72" y1="80" x2="106" y2="81"/><line x1="72" y1="80" x2="104" y2="86"/>'
        '<text class="z z1" x="46" y="58">z</text><text class="z z2" x="56" y="46">z</text>'
        '<text class="z z3" x="68" y="32">Z</text>', "lay"),
}


def figure(label: int) -> str:
    body, cls = FIGURES[label]
    return f'<svg class="har-svg {cls}" viewBox="0 0 120 120" aria-hidden="true">{body}</svg>'


# ----------------------------------------------------------------------------- html pieces
def _card(label: int, title: str, conf: float, correct: bool | None, big: bool = False) -> str:
    name, colour, moving = ACTIVITIES[label]
    chip = ""
    if correct is not None:
        chip = ('<span class="chip ok">correct</span>' if correct
                else '<span class="chip bad">wrong</span>')
    unsure = '<span class="chip unsure">uncertain</span>' if conf < 60 else ""
    return (f'<div class="har-card{" big" if big else ""}" style="--c:{colour}">'
            f'<div class="har-fig">{figure(label)}</div>'
            f'<div class="har-meta"><div class="har-file">{html.escape(title)}</div>'
            f'<div class="har-act">{name}</div>'
            f'<div class="har-kind">{"moving" if moving else "still"} · class {label}</div>'
            f'<div class="har-bar"><span style="width:{conf:.0f}%"></span></div>'
            f'<div class="har-conf">{conf:.0f}% confident {chip}{unsure}</div></div></div>')


def legend_html(note: str = "") -> str:
    tiles = "".join(
        f'<div class="har-legend-item" style="--c:{c}"><div class="har-fig">{figure(k)}</div>'
        f'<div class="har-act">{n}</div><div class="har-kind">class {k}</div></div>'
        for k, (n, c, _) in ACTIVITIES.items())
    msg = f'<div class="har-note">{html.escape(note)}</div>' if note else ""
    return (f'<div class="har-results">{msg}<div class="har-section">What the model recognises</div>'
            f'<div class="har-legend">{tiles}</div>'
            '<div class="har-hint">Upload CSV files on the left to see predictions here.</div></div>')


def results_html(preds: list[dict], errors: list[str], acc: float | None, damage: str) -> str:
    n = len(preds)
    ms = np.mean([p["ms"] for p in preds]) if n else 0.0
    tiles = [("rows predicted", f"{n}"), ("avg time / row", f"{ms:.2f} ms")]
    if acc is not None:
        tiles.append(("accuracy vs target", f"{100 * acc:.1f}%"))
    stats = "".join(f'<div class="har-stat"><div class="v">{v}</div><div class="k">{k}</div></div>'
                    for k, v in tiles)

    counts = Counter(p["label"] for p in preds)
    seg = "".join(f'<span style="flex:{counts[k]};background:{ACTIVITIES[k][1]}" '
                  f'title="{ACTIVITIES[k][0]}: {counts[k]}"></span>'
                  for k in ACTIVITIES if k in counts)
    keys = "".join(f'<span><i style="background:{ACTIVITIES[k][1]}"></i>{ACTIVITIES[k][0]} '
                   f'<b>{counts[k]}</b></span>' for k in ACTIVITIES if k in counts)
    dist = (f'<div class="har-dist">{seg}</div><div class="har-keys">{keys}</div>' if n > 1 else "")

    shown = preds[:MAX_CARDS]
    cards = "".join(_card(p["label"], p["title"], p["conf"], p["correct"], big=(n == 1)) for p in shown)
    more = (f'<div class="har-hint">Showing the first {MAX_CARDS} of {n}; '
            'all rows are in the table below.</div>' if n > MAX_CARDS else "")
    notes = ""
    if damage:
        notes += f'<div class="har-note warn">{html.escape(damage)}</div>'
    for e in errors:
        notes += f'<div class="har-note bad">{html.escape(e)}</div>'
    grid = f'<div class="har-grid{" single" if n == 1 else ""}">{cards}</div>' if n else ""
    return (f'<div class="har-results">{notes}<div class="har-stats">{stats}</div>{dist}'
            f'{grid}{more}</div>')


# ----------------------------------------------------------------------------- prediction
def _sort_key(path: Path):
    m = re.match(r"^(\d+)\.csv$", path.name, re.IGNORECASE)
    return (0, int(m.group(1)), "") if m else (1, 0, path.name)  # 1.csv, 2.csv, ..., 10.csv first


def _labels(path: Path) -> np.ndarray | None:
    """The ``target`` column if the file has one (for accuracy), else None."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    if "target" not in header:
        return None
    col = header.index("target")
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=[col], ndmin=1).astype(int)


def table_html(preds: list[dict]) -> str:
    rows = "".join(f'<tr><td>{html.escape(p["file"])}</td><td>{p["row"]}</td><td>{p["label"]}</td>'
                   f'<td>{ACTIVITIES[p["label"]][0]}</td><td>{p["conf"]:.1f}</td><td>{p["ms"]:.2f}</td></tr>'
                   for p in preds)
    return ('<table><thead><tr><th>file</th><th>row</th><th>class</th><th>activity</th>'
            f'<th>confidence %</th><th>ms</th></tr></thead><tbody>{rows}</tbody></table>')


def predict(paths, offset=0.0, gain=1.0, block_start=300, block_width=100) -> dict:
    """Predict every row of every file. Returns html (cards), table (html), results (results.txt text)."""
    paths = sorted((Path(p) for p in paths), key=_sort_key)
    s = slice(int(block_start), min(int(block_start) + int(block_width), N_FEATURES))
    preds, errors = [], []
    for path in paths:
        try:
            X = read_sample_csv(path, n_features=N_FEATURES)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{path.name}: could not be read ({e})")
            continue
        if X.shape[1] != N_FEATURES:
            errors.append(f"{path.name}: {X.shape[1]} values per row, expected {N_FEATURES}")
            continue
        X = X.astype(np.float64)
        X[:, s] = X[:, s] * gain + offset          # simulated device damage (0 / 1 = none)
        y = _labels(path)
        for i, x in enumerate(X):
            t0 = time.perf_counter()               # same timing rule as infer.py: one row at a time
            proba = MODEL.predict_proba(x[None, :])[0]
            ms = (time.perf_counter() - t0) * 1000
            k = int(np.argmax(proba))
            label = int(MODEL.classes_[k])
            preds.append({"file": path.name, "row": i + 1, "label": label, "conf": 100 * float(proba[k]),
                          "ms": ms, "title": path.name if len(X) == 1 else f"{path.name} · row {i + 1}",
                          "correct": None if y is None else label == int(y[i])})

    if not preds:
        return {"html": legend_html("No rows could be predicted. " + " ".join(errors)), "table": "", "results": ""}
    labelled = [p["correct"] for p in preds if p["correct"] is not None]
    acc = float(np.mean(labelled)) if labelled else None
    damage = ""
    if offset != 0 or gain != 1:
        damage = (f"Simulated phone: columns {s.start}–{s.stop - 1} were changed to "
                  f"value × {gain:g} {offset:+g} before predicting.")
    return {"html": results_html(preds, errors, acc, damage), "table": table_html(preds),
            "results": "".join(f"{p['label']}\n" for p in preds)}   # same format as infer.py


def predict_json(paths, offset, gain, block_start, block_width) -> str:
    """Entry point for index.html (JSON is the simplest way to hand a dict to JavaScript)."""
    return json.dumps(predict(list(paths), float(offset), float(gain), int(block_start), int(block_width)))


if __name__ == "__main__":
    r = predict(sys.argv[1:])
    print(r["results"], end="")
