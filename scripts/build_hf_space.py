#!/usr/bin/env python
"""Assemble the Hugging Face Space folder (BONUS deliverable, project document section 5.5).

    python scripts/build_hf_space.py                 # -> out/hf_space/  (upload its contents)

The Space is a Static Space: index.html runs app.py in the visitor's browser with Pyodide (free
accounts can no longer host server-side Gradio Spaces). The browser's scikit-learn / LightGBM
versions differ from ours, so instead of the pickle the Space gets an exported, version-independent
copy of models/final_model.pkl (deploy/hf_space/portable_model.py):
  models/preprocess.json   fitted preprocessing steps (rebuilt with src/preprocess.py)
  models/model.txt.gz      the LightGBM trees in LightGBM's text format

Steps: copy deploy/hf_space/ (index.html, style.css, app.py, portable_model.py, README.md with
the Space settings) and src/__init__.py, src/preprocess.py, src/sample_io.py; export the model; then, in a
fresh process from the assembled folder, check that the exported copy gives the same
probabilities as the pickle (on the training rows if data/ exists, plus damaged copies; else on
synthetic rows).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FILES = ["src/__init__.py", "src/preprocess.py", "src/sample_io.py"]
MODEL = REPO / "models" / "final_model.pkl"

CHECK = r"""
import sys, joblib, numpy as np
sys.path.insert(0, ".")
from portable_model import PortableModel
ref = joblib.load(sys.argv[1])
port = PortableModel("models")
X = np.load(sys.argv[2]).astype(np.float64); src = sys.argv[3]
rng = np.random.default_rng(0)
D = X.copy()                                   # damaged copies: offset + gain on a random block
for i in range(len(D)):
    a = rng.integers(0, D.shape[1] - 120); w = rng.integers(20, 120)
    D[i, a:a + w] = D[i, a:a + w] * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30)
Z = np.vstack([X, D])
diff = float(np.abs(ref.predict_proba(Z) - port.predict_proba(Z)).max())
same = bool((ref.predict(Z) == port.predict(Z)).all())
print(f"{len(Z)} rows ({src} + damaged copies): max probability difference {diff:.1e}, "
      f"same predictions: {same}")
sys.exit(0 if same and diff < 1e-9 else 1)
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/hf_space")
    args = ap.parse_args(argv)

    if not MODEL.is_file():
        print(f"missing {MODEL.relative_to(REPO)}: train and commit the model first", file=sys.stderr)
        return 1
    out = (REPO / args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO / "deploy" / "hf_space", out,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / f, out / f)

    import joblib
    sys.dont_write_bytecode = True                        # no __pycache__ in the upload folder
    sys.path[:0] = [str(REPO), str(out)]                  # repo's full src/ first; portable_model from out
    from portable_model import export
    model = joblib.load(MODEL)
    export(model, out / "models")

    try:                                                  # rows for the check
        from src.data import load_all
        X, src = load_all()[0], "training rows"
    except Exception:  # noqa: BLE001  (no data/ folder: synthetic rows still test the plumbing)
        X, src = np.random.default_rng(0).normal(size=(500, model.n_features_in_)), "synthetic rows"
    rows = Path(tempfile.mkdtemp()) / "rows.npy"
    np.save(rows, X)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", CHECK, str(MODEL), str(rows), src], cwd=out,
                       capture_output=True, text=True, env=env)
    shutil.rmtree(rows.parent, ignore_errors=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print("the exported model does NOT match final_model.pkl:\n" + r.stderr, file=sys.stderr)
        return 1
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"assembled {out} ({size:.1f} MB): " + ", ".join(sorted(
        str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
