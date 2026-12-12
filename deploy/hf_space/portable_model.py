"""Version-independent copy of models/final_model.pkl for the Hugging Face Space.

The Space runs in the visitor's browser (Pyodide), whose scikit-learn and LightGBM
versions differ from the ones the pickle was saved with, so a pickle is not guaranteed to load.
scripts/build_hf_space.py therefore exports the SAME fitted model as
  models/preprocess.json : each preprocessing step's class, parameters and fitted arrays
  models/model.txt.gz    : the LightGBM trees in LightGBM's own text format (gzipped)
and checks that this copy gives the same probabilities as the pickle. Here the steps are rebuilt
from src/preprocess.py (same code as training) and the trees are loaded with lightgbm.Booster.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np


def export(pipeline, out_dir: Path) -> None:
    """Write preprocess.json + model.txt for a fitted pipeline (preprocess -> passthrough -> LGBM)."""
    pre, select, clf = (pipeline.named_steps[k] for k in ("preprocess", "select", "model"))
    if select != "passthrough":
        raise ValueError("export supports select='passthrough' only")
    steps = pre.steps if hasattr(pre, "steps") else [("preprocess", pre)]

    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, range):
            return list(v)
        if isinstance(v, np.generic):
            return v.item()
        return v

    spec = {"classes": plain(np.asarray(clf.classes_)), "n_features": int(pipeline.n_features_in_),
            "steps": [{"name": n, "class": type(s).__name__,
                       "params": {k: plain(v) for k, v in s.get_params().items()},
                       "fitted": {k: plain(v) for k, v in vars(s).items()
                                  if k.endswith("_") and not k.startswith("_")}}
                      for n, s in steps]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preprocess.json").write_text(json.dumps(spec), encoding="utf-8")
    text = clf.booster_.model_to_string().encode("utf-8")
    (out_dir / "model.txt.gz").write_bytes(gzip.compress(text, compresslevel=9, mtime=0))


class PortableModel:
    """predict / predict_proba like the pickled pipeline, built from the exported files."""

    def __init__(self, models_dir: Path):
        import lightgbm as lgb
        from sklearn.preprocessing import RobustScaler, StandardScaler

        from src import preprocess as P

        spec = json.loads((Path(models_dir) / "preprocess.json").read_text(encoding="utf-8"))
        known = {"RobustScaler": RobustScaler, "StandardScaler": StandardScaler}
        self.steps = []
        for st in spec["steps"]:
            cls = known.get(st["class"]) or getattr(P, st["class"])
            est = cls(**st["params"])
            for k, v in st["fitted"].items():
                setattr(est, k, np.asarray(v) if isinstance(v, list) else v)
            self.steps.append(est)
        data = (Path(models_dir) / "model.txt.gz").read_bytes()
        if data[:2] == b"\x1f\x8b":           # gzip magic; a web server may already have unzipped it
            data = gzip.decompress(data)
        text = data.decode("utf-8")
        self.booster = lgb.Booster(model_str=text)
        self.classes_ = np.asarray(spec["classes"])
        self.n_features_in_ = int(spec["n_features"])

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        for est in self.steps:
            X = est.transform(X)
        return X

    def predict_proba(self, X) -> np.ndarray:
        return np.asarray(self.booster.predict(self.transform(X), num_threads=1))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
