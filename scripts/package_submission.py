#!/usr/bin/env python
"""Build the submission archive code_<TEAM>.zip (project document, section 5.2).

    python scripts/package_submission.py <TEAM_NUMBER>            # -> code_<TEAM_NUMBER>.zip

The zip is made from the last COMMIT (git archive HEAD), so it is exactly what is on the
branch: source, configs, readme.md, requirements.txt, Dockerfile, infer.py and the trained
model (models/final_model.pkl is tracked). Data, virtualenvs, caches and outputs are not in
git, so they are never included. Everything sits in one top folder code_<TEAM_NUMBER>/.

Checks before and after:
- refuses if tracked files have uncommitted changes (they would be missing from the zip)
- the zip must contain every required file
- models/final_model.json must describe the same pipeline as configs/final.yaml
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REQUIRED = ["infer.py", "readme.md", "requirements.txt", "Dockerfile", "models/final_model.pkl",
            "models/final_model.json", "configs/final.yaml", "src/pipeline.py", "train.py"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("team", help="team number, e.g. 7")
    ap.add_argument("--out-dir", default=str(REPO), help="where to write the zip (default: repo root)")
    args = ap.parse_args(argv)

    dirty = git("status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        print("Uncommitted changes in tracked files (they would NOT be in the zip):\n" + dirty,
              file=sys.stderr)
        print("Commit them first, then re-run.", file=sys.stderr)
        return 1

    for f in ["models/final_model.pkl", "models/final_model.json"]:
        if not (REPO / f).is_file():
            print(f"{f} not found: train (python train.py) and commit the model first.", file=sys.stderr)
            return 1

    # the shipped model must be the one configs/final.yaml describes
    import yaml
    cfg = yaml.safe_load((REPO / "configs" / "final.yaml").read_text(encoding="utf-8"))
    meta = json.loads((REPO / "models" / "final_model.json").read_text(encoding="utf-8"))
    keys = ["preprocess", "select", "model", "augment"]
    mismatch = [k for k in keys if cfg.get(k) != meta.get("config", {}).get(k)]
    if mismatch:
        print(f"models/final_model.json does not match configs/final.yaml on {mismatch}: "
              "retrain (python train.py) and commit the model first.", file=sys.stderr)
        return 1

    name = f"code_{args.team}"
    out = Path(args.out_dir) / f"{name}.zip"
    git("archive", "--format=zip", f"--prefix={name}/", "-o", str(out), "HEAD")

    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
    missing = [f for f in REQUIRED if f"{name}/{f}" not in names]
    if missing:
        print(f"{out} is missing required files: {missing}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(names)} entries) from commit "
          f"{git('rev-parse', '--short', 'HEAD').strip()}; model: {meta.get('name')}")
    print("Next: unzip it into a NEW folder and run the Docker check from readme.md there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
