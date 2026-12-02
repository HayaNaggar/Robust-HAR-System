#!/usr/bin/env bash
# Build code_<TEAM_NUMBER>.zip for submission (owner: Haya).
#
#   bash scripts/package_submission.sh <TEAM_NUMBER>        # or: TEAM_NUMBER=7 bash scripts/...
#
# Includes the source, configs, docs, readme.md, requirements.txt, Dockerfile and
# models/final_model.pkl. Excludes data/, .git/, virtualenvs, caches, outputs, and existing
# zips. Notebooks are included with their outputs stripped.
# Uses Python's zipfile, so it works in Git Bash on Windows without a `zip` binary.
set -euo pipefail

TEAM_NUMBER="${1:-${TEAM_NUMBER:-}}"
if [[ -z "${TEAM_NUMBER}" ]]; then
  echo "usage: bash scripts/package_submission.sh <TEAM_NUMBER>" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${REPO_ROOT}/code_${TEAM_NUMBER}.zip"
PY="${PYTHON:-python}"

if [[ ! -f "${REPO_ROOT}/models/final_model.pkl" ]]; then
  echo "ERROR: models/final_model.pkl missing. Run: python train.py" >&2
  exit 1
fi

"${PY}" - "${REPO_ROOT}" "${OUT}" <<'PYEOF'
import json, sys, zipfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
EXCLUDE_DIRS = {".git", "data", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
                ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints", "out", "tmp", ".idea",
                ".vscode", ".claude"}
EXCLUDE_SUFFIX = {".zip", ".7z", ".pyc", ".pyo"}
EXCLUDE_NAMES = {"results.txt", "time.txt", ".DS_Store", "Thumbs.db"}

def strip_nb(path: Path) -> bytes:
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return json.dumps(nb, indent=1, ensure_ascii=False).encode("utf-8")

n, total = 0, 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() or any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.suffix in EXCLUDE_SUFFIX or p.name in EXCLUDE_NAMES:
            continue
        arc = rel.as_posix()
        if p.suffix == ".ipynb":
            data = strip_nb(p)
            zf.writestr(arc, data)
            total += len(data)
        else:
            zf.write(p, arc)
            total += p.stat().st_size
        n += 1
print(f"wrote {out.name}: {n} files, {total / 1e6:.1f} MB uncompressed, "
      f"{out.stat().st_size / 1e6:.1f} MB zipped")
with zipfile.ZipFile(out) as zf:
    names = set(zf.namelist())
for required in ("infer.py", "readme.md", "requirements.txt", "Dockerfile", "models/final_model.pkl"):
    print(("  ok      " if required in names else "  MISSING ") + required)
PYEOF
