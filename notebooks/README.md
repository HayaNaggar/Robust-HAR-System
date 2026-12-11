# notebooks/ (exploration only)

- Name: `<nn>_<topic>.ipynb`, numbered in order, e.g. `01_eda.ipynb`, `05_offsets.ipynb`.
- First cell: `import sys; sys.path.insert(0, "..")`, then `from src.data import load_all`.
- Reusable code moves to `src/`. Numbers you quote come from `experiments/` scripts logged to
  `results/experiments.csv`, not from notebook cells.
- Outputs are stripped on commit by the `nbstripout` pre-commit hook.
