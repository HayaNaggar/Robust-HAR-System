# notebooks/ (exploration only)

- Name: `<initials>_<nn>_<topic>.ipynb`, e.g. `HA_01_eda.ipynb`, `AS_01_offsets.ipynb`,
  `FA_01_mi.ipynb`, `RU_01_errors.ipynb`.
- First cell: `import sys; sys.path.insert(0, "..")`, then `from src.data import load_all`.
- Reusable code moves to `src/`. Numbers you quote come from `experiments/` scripts logged to
  `results/experiments.csv`, not from notebook cells.
- Outputs are stripped on commit by the `nbstripout` pre-commit hook.
