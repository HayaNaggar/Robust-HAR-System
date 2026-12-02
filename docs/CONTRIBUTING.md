# Contributing

## Setup (once per clone)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pre-commit install                                      # nbstripout + large-file guard
```

## Branches and PRs

- **Never push to `main`.** One branch per person and feature, named `<name>/<topic>`:
  `haya/cv-protocol`, `asmahan/robust-scaling`, `farah/mi-selection`, `ruaa/mlp-tuning`.
- **Small PRs**: one feature or one study each. Aim for under ~300 changed lines; split
  bigger work.
- CI (`pytest`) must be green before merge.
- **Review chain 1 → 2 → 3 → 4 → 1** (member numbers in docs/ROLES.md): Asmahan → Haya →
  Farah → Ruaa → Asmahan. Your PR (and your report sections) are reviewed by the next person
  in the chain:

  | Author | Reviewer |
  |---|---|
  | Asmahan (#1) | Haya (#2) |
  | Haya (#2) | Farah (#3) |
  | Farah (#3) | Ruaa (#4) |
  | Ruaa (#4) | Asmahan (#1) |

- **Don't edit another owner's file without a PR they review** (ownership: docs/ROLES.md). If
  you need a change in someone else's file, open the PR and request them as an extra
  reviewer, or ask them to make it.
- **Shared files** (`src/pipeline.py`, `src/models/__init__.py`, contract tests, CONTRACTS.md)
  need 2 approvals. Contract changes need all 4 and a DECISIONS.md entry.
- Rebase on `main` before asking for review; squash-merge.

## Experiments

- **Seed everything.** Use `src.config.get_seed()` / factory defaults. No unseeded `np.random`.
- **Log every experiment you'd quote** with `append_result(...)` (docs/EXPERIMENTS.md).
  Commit your code first so the row's `git_commit` points to code that exists.
- `results/experiments.csv` is **append-only**. Never edit or delete rows; add a corrected
  row and explain it in `notes`. To avoid merge conflicts, pull right before running and
  commit the new rows on their own.
- Headline numbers use `protocol="lodo"`. `stratified` is for tuning only.

## Notebooks

- Notebooks are for **exploration only**. Anything reusable goes into `src/`.
- Name them `<initials>_<nn>_<topic>.ipynb`: `HA_01_eda.ipynb`, `AS_01_offsets.ipynb`,
  `FA_01_mi.ipynb`, `RU_01_errors.ipynb`.
- **Clear outputs before committing.** The `nbstripout` pre-commit hook does this
  automatically once you have run `pre-commit install`.
- Load data with `from src.data import load_all`, never by path.

## Code style

- Python 3.11, type hints on public functions, docstrings that state shapes.
- New preprocessing / selection / model = new registry entry, plus a passing
  `tests/test_pipeline_contract.py`, which is parametrised over the registries automatically.
- Keep `infer.py` lean: nothing that is not needed at prediction time.
