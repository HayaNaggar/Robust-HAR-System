# Timeline

> **TODO: update the final deadline when it is officially announced.** The dates below assume
> the deadline is **Sat 12 Dec 2026**, with our internal submission on **Thu 10 Dec**.

| Date | Milestone | Owner(s) | Done |
|---|---|---|---|
| Fri 20 Nov | Workload split agreed | all | [x] |
| Sat 21 Nov | Kickoff meeting | all | [x] |
| Sun 29 Nov | Weekly sync | all | [x] |
| Wed 2 Dec | Skeleton, shared contracts, docs merged to `main` | Haya | [ ] |
| Wed 2 Dec | Everyone: clone, `pip install -r requirements-dev.txt`, `pre-commit install`, data extracted, `pytest` green | all | [ ] |
| Thu 3 Dec | **Every family has a LODO baseline logged** in `results/experiments.csv` | all | [ ] |
| Thu 3 Dec | Device-shift EDA notebook (`HA_01_eda.ipynb`, 4–5 report figures) + DATA.md "TO VERIFY" questions sent to TAs | Haya | [ ] |
| Fri 4 Dec | **Preprocessing steps merged** (robust scaling, clipping, offset handling, augmentation) | Asmahan | [ ] |
| Fri 4 Dec | **Feature-selection steps merged** (variance/corr/MI/PCA/LDA + cross-device stability) | Farah | [ ] |
| Sat 5 Dec | **Preprocessing + feature selection adopted by all families** (re-run baselines with them) | all | [ ] |
| Sat 5 Dec | 3 papers read and summarised in `literature/notes/<name>.md` | all | [ ] |
| **Sun 6 Dec** | **Sync #1.** **Tuned results logged** for every family (stratified tuning, LODO reporting). Pick 2–3 finalists | all | [ ] |
| Mon 7 Dec | Robustness experiments on finalists (augmentation, ensembles), accuracy-vs-runtime study | Asmahan, Farah, Ruaa | [ ] |
| Tue 8 Dec | Report draft: every section has text + figures from `experiments.csv` | all | [ ] |
| **Wed 9 Dec** | **Sync #2: MODEL FREEZE.** Fill `configs/final.yaml` (with `evidence` row), `python train.py`, commit config | Ruaa (+ all) | [ ] |
| Wed 9 Dec | **Docker build tested on a clean machine** (not the one that trained the model) | Haya | [ ] |
| Wed 9 Dec | Mock discussion: each member explains the whole pipeline | all | [ ] |
| Thu 10 Dec | BONUS: Hugging Face Spaces deployment (link in readme + report) | Ruaa | [ ] |
| Thu 10 Dec | `bash scripts/package_submission.sh <TEAM_NUMBER>`, unzip in a fresh folder, run infer + format check | Haya, Ruaa | [ ] |
| **Thu 10 Dec** | **Zip + report PDF submitted** (internal deadline) | all | [ ] |
| Sat 12 Dec | Official deadline (assumed; buffer only, nothing planned) | n/a | [ ] |
| TBA | Oral discussion: everyone can explain the whole pipeline (readme "Discussion prep") | all | [ ] |

## Sync agendas

**Sun 6 Dec (sync #1, ~1 h):** walk through `results/comparison_lodo.md`
(`python experiments/make_report_tables.py`); each owner gives a 3-minute summary of their
module; choose finalists; reassign anything blocked.

**Wed 9 Dec (sync #2, model freeze, ~1 h):** compare finalists on LODO accuracy (primary),
macro-F1, then ms/sample. Record the decision in `docs/DECISIONS.md`. After the freeze,
changes go only into the report, not the model.
