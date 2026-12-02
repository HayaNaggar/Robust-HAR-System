# Report

- **Overleaf project:** TODO, paste the link here (course template; spec section 5).
- **Bibliography:** `report/references.bib`. Everyone appends; keys are `firstauthorYEARword`.
- **Rule:** every number in the report comes from a row of `results/experiments.csv`.
  Tables and figures come from `python experiments/make_report_tables.py`.
- Cross-review of sections follows the chain **1 → 2 → 3 → 4 → 1**: Asmahan reviews Haya's
  sections, Haya reviews Farah's, Farah reviews Ruaa's, Ruaa reviews Asmahan's.
- Draft complete: **Tue 8 Dec**. Final PDF submitted with the zip: **Thu 10 Dec**.

| Section (spec order) | Owner | Inputs | Status |
|---|---|---|---|
| Abstract | Haya | final numbers from model freeze | |
| Introduction | Haya | literature (Haya) | |
| System Overview: pipeline, models evaluated, architectural decisions | Haya | docs/CONTRACTS.md, docs/DECISIONS.md | |
| Related work on robustness | Asmahan | literature (all) | |
| Experimental Setup → Preprocessing | Asmahan | preprocessing ablation rows | |
| Experimental Setup → Feature selection | Farah | selection study rows | |
| Experimental Setup → CV strategy, hyperparameters, metrics | Farah | src/cv.py, model grids | |
| Results: comparative analysis | Ruaa | comparison_lodo.tex, figures | |
| Results: error analysis (confusion matrices, failure modes) | Ruaa | src/evaluate.py plots | |
| Conclusion: capabilities, limitations, future work | Haya | all | |
| Workload Distribution | Ruaa | docs/ROLES.md, git history | |
