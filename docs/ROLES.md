# Roles and ownership

Everyone owns **36 h** of their own module + **~6 h shared** work (syncs, reviews, report
integration, discussion prep). Owning a module does **not** excuse anyone from knowing the
rest: in the oral discussion each member is asked about the whole pipeline.

## Responsibilities

| | Haya | Asmahan | Farah | Ruaa |
|---|---|---|---|---|
| **Module** | Data, device-shift EDA, CV protocol, packaging (Docker, readme) | Preprocessing & robustness (calibration offsets, robust scaling, outliers, augmentation) | Feature selection & dimensionality reduction, accuracy-vs-runtime study | Evaluation, cross-device experiments, infer.py, final model selection |
| **Grading phase led** | Problem Understanding & System Design | Preprocessing & FE (preprocessing half) | Preprocessing & FE (feature half) + Model Selection | Experimental Evaluation & Analysis |
| **Model family** | SVM (linear + RBF) | LogReg, LDA/QDA, KNN | RF, XGBoost/LightGBM | MLP, 1D-CNN |
| **Literature (3 papers)** | Domain generalisation / cross-device HAR | Calibration offsets, robust scaling, augmentation | Feature selection for HAR, efficient models | HAR evaluation under shift, deep HAR |
| **Report sections** | Abstract, Intro, System Overview, Conclusion | Exp. Setup → Preprocessing; related work on robustness | Exp. Setup → Feature selection, CV strategy, hyperparameters | Results, error analysis, Workload Distribution |

## File ownership

The owner reviews every PR touching their files; see docs/CONTRIBUTING.md.

| Member | Files |
|---|---|
| **Haya** | `src/data.py`, `src/cv.py`, `src/results_log.py`, `src/config.py`, `src/synthetic.py`, `src/models/svm.py`, `configs/cv.yaml`, `Dockerfile`, `.dockerignore`, `readme.md`, `requirements*.txt`, `scripts/package_submission.sh`, `tests/test_data.py`, `tests/test_cv.py`, `docs/DATA.md`, `data/README.md`, `notebooks/HA_*` |
| **Asmahan** | `src/preprocess.py`, `src/augment.py`, `src/models/linear.py`, `experiments/ablation_scaling.py` (to create), `notebooks/AS_*` |
| **Farah** | `src/features.py`, `src/models/trees.py`, `experiments/make_report_tables.py`, accuracy-vs-runtime study scripts, `notebooks/FA_*` |
| **Ruaa** | `infer.py`, `train.py`, `configs/final.yaml`, `src/evaluate.py`, `src/sample_io.py`, `src/models/nn.py`, `scripts/check_output_format.py`, `scripts/make_fake_test_dir.py`, `tests/test_infer_format.py`, `notebooks/RU_*` |
| **Shared** (2 reviewers) | `src/pipeline.py`, `src/models/__init__.py`, `tests/test_pipeline_contract.py`, `tests/conftest.py`, `docs/CONTRACTS.md`, `docs/DECISIONS.md`, `.github/workflows/ci.yml`, `results/experiments.csv` (append-only) |
| **Everyone** (own section/file) | `literature/notes/<name>.md`, `literature/README.md` (own rows), `report/references.bib` (append) |

## Hours budget (per person)

| Block | Hours |
|---|---|
| Own module (code + experiments) | ~20 |
| Own model family (baseline, tuning, LODO results) | ~8 |
| Literature (3 papers + notes) | ~4 |
| Report sections | ~4 |
| **Own total** | **36** |
| Shared: syncs (Sun 6, Wed 9 Dec), PR reviews, report integration, discussion prep | ~6 |
