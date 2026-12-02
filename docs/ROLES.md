# Roles and ownership

Everyone owns **36 h** of their own module + **~6 h shared** work (syncs, reviews, report
integration, discussion prep). Owning a module does **not** excuse anyone from knowing the
rest: in the oral discussion each member is asked about the whole pipeline.

## Team

| Member # | Name | Short name |
|---|---|---|
| 1 | Asmahan Ibrahim Yosef | Asmahan |
| 2 | Haya Ahmed Abdelsalam | Haya |
| 3 | Farah Ahmed Galal | Farah |
| 4 | Ruaa Amr Farouk | Ruaa |

Member numbers set the review chain **1 → 2 → 3 → 4 → 1** (Asmahan → Haya → Farah → Ruaa →
Asmahan), used for both code PRs and report sections (docs/CONTRIBUTING.md).

## Responsibilities

| | Haya (#2) | Asmahan (#1) | Farah (#3) | Ruaa (#4) |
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

## Detailed tasks and hours (from the workload split, 20 Nov 2026)

Each member: **36 h owned + ~6 h shared ≈ 42 h** over 3 weeks (≈14 h/week).

### Member 1: Asmahan, preprocessing & robustness (36 h)

| Task | Output | Hours |
|---|---|---|
| Literature: 3 papers on calibration offsets, robust scaling, sensor augmentation | Notes + BibTeX | 3 |
| Calibration-offset handling: per-sample / per-device standardisation, mean removal | Transformer + comparison | 7 |
| Robust scaling (RobustScaler, quantile) + outlier detection/clipping | Transformer + comparison | 5 |
| Augmentation simulating unseen devices (random gain, offset, noise on features) | `src/augment.py` + ablation | 5 |
| Package preprocessing as one sklearn Pipeline step used by everyone and by infer.py | `src/preprocess.py` | 3 |
| Linear family: Logistic Regression, LDA/QDA, KNN | Tuned models + results table | 7 |
| Report: Preprocessing section, robustness ablation table, related work on calibration | ~2.5 pages | 6 |

### Member 2: Haya, data, device shift, CV protocol & packaging (36 h)

| Task | Output | Hours |
|---|---|---|
| Shared GitHub repo, folder structure, data loader for Device_A / Device_B | `src/data.py`, repo skeleton | 4 |
| EDA: class balance, per-device feature distributions, offset/drift between devices | EDA notebook + 4–5 figures for report | 6 |
| CV protocol: leave-one-device-out + stratified split; shared `evaluate()` | `src/cv.py` | 4 |
| Literature: 3 papers on domain generalisation / cross-device HAR | Notes + BibTeX | 3 |
| SVM family: linear & RBF, grid/random search on C, gamma | Tuned SVM + results table | 8 |
| Dockerfile, requirements.txt, readme.md; test the build on a clean machine | Working Docker image + README | 5 |
| Report: Abstract, Introduction, System Overview + pipeline diagram, Conclusion | ~2.5 pages | 6 |

### Member 3: Farah, feature selection & dimensionality reduction (36 h)

| Task | Output | Hours |
|---|---|---|
| Literature: 3 papers on feature selection for HAR and efficient classifiers | Notes + BibTeX | 3 |
| Filtering: near-zero variance, highly correlated features | Selector + feature count before/after | 4 |
| Mutual information / model-importance selection; features stable across devices | Selector + ranked list | 5 |
| PCA / LDA projection comparison | Comparison table | 4 |
| Accuracy-vs-runtime study (runtime is in the ranking formula) | Plot: features vs accuracy vs ms/sample | 4 |
| Tree family: Random Forest, XGBoost / LightGBM tuning | Tuned models + results table | 10 |
| Report: feature-selection criteria, CV strategy, hyperparameter tables | ~2.5 pages | 6 |

### Member 4: Ruaa, evaluation, cross-device experiments, inference & final model selection (36 h)

| Task | Output | Hours |
|---|---|---|
| Literature: 3 papers on HAR evaluation under shift and deep HAR models | Notes + BibTeX | 3 |
| Evaluation module (accuracy, macro-F1, confusion matrix, per-device/per-class) + cross-device experiments; which classes break | `src/evaluate.py` | 6 |
| infer.py: numeric order, results.txt + time.txt (3 decimals, timer after CSV load → after prediction) | infer.py + format checker | 5 |
| Final model selection & ensembling across all 4 families; lead the model-freeze meeting | Final model.pkl choice | 5 |
| BONUS: Hugging Face Spaces deployment | Live link | 2 |
| Neural family: MLP and 1D-CNN in PyTorch (keep small for runtime) | Tuned models + results table | 9 |
| Report: Results, comparative analysis, confusion-matrix error analysis, Workload Distribution | ~2.5 pages | 6 |

### Shared by all four (~6 h each)

- Kickoff meeting (Sat 21 Nov) and syncs (Sun 29 Nov, Sun 6 Dec, Wed 9 Dec).
- Model-freeze meeting: compare all families on the same CV table and pick the final model or ensemble.
- Cross-review **1 → 2 → 3 → 4 → 1**: each person reviews the next person's report sections and PRs.
- Mock discussion: everyone explains the whole pipeline, not only their part. Attendance and
  understanding are graded individually.
