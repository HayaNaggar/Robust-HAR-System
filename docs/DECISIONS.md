# Decision log

Newest last. Each entry: date, decision, why, who. Changing a decision = a new entry, not an edit.

### D1 (Wed 2 Dec 2026): CV protocol: LODO headline, stratified for tuning
- **Decision:** Every reported robustness number uses leave-one-device-out (`src/cv.py`,
  `protocol="lodo"`). `StratifiedKFold(5)` on pooled data is used only for hyperparameter tuning.
- **Why:** The hidden test set comes from unseen devices. Stratified CV mixes devices across
  folds and overestimates accuracy under device shift.
- **Who:** team (proposed in the skeleton, to confirm at first sync).

### D2 (Wed 2 Dec 2026): Single-row-compatible preprocessing only
- **Decision:** Preprocessing and selection steps must be fitted transformers that work on one
  row. No per-device statistics at test time.
- **Why:** `infer.py` gets one sample per file from an unknown device. Per-device
  normalisation cannot be computed there. Per-device tricks are allowed during training only,
  if the test-time path stays single-row.
- **Who:** team.

### D3 (Wed 2 Dec 2026): Model artifact = one joblib-pickled sklearn Pipeline
- **Decision:** `train.py` saves the whole fitted Pipeline (preprocess → select → model) to
  `models/final_model.pkl` with joblib. `infer.py` loads only that file. Augmentation wrappers
  are unwrapped before saving.
- **Why:** One file means no train/test skew between separately saved scalers and models. It
  is also trivial to load in Docker. Versions are pinned in `requirements.txt` so the pickle
  loads.
- **Who:** team.

### D4 (Wed 2 Dec 2026, PENDING TEAM CONFIRMATION): Using `eval_data/` as the second LODO domain
- **Context:** Device_A is empty in the archive (docs/DATA.md TO VERIFY #1), so LODO over
  devices is impossible. The archive includes a labelled, test-format `eval_data/` set
  (3,090 samples) whose distribution clearly differs from Device_B.
- **Decision (provisional):** `load_all()` adds `eval_data/` as group `"Eval"`, so LODO is
  Device_B ↔ Eval. The shipped model trains on devices only (`final.yaml: train_groups:
  [Device_A, Device_B]`). Adding `Eval` to training is decided at model freeze, after the TAs
  answer whether that is allowed and whether eval_data matches the hidden test devices.
- **Revisit when:** Device_A arrives (LODO then gets 3 folds automatically), or the TAs answer.
- **Who:** Haya (proposal), to confirm at sync.

### D5 (Wed 2 Dec 2026): Python 3.11 with pins limited to 3.11-compatible releases
- **Decision:** `requirements.txt` pins scipy 1.17.1 and xgboost 3.2.0. Newer releases
  require Python ≥ 3.12 and would not install in `python:3.11-slim`.
- **Why:** The spec fixes Docker on python:3.11-slim. The final model must be trained with
  the pinned versions.
- **Who:** Haya.

### D6 (Sun 6 Dec 2026, PENDING TEAM DECISION): how to select hyperparameters under device shift
- **Context:** D1 says to tune with stratified CV. The SVM study (`experiments/run_svm.py`,
  `results/svm_grid.csv`, `results/figures/svm_rbf_grid_*.png`) shows that stratified CV
  picks settings that fail across devices:
  - RBF SVM (block_centre): stratified picks C=10, gamma=1e-3 (0.947 stratified), which
    scores **0.475 under LODO**. The LODO-best is C=100, gamma=1e-5 (**0.926 LODO**,
    0.935 stratified).
  - Stratified accuracy is ~0.93–0.95 for almost the whole grid, so it barely separates
    the settings. LODO separates them strongly.
  - Linear SVM is far less sensitive: stratified picks C=0.1 (0.926 LODO) and LODO picks
    C=0.01 (0.937 LODO).
- **Options:**
  1. Keep D1 (stratified). This is clean, but for RBF it is demonstrably wrong.
  2. Select by LODO. Right for robustness, but LODO is then also the reported score, so it
     is optimistic. With only 2 groups, there is no independent check.
  3. Select by LODO, but within a stratified-tolerance band (e.g. within 1 % of the best
     stratified score), and say clearly in the report that LODO numbers of tuned models
     are selection-biased.
- **Proposal (Haya):** option 3 for every family, re-run once Device_A data arrives (which
  gives a third, independent fold).
- **Who:** to decide at the Sun 6 Dec sync.
