# Shared contracts

These interfaces let four people work in parallel. **Changing a contract needs a PR approved by
all four members** and an entry in `docs/DECISIONS.md`. `tests/test_pipeline_contract.py`,
`tests/test_data.py` and `tests/test_cv.py` enforce them in CI.

---

## 1. Data: `src/data.py` (owner: Haya)

```python
from src.data import load_all
X, y, groups, feature_names = load_all()
```

| Return | Type | Meaning |
|---|---|---|
| `X` | `np.ndarray (n, 561) float32` | features, in file column order |
| `y` | `np.ndarray (n,) int64` | labels 0–5 (`src.data.CLASS_NAMES`) |
| `groups` | `np.ndarray (n,) str` | `"Device_A"`, `"Device_B"`, `"Eval"` |
| `feature_names` | `list[str]` | `"0"` … `"560"` |

- **Everyone loads data only through `load_all()`.** Nobody calls `pd.read_csv` on the raw
  files in experiment code.
- It is 561 features, not 562; the 562nd CSV column is the label (docs/DATA.md).
- Empty or missing device folders are skipped with a warning. `Eval` is the labelled
  `eval_data/` set, included when `configs/cv.yaml: data.include_eval_as_group: true`.
- Root: `configs/cv.yaml: data.root`, overridable by `$HAR_DATA_ROOT` or `load_all(root=...)`.

## 2. Pipeline: `src/pipeline.py` (shared)

Every experiment is exactly:

```python
Pipeline([("preprocess", ...), ("select", ...), ("model", ...)])
```

built by `build_pipeline(preprocess, select, model, augment=None)`. Each step can be
`"passthrough"`, an estimator, a registry name (`"robust"`, `"mi_kbest"`, `"svm_rbf"`) or
`{"name": ..., "params": {...}}`.

> **Preprocessing and selection must be fitted transformers that work on a SINGLE ROW at
> inference time. The test devices are unseen: no per-device statistics may be required at
> test time.** `infer.py` sees one sample at a time and has no idea which device it came from.
> Statistics learned in `fit` on pooled training data are fine, and so are statistics
> computed inside one row (per-sample normalisation). Statistics like "this device's mean"
> are not.

`tests/test_pipeline_contract.py` checks this: every registered preprocessor and selector must
give the same output row by row as in batch.

Registries (key = name used in configs and in `results/experiments.csv`):

| Registry | File | Owner |
|---|---|---|
| `PREPROCESSORS` | `src/preprocess.py` | Asmahan |
| `SELECTORS` | `src/features.py` | Farah |
| `REGISTRY` (models) | `src/models/__init__.py` (merges each family's `MODELS`) | each family owner |

Augmentation (`src/augment.py`) adds rows, so it cannot be a pipeline step. It is the
meta-estimator `AugmentWrapper(pipeline)`. `build_pipeline(..., augment={...})` returns one,
and `train.py` unwraps it so the shipped artifact is still a plain Pipeline.

## 3. Models: `src/models/` (one file per family)

```python
REGISTRY["svm_rbf"] = (make_svm_rbf, SVM_RBF_GRID)
```

- A factory is `make_x(random_state=None, **params) -> unfitted estimator`. When
  `random_state` is `None` it uses `configs/cv.yaml: seed`.
- Grids are dicts keyed `model__<param>`, ready for `GridSearchCV(build_pipeline(...), grid)`.
- Each family file exposes `MODELS = {name: (factory, grid)}`, and `src/models/__init__.py`
  merges them. **Owners only edit their own family file.**
- Custom estimators (e.g. PyTorch) must follow the sklearn API: `fit`, `predict`, `classes_`,
  `n_features_in_`, and they must be picklable with joblib.

| Family file | Owner | Registered now |
|---|---|---|
| `svm.py` | Haya | `svm_linear`, `svm_rbf` |
| `linear.py` | Asmahan | `logreg`, `lda`, `qda`, `knn` |
| `trees.py` | Farah | `rf`, `xgb`, `lgbm` |
| `nn.py` | Ruaa | `mlp_torch` (1D-CNN is TODO) |

## 4. CV protocol: `src/cv.py` (owner: Haya)

```python
from src.cv import evaluate
metrics = evaluate(pipeline, X, y, groups, protocol="lodo")   # or "stratified"
```

| Protocol | Splits | Use |
|---|---|---|
| `lodo` | leave-one-group-out: train on all groups but one, test on the held-out one | **headline robustness number** |
| `stratified` | `StratifiedKFold(5, shuffle, seed)` on pooled data | hyperparameter tuning |

With the current archive, LODO = {train Device_B → test Eval, train Eval → test Device_B}
(Device_A is empty; DECISIONS D4).

`evaluate` returns a dict with:

| Key | Meaning |
|---|---|
| `accuracy`, `accuracy_std` | mean / std of per-fold accuracy |
| `macro_f1` | mean per-fold macro-F1 |
| `fold_scores` | list of `{fold, n_train, n_test, accuracy, macro_f1}` |
| `per_device_accuracy` | out-of-fold accuracy per group |
| `infer_ms_per_sample`, `infer_ms_p95` | latency of one-row `predict` on a fixed seeded subset (default 200 rows) of the last fold, after a warm-up and with `n_jobs=1`, the same way `infer.py` runs |
| `fit_time_s` | mean fit time per fold |
| `n_features_selected` | features reaching the model step |
| `oof_pred` | only with `return_predictions=True` |

## 5. Results logging: `src/results_log.py` (owner: Haya)

```python
append_result(member, family, model, preprocess, selector, protocol, metrics, params,
              git_commit=None, notes="")
```

This appends one row with fixed columns to `results/experiments.csv`; column meanings are in
`docs/EXPERIMENTS.md`. **Every number in the report must trace to a row here.** This table is
what the model-freeze meeting compares. `git_commit` is filled in automatically, with
`-dirty` if the tree has uncommitted changes. Commit before running anything you will quote.

## 6. Model artifact: `train.py` → `models/final_model.pkl` → `infer.py`

- `train.py` reads `configs/final.yaml`, fits on its `train_groups`, sets `n_jobs=1`, and
  saves the **whole fitted Pipeline** with `joblib.dump` to `models/final_model.pkl`. It also
  writes a metadata sidecar `models/final_model.json`.
- `infer.py` loads **only** that file, once, from a path resolved against its own location
  (`Path(__file__).parent / "models/final_model.pkl"`), not the CWD.
- Library versions must match `requirements.txt` when the final model is trained, or the
  pickle may not load in Docker.

## 7. Test-directory I/O: `infer.py` + `src/sample_io.py` (owner: Ruaa)

- Input: `<dir>/1.csv … N.csv`, processed in **numeric** order (`numeric_csv_files`).
- `results.txt`: one integer 0–5 per line, nothing else. `time.txt`: one float per line, 3
  decimals. Both go to the CWD with LF line endings.
- Timer: starts after the CSV is parsed into a numpy array and stops after `predict` returns
  (`time.perf_counter()`).
- `scripts/check_output_format.py` validates both files. `tests/test_infer_format.py` runs the
  whole chain.
