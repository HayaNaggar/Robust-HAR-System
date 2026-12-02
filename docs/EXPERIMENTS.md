# Experiments

## Adding a new experiment

1. Create `experiments/<study>.py`. Copy `experiments/run_baseline.py` as the template: it loads
   data, builds pipelines, evaluates and logs.
2. Build every candidate with `build_pipeline(preprocess, select, model)` using **registry
   names**, so the log is readable. If you need a new step, add it to the right registry first
   (`PREPROCESSORS`, `SELECTORS`, `MODELS`).
3. Evaluate with `evaluate(pipe, X, y, groups, protocol="lodo")` for reported numbers.
   Tune with `protocol="stratified"`, or with `GridSearchCV(pipe, REGISTRY[name][1], cv=...)`.
4. Commit your code, then log with `append_result(member, family, model, preprocess, selector,
   protocol, metrics, params, notes=...)`.
5. Commit the new rows of `results/experiments.csv` in their own commit.

Minimal example:

```python
from src.data import load_all
from src.cv import evaluate
from src.pipeline import build_pipeline
from src.results_log import append_result

X, y, groups, _ = load_all()
pipe = build_pipeline("robust", {"name": "mi_kbest", "params": {"k": 150}}, "svm_rbf")
m = evaluate(pipe, X, y, groups, protocol="lodo", verbose=True)
append_result("haya", "svm", "svm_rbf", "robust", "mi_kbest(k=150)", "lodo", m,
              params={"select__k": 150, **pipe.named_steps["model"].get_params()}, notes="MI k sweep")
```

If you pass non-default step parameters, put them in the `preprocess` / `selector` string
(e.g. `mi_kbest(k=150)`) **and** in `params`.

## `results/experiments.csv` columns

| Column | Meaning |
|---|---|
| `timestamp` | ISO time the row was written (unique id used as `evidence` in final.yaml) |
| `member` | `haya` / `asmahan` / `farah` / `ruaa`, who ran it |
| `family` | model family file: `svm`, `linear`, `trees`, `nn` |
| `model` | `REGISTRY` key, e.g. `svm_rbf` |
| `preprocess` | `PREPROCESSORS` key (+ non-default params) |
| `selector` | `SELECTORS` key (+ non-default params) |
| `protocol` | `lodo` (headline) or `stratified` (tuning) |
| `accuracy`, `accuracy_std` | mean / std over folds |
| `macro_f1` | mean macro-F1 over folds |
| `per_device_accuracy` | JSON `{group: accuracy}` out-of-fold |
| `fold_scores` | JSON list of `{fold, n_train, n_test, accuracy, macro_f1}` |
| `infer_ms_per_sample` | mean single-row predict latency in ms (infer.py conditions) |
| `infer_ms_p95` | 95th percentile of the same |
| `fit_time_s` | mean fit time per fold, seconds |
| `n_features_selected` | features entering the model step |
| `params` | JSON of model (or full) params |
| `git_commit` | short hash; `-dirty` = uncommitted changes existed (avoid for quoted numbers) |
| `notes` | free text: what the run was for |

Read it with `src.results_log.load_results()`. The JSON columns are strings, so use `json.loads`.

## Regenerating the report tables and figures

```bash
python experiments/make_report_tables.py --protocol lodo
python experiments/make_report_tables.py --protocol stratified
```

This writes `results/comparison_<protocol>.md` (for PRs and syncs), `results/comparison_<protocol>.tex`
(paste into Overleaf), and `results/figures/accuracy_<protocol>.png` and
`results/figures/acc_vs_runtime_<protocol>.png`. It uses the latest row per
(model, preprocess, selector). Confusion matrices: `src.evaluate.plot_confusion_matrix(y, oof_pred,
path="results/figures/cm_<model>.png")`, with `oof_pred` from `evaluate(..., return_predictions=True)`.

## Final model check (anyone, any time)

```bash
python train.py
python scripts/make_fake_test_dir.py --k 200
cd out && python ../infer.py fake_test/data && python ../scripts/check_output_format.py \
    --data-dir fake_test/data --ground-truth fake_test/ground_truth.txt
# full labelled eval set (3,090 samples):
python ../infer.py ../data/raw/radar_project_data/eval_data/data && python ../scripts/check_output_format.py \
    --data-dir ../data/raw/radar_project_data/eval_data/data \
    --ground-truth ../data/raw/radar_project_data/eval_data/ground_truth.txt
```

Note: if `Eval` is in `train_groups`, the eval-set accuracy is training accuracy, not a
generalisation estimate.
