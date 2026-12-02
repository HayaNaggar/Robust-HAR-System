# experiments/

One runnable script per study; each logs to `results/experiments.csv`. How-to and column
meanings: [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

| Script | Owner | What |
|---|---|---|
| `run_baseline.py` | shared | one model per family, LODO + stratified |
| `make_report_tables.py` | Farah | comparison tables (md/tex) + figures for the report |
| `ablation_scaling.py` (TODO) | Asmahan | none/standard/robust/clip/per-sample under LODO |
| `selection_sweep.py` (TODO) | Farah | MI-k / PCA-variance sweep + accuracy-vs-runtime |
| `run_svm.py` (TODO) | Haya | SVM tuning |
| `cross_device_errors.py` (TODO) | Ruaa | per-device confusion matrices of finalists |
