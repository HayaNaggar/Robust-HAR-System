# experiments/

One runnable script per study; each logs to `results/experiments.csv`. How-to and column
meanings: [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

| Script | Owner | What |
|---|---|---|
| `run_baseline.py` | shared | one model per family, LODO + stratified |
| `make_report_tables.py` | Farah | comparison tables (md/tex) + figures for the report |
| `ablation_scaling.py` (TODO) | Asmahan | none/standard/robust/clip/per-sample under LODO |
| `selection_sweep.py` (TODO) | Farah | MI-k / PCA-variance sweep + accuracy-vs-runtime |
| `run_svm.py` | Haya | linear + RBF SVM grid (standard vs block_centre), both protocols → `results/svm_grid.csv`, tuned rows → experiments.csv, RBF heatmaps |
| `cross_device_errors.py` (TODO) | Ruaa | per-device confusion matrices of finalists |
