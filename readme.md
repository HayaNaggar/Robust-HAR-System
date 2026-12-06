# Robust Human Activity Recognition (HAR) System

Pattern Recognition & Neural Networks, Cairo University, Fall 2026. Team **<TEAM_NUMBER>** (TODO).

We classify smartphone accelerometer/gyroscope feature vectors (561 features) into 6 activities:
0 Walking, 1 Walking Upstairs, 2 Walking Downstairs, 3 Sitting, 4 Standing, 5 Laying.
The hidden test set comes from **unseen devices**, so the main goal is generalising across
devices (calibration offsets, sensitivity differences, drift).

## Quick start (5 commands)

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                         # runtime + pytest/pre-commit
# copy Device_A/ and Device_B/ into data/raw/               # see data/README.md
python train.py                                             # -> models/final_model.pkl
python scripts/make_fake_test_dir.py --k 200                # test-format rows -> out/fake_test
python infer.py out/fake_test/data                          # -> ./results.txt, ./time.txt
```

---

## Setup

- **Python 3.11** (what Docker and the graders use). 3.12/3.13 work for development, but the
  final model must be trained with the pinned versions in `requirements.txt` (D5 in
  docs/DECISIONS.md).
- Dependencies (`requirements.txt`, all pinned): numpy, pandas, scipy, scikit-learn, joblib,
  xgboost, lightgbm, torch (CPU wheel via the PyTorch index), PyYAML, matplotlib.
  Development extras in `requirements-dev.txt`: pytest, nbstripout, pre-commit.

```bash
pip install -r requirements.txt          # runtime only
pip install -r requirements-dev.txt      # + dev tools
pre-commit install                       # strips notebook outputs on commit
pytest                                   # runs on synthetic data; no real data needed
```

## Data

Never committed. Copy the provided `Device_A/` and `Device_B/` folders into `data/raw/`
(instructions in [data/README.md](data/README.md)). Format, class balance, the observed device shift and open
questions: [docs/DATA.md](docs/DATA.md). Use `HAR_DATA_ROOT=/path` if the data lives elsewhere.

## Training

```bash
python train.py                                   # uses configs/final.yaml
python train.py --config configs/final.yaml --out models/final_model.pkl
```

`train.py` builds the pipeline described in [configs/final.yaml](configs/final.yaml)
(preprocess → select → model, optionally with augmentation), fits it on `train_groups`, and
saves the whole fitted sklearn Pipeline to `models/final_model.pkl`, plus a metadata file
`models/final_model.json`.

Experiments (baselines, ablations, tuning) live in `experiments/` and log to
`results/experiments.csv`; see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

```bash
python experiments/run_baseline.py                # one model per family, LODO + stratified
python experiments/make_report_tables.py          # comparison tables + figures
```

## Inference (local)

```bash
python infer.py <path_to_data_dir>
```

- `<path_to_data_dir>` contains `1.csv … N.csv`, one sample per file. Files are processed in
  numeric order (1, 2, …, 10, 11).
- Writes **`results.txt`** (one predicted label 0–5 per line) and **`time.txt`** (seconds per
  sample, 3 decimals) to the **current working directory**.
- Per-sample timing covers preprocessing + prediction only (timer starts after the CSV is in
  memory, stops after the prediction).
- The model is loaded once, from `models/final_model.pkl` **next to `infer.py`**, so the script
  works from any working directory.

Validate the output format, and optionally the accuracy:

```bash
python scripts/check_output_format.py --data-dir <path_to_data_dir> [--ground-truth labels.txt]
```

## Inference (Docker)

```bash
docker build -t har .
docker run --rm -v /path/to/data:/data -v "$(pwd)/out:/out" -w /out har python /app/infer.py /data
# -> out/results.txt, out/time.txt
```

On Windows PowerShell use `-v "${PWD}/out:/out"`. The image (python:3.11-slim) contains
`infer.py`, `train.py`, `src/`, `configs/` and `models/`. **Build only after
`models/final_model.pkl` exists.**

## Where the model file goes

`models/final_model.pkl` (relative to the repo root, next to `infer.py`). It is git-ignored
and created by `python train.py`. It is included in the Docker image and in the submission
zip.

## Submission

```bash
bash scripts/package_submission.sh <TEAM_NUMBER>    # -> code_<TEAM_NUMBER>.zip
```

The zip contains source, configs, docs, this readme, requirements, Dockerfile and the trained
model. It excludes data, `.git`, virtualenvs, caches and outputs; notebooks are included with
outputs stripped. Before submitting, unzip it into a fresh folder and run the Docker commands
above.

## Repository layout

```
infer.py, train.py        entry points (spec-mandated infer.py)
configs/                  cv.yaml (seed, data paths, CV) · final.yaml (the shipped pipeline)
src/                      data · cv · preprocess · augment · features · pipeline · evaluate · results_log
src/models/               svm · linear · trees · nn  (+ REGISTRY in __init__.py)
experiments/              one runnable script per study
scripts/                  check_output_format · make_fake_test_dir · package_submission.sh
tests/                    pytest (synthetic data; CI in .github/workflows/ci.yml)
results/                  experiments.csv (shared log) · figures/
docs/                     DATA · CONTRACTS · ROLES · TIMELINE · CONTRIBUTING · EXPERIMENTS · DECISIONS
report/, literature/      Overleaf link + bib · paper notes
```

Start with [docs/CONTRACTS.md](docs/CONTRACTS.md): the shared interfaces everyone codes against.

## Team

| # | Member | Module | Model family | Report sections |
|---|---|---|---|---|
| 1 | Asmahan Ibrahim Yosef | Preprocessing & robustness (offsets, robust scaling, outliers, augmentation) | LogReg, LDA/QDA, KNN | Exp. Setup → Preprocessing; related work on robustness |
| 2 | Haya Ahmed Abdelsalam | Data, device-shift EDA, CV protocol, packaging (Docker, readme) | SVM (linear + RBF) | Abstract, Intro, System Overview, Conclusion |
| 3 | Farah Ahmed Galal | Feature selection & dimensionality reduction, accuracy-vs-runtime study | RF, XGBoost/LightGBM | Exp. Setup → Feature selection, CV strategy, hyperparameters |
| 4 | Ruaa Amr Farouk | Evaluation, cross-device experiments, infer.py, final model selection | MLP, 1D-CNN | Results, error analysis, Workload Distribution |

Full roles, file ownership and hours: [docs/ROLES.md](docs/ROLES.md). Schedule:
[docs/TIMELINE.md](docs/TIMELINE.md). How we work: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

## Discussion prep

The oral discussion is individual. **Every member must be able to explain the whole pipeline,
not only their own part.** Before the discussion, each of us should be able to answer, without
notes:

- What the device shift in our data looks like (docs/DATA.md) and why LODO is our headline metric.
- Why preprocessing must work on a single row, and what that ruled out.
- What each preprocessing / selection step does and what it bought us (numbers from `experiments.csv`).
- Why the final model won at model freeze: accuracy, robustness and runtime trade-off.
- How `infer.py` times samples and why the model is loaded once.
- The main failure modes in the confusion matrix and what we would try next.
