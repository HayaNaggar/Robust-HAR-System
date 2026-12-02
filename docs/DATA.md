# Dataset notes

 Inspected on **Wed 2 Dec 2026** from `radar_project_data.7z` (18,693,745 bytes,
course Drive link). Every number below was measured. Items we could not confirm are listed
under **TO VERIFY**.

## Archive layout (after extracting into `data/raw/`)

```
data/raw/radar_project_data/
├── student_realease/            # sic, "realease" (typo in the archive)
│   ├── Device_A/                # EMPTY in the archive we received (see TO VERIFY #1)
│   └── Device_B/
│       └── train_data.csv       # 3,604 rows × 562 columns, 26 MB
└── eval_data/
    ├── data/1.csv … 3090.csv    # one sample per file, same format as the hidden test set
    └── ground_truth.txt         # 3,090 labels, line i = label of i.csv
```

## File format

| | Training CSV (`Device_B/train_data.csv`) | Test-style CSV (`eval_data/data/<i>.csv`) |
|---|---|---|
| Header row | yes: `0,1,…,560,target` | yes: `0,1,…,560` |
| Rows | 3,604 | exactly 1 data row |
| Features | 561 (`float64` in file, loaded as `float32`) | 561 |
| Label | column `target` (int, 0–5), last column | none (in `ground_truth.txt`) |
| Missing values | none | none |
| Duplicate rows | none | n/a |

- **561 features, not 562.** The spec text says "562 continuous features", but the 562nd column is
  the label. The CSVs carry 561 features, as in the classic UCI-HAR feature set, so
  `src.data.N_FEATURES = 561`.
- Column names are only indices (`"0"` … `"560"`); there are no semantic feature names.
- `src/sample_io.read_sample_csv` detects the index header (`0,1,2,…`) automatically. It also
  accepts files with no header or with a `target` column, so a format surprise in the hidden set
  does not crash `infer.py`.
- Test-style files are numbered contiguously `1..3090`. Their file-system order is NOT numeric
  (1, 10, 100, 1000, …), so a numeric sort is required.

## Class balance

| Label | Class | Device_B | Eval |
|---|---|---|---|
| 0 | Walking | 621 | 526 |
| 1 | Walking Upstairs | 486 | 482 |
| 2 | Walking Downstairs | 494 | 402 |
| 3 | Sitting | 648 | 517 |
| 4 | Standing | 646 | 582 |
| 5 | Laying | 709 | 581 |
| | **Total** | **3,604** | **3,090** |

Mildly imbalanced (largest/smallest ≈ 1.46 on Device_B, 1.45 on Eval). Report macro-F1 next to accuracy.

## Device shift: first look (Device_B vs Eval)

Measured feature by feature over all rows (`|d|` = mean difference in units of Device_B std):

- **Columns 0–100 (a contiguous block of 101 features) carry a large constant offset**:
  around 9.4–10.8 in Device_B and about 5 lower in Eval (difference −4.8 to −5.1 on every
  column of the block). All other columns lie in roughly [−19, 19] on both and do not shift
  this way.
- **Sensitivity/variance differences**: 96 columns have an Eval/Device_B std ratio > 2 or
  < 0.5, almost all inside block 0–100 (ratios of 10× to 140×). That looks like a different
  gain plus noise on that block.
- Outside the block the distributions are close (median |d| = 0.02; 90th percentile 1.9).
- Effect on a naive model: StandardScaler + LogisticRegression trained on Device_B reaches
  **99.9 % train accuracy but 63.9 % on the 3,090 Eval samples** (`infer.py` on
  `eval_data/data`, Wed 2 Dec). Handling this shift is the whole project.

Next EDA steps (Haya, `notebooks/HA_01_eda.ipynb`): per-class shift, per-block shift, PCA/t-SNE
coloured by device, and whether the shift is a pure affine transform (`a·x + b`) per column.

## How the code uses it

- `src.data.load_all()` returns groups `Device_A`, `Device_B` (whichever exist) plus **`Eval`**
  (the labelled eval set) when `configs/cv.yaml: data.include_eval_as_group: true`.
- Because Device_A is empty, **LODO currently means Device_B ↔ Eval** (2 folds). See
  `docs/DECISIONS.md` D4.
- `configs/final.yaml: train_groups` decides what the shipped model is trained on.
  Default: devices only, not Eval.

## TO VERIFY

1. **Device_A is empty in the archive.** Re-download the archive and compare the size
   (ours: 18,693,745 bytes). Then ask the TAs whether Device_A data is missing or deliberately
   withheld. Until then every "LODO" number is Device_B ↔ Eval only.
2. **562 vs 561 features.** Confirm with the TAs that the hidden test CSVs have 561 feature
   columns (like `eval_data/`) and no label column.
3. **Hidden test file format.** We assume it matches `eval_data/data/*.csv` (index header, one
   row). `read_sample_csv` tolerates no header or an extra label column, but not a different
   column order.
4. **Is `eval_data/` from the same device(s) as the hidden test set, and may we train on
   it?** This changes whether `Eval` goes into `train_groups` (D4).
5. **Feature semantics.** 561 features plus the activity set suggest the UCI-HAR feature list.
   If so, columns 0–100 would be the time-domain body/gravity acceleration block. Matching the
   column statistics against UCI-HAR would let us reason about which features a calibration
   offset can affect.
