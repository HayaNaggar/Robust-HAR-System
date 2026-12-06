# data/ (git-ignored, never commit data)

Only this README is tracked. To set up the data locally:

1. Get the training data from the course's announced download link (the latest dataset only;
   earlier archives are superseded). It contains two folders, `Device_A/` and `Device_B/`,
   each with one `train_data.csv`.
2. Copy both folders into `data/raw/` so that these paths exist:
   `data/raw/Device_A/train_data.csv` and `data/raw/Device_B/train_data.csv`
3. Check: `python -c "from src.data import load_all; X,y,g,_=load_all(); print(X.shape, set(g))"`
   should print `(7209, 561) {'Device_A', 'Device_B'}`.

Data stored elsewhere? Set `HAR_DATA_ROOT=/path/to/folder` (the folder that contains
`Device_A/` and `Device_B/`) instead of copying it.

There is no labelled test-format data: the hidden test set (`1.csv … N.csv`, one row each) is
only available to the graders. Hold out validation data from these two devices (docs/CONTRACTS.md,
section 4).

Format details and known issues: [docs/DATA.md](../docs/DATA.md).
