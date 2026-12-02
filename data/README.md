# data/ (git-ignored, never commit data)

Only this README is tracked. To set up the data locally:

1. Download `radar_project_data.7z` from the course Drive link (project document section 2.2).
2. Extract it into `data/raw/` so that this path exists:
   `data/raw/radar_project_data/student_realease/Device_B/train_data.csv`

   ```bash
   # Windows 10/11 (built-in tar reads 7z):
   tar -xf radar_project_data.7z -C data/raw
   # Linux/macOS:
   7z x radar_project_data.7z -odata/raw          # or: pip install py7zr && py7zr x radar_project_data.7z data/raw
   ```
3. Check: `python -c "from src.data import load_all; X,y,g,_=load_all(); print(X.shape, set(g))"`
   should print `(6694, 561) {'Device_B', 'Eval'}` (Device_A is empty in the current archive).

Data stored elsewhere? Set `HAR_DATA_ROOT=/path/to/radar_project_data` instead of copying it.

Expected layout, format details and known issues: [docs/DATA.md](../docs/DATA.md).
