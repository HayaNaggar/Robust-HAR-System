"""End-to-end: train.py -> make_fake_test_dir.py -> infer.py -> check_output_format.py.

infer.py is copied into a separate 'app' folder and run from a DIFFERENT working directory,
which mirrors the Docker command (python /app/infer.py /data, -w /out). That proves the
model path is resolved against the script, outputs go to the CWD, and files are processed in
numeric order (a high accuracy against ground_truth.txt is impossible if the order is wrong).
"""
import shutil
import subprocess
import sys

import yaml

from scripts.check_output_format import accuracy_against, check_outputs


def _run(args, cwd):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return r


def test_end_to_end(tmp_path, synthetic_root, repo_root):
    app = tmp_path / "app"
    (app / "models").mkdir(parents=True)
    shutil.copy(repo_root / "infer.py", app / "infer.py")
    shutil.copytree(repo_root / "src", app / "src", ignore=shutil.ignore_patterns("__pycache__"))

    cfg = yaml.safe_load((repo_root / "configs" / "final.yaml").read_text())
    cfg_path = tmp_path / "final.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    model = app / "models" / "final_model.pkl"
    _run([repo_root / "train.py", "--config", cfg_path, "--out", model, "--data-root", synthetic_root],
         cwd=repo_root)
    assert model.exists() and model.with_suffix(".json").exists()

    fake = tmp_path / "fake"
    _run([repo_root / "scripts" / "make_fake_test_dir.py", "--k", "13", "--group", "Device_B",
          "--data-root", synthetic_root, "--out", fake], cwd=repo_root)

    out = tmp_path / "out"
    out.mkdir()
    _run([app / "infer.py", fake / "data"], cwd=out)

    assert check_outputs(out / "results.txt", out / "time.txt", data_dir=fake / "data") == []
    assert accuracy_against(out / "results.txt", fake / "ground_truth.txt") >= 0.9


def test_infer_on_empty_dir_writes_empty_files(tmp_path, small_arrays):
    import joblib
    from src.pipeline import build_pipeline

    X, y, _ = small_arrays
    model = tmp_path / "m.pkl"
    joblib.dump(build_pipeline("standard", "none", "lda").fit(X, y), model)
    (tmp_path / "empty").mkdir()
    from infer import main
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert main([str(tmp_path / "empty"), "--model", str(model)]) == 0
    finally:
        os.chdir(cwd)
    assert (tmp_path / "results.txt").read_text() == "" and (tmp_path / "time.txt").read_text() == ""


def test_format_checker_catches_violations(tmp_path):
    def write(name, text):
        (tmp_path / name).write_bytes(text.encode())

    write("r.txt", "1\n2\n")
    write("t.txt", "0.001\n0.002\n")
    assert check_outputs(tmp_path / "r.txt", tmp_path / "t.txt", n_expected=2) == []
    bad_cases = [
        ("prediction\n1\n", "0.001\n0.002\n"),   # header
        ("1\n6\n", "0.001\n0.002\n"),            # out of range
        ("1\n2\n", "0.001\n0.0021\n"),           # 4 decimals
        ("1\n2\n", "0.001\n"),                   # count mismatch
        ("1\r\n2\r\n", "0.001\r\n0.002\r\n"),    # CRLF
        ("1 2\n", "0.001 0.002\n"),              # single line
    ]
    for r, t in bad_cases:
        write("r.txt", r)
        write("t.txt", t)
        assert check_outputs(tmp_path / "r.txt", tmp_path / "t.txt", n_expected=2), (r, t)
