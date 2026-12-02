#!/usr/bin/env python
"""Regenerate the report's comparison tables and figures from results/experiments.csv.

    python experiments/make_report_tables.py [--protocol lodo]

Writes:
    results/comparison_<protocol>.md    markdown table (paste into PRs / docs)
    results/comparison_<protocol>.tex   LaTeX tabular (paste into Overleaf)
    results/figures/accuracy_<protocol>.png
    results/figures/acc_vs_runtime_<protocol>.png
For each (model, preprocess, selector) the LATEST row is used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from matplotlib.figure import Figure  # noqa: E402

from src.results_log import RESULTS_PATH, load_results  # noqa: E402

COLS = ["model", "family", "preprocess", "selector", "accuracy", "accuracy_std", "macro_f1",
        "infer_ms_per_sample", "n_features_selected", "member", "timestamp"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="lodo")
    args = ap.parse_args(argv)

    df = load_results()
    df = df[df["protocol"] == args.protocol]
    if df.empty:
        print(f"No rows with protocol={args.protocol!r} in {RESULTS_PATH}")
        return 1
    df = (df.sort_values("timestamp").groupby(["model", "preprocess", "selector"]).tail(1)
            .sort_values("accuracy", ascending=False)[COLS])

    out = REPO / "results"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    md = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for _, r in df.iterrows():
        md.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    (out / f"comparison_{args.protocol}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = ["\\begin{tabular}{lllrrr}", "\\hline",
           "Model & Preprocess & Selector & Accuracy & Macro-F1 & ms/sample \\\\", "\\hline"]
    for _, r in df.iterrows():
        tex.append(f"{r.model} & {r.preprocess} & {r.selector} & "
                   f"{r.accuracy:.4f} $\\pm$ {r.accuracy_std:.4f} & {r.macro_f1:.4f} & "
                   f"{r.infer_ms_per_sample:.3f} \\\\".replace("_", "\\_"))
    tex += ["\\hline", "\\end{tabular}"]
    (out / f"comparison_{args.protocol}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    labels = [f"{m}\n{p}+{s}" for m, p, s in zip(df.model, df.preprocess, df.selector)]
    fig = Figure(figsize=(max(6, 1.2 * len(df)), 4), layout="constrained")
    ax = fig.add_subplot()
    ax.bar(range(len(df)), df.accuracy, yerr=df.accuracy_std, color="#4C72B0")
    ax.set_xticks(range(len(df)), labels, fontsize=8)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"Accuracy ({args.protocol})")
    fig.savefig(figs / f"accuracy_{args.protocol}.png", dpi=150)

    fig = Figure(figsize=(6, 4.5), layout="constrained")
    ax = fig.add_subplot()
    ax.scatter(df.infer_ms_per_sample, df.accuracy, color="#4C72B0")
    for _, r in df.iterrows():
        ax.annotate(r.model, (r.infer_ms_per_sample, r.accuracy), fontsize=8,
                    xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("inference ms / sample (log)")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Accuracy vs runtime ({args.protocol})")
    fig.savefig(figs / f"acc_vs_runtime_{args.protocol}.png", dpi=150)

    print(f"wrote results/comparison_{args.protocol}.md/.tex and 2 figures ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
