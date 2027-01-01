# -*- coding: utf-8 -*-
"""Merge several benchmark.json files (same protocol, different model subsets)
into one directory with a combined benchmark.json + benchmark.md.

benchmark_lr.py keeps only the models named on its command line, so a full
table is built in two runs (classical + eegnet on CPU, shallow + conformer on
GPU) and then merged:

    python scripts/merge_benchmark.py --out outputs/mi_lr412_strict_v4 \
        outputs/mi_lr412_strict_v4_classic/benchmark.json \
        outputs/mi_lr412_strict_v4_deep/benchmark.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(paths):
    per_subject, config, models = {}, None, []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        config = config or data.get("config")
        for name, table in data.get("per_subject", {}).items():
            per_subject[name] = table
            if name not in models:
                models.append(name)
    return per_subject, config, models


def summarize(per_subject, models):
    summary = {}
    for name in models:
        table = per_subject[name]
        means = [v["accuracy_mean"] for v in table.values()]
        kappas = [v["kappa_mean"] for v in table.values()]
        summary[name] = {"grand_mean": float(np.mean(means)),
                         "grand_std": float(np.std(means)),
                         "grand_kappa": float(np.mean(kappas)),
                         "n_subjects": len(means)}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_files", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_subject, config, models = load(args.json_files)
    models = sorted(models, key=lambda m: -np.mean(
        [v["accuracy_mean"] for v in per_subject[m].values()]))
    subjects = sorted({s for m in models for s in per_subject[m]})
    complete = all(all(s in per_subject[m] for s in subjects) for m in models)
    summary = summarize(per_subject, models)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "complete": complete,
               "per_subject": per_subject, "summary": summary}
    (out / "benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Left/Right Hand MI Benchmark (strict within-subject CV, runs 4/8/12, "
             "8-30 Hz, CAR, 0.5-3.0 s)", "",
             "folds=5, epochs=30, lr=0.002, seeds=[42, 7, 2024], augment=win=320/stride=20",
             f"complete={complete}", "",
             "| Model | Grand Mean Acc | Std | Kappa | Subjects |", "|---|---|---|---|---|"]
    for name in models:
        s = summary[name]
        lines.append(f"| {name} | {s['grand_mean']*100:.1f}% | {s['grand_std']*100:.1f}% | "
                     f"{s['grand_kappa']:.3f} | {s['n_subjects']} |")
    lines += ["", "## Per-subject mean accuracy", "",
              "| Subject | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for s in subjects:
        lines.append(f"| {s} | " + " | ".join(
            f"{per_subject[m][s]['accuracy_mean']*100:.1f}%" for m in models) + " |")
    (out / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("merged", len(models), "models ->", out, "complete =", complete)


if __name__ == "__main__":
    main()
