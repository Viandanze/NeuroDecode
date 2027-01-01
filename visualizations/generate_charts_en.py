# -*- coding: utf-8 -*-
"""Charts for the strict within-subject MI benchmark.

Every number comes from a benchmark.json produced by scripts/benchmark_lr.py
(the strict protocol: in-fold standardisation, fixed epoch budget, 3 seeds,
no test-fold model selection). Nothing is hard-coded.

Usage:
    python visualizations/generate_charts_en.py
    python visualizations/generate_charts_en.py --json outputs/mi_lr412_strict_v4/benchmark.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 180
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_JSON = os.path.join(
    os.path.dirname(SAVE_DIR), "outputs", "mi_lr412_strict_v4", "benchmark.json"
)

BLUE = "#4A90D9"
ORANGE = "#E8833A"
GREEN = "#5CB85C"
GREY = "#B0BEC5"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def chart_model_comparison(data):
    """Grand mean accuracy per model, error bar = cross-subject std."""
    summary = data["summary"]
    models = sorted(summary, key=lambda m: summary[m]["grand_mean"])
    means = [summary[m]["grand_mean"] * 100 for m in models]
    stds = [summary[m]["grand_std"] * 100 for m in models]
    kappas = [summary[m]["grand_kappa"] for m in models]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, means, xerr=stds, color=BLUE, height=0.55,
                   edgecolor="white", linewidth=0.5,
                   error_kw=dict(ecolor="#555", capsize=4, linewidth=1))

    for bar, acc, kappa, sd in zip(bars, means, kappas, stds):
        ax.text(bar.get_width() + sd + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{acc:.1f}%  (kappa {kappa:.2f})",
                va="center", fontsize=10, color="#333")

    ax.axvline(50, color=GREY, linestyle="--", linewidth=1, alpha=0.8)
    ax.set_ylim(-0.85, len(models) - 0.4)
    ax.text(50.8, -0.72, "Chance 50%", fontsize=9, color="#888", va="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=11)
    ax.set_xlim(0, max(m + s for m, s in zip(means, stds)) + 18)
    ax.set_xlabel("Grand mean accuracy (%)", fontsize=11)
    n_subjects = len(next(iter(data["per_subject"].values())))
    ax.set_title(
        f"Strict within-subject CV, {n_subjects} subjects, "
        f"{len(data['config']['seeds'])} seeds",
        fontsize=13, fontweight="bold", pad=10,
    )
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, "model_comparison_en.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def chart_per_subject(data):
    """Grouped bars: every subject x every model."""
    per_subject = data["per_subject"]
    models = sorted(per_subject, key=lambda m: data["summary"][m]["grand_mean"])
    subjects = sorted(next(iter(per_subject.values())))

    n = len(models)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(subjects))
    palette = [BLUE, ORANGE, GREEN, "#9B59B6", "#E0B04A", "#2F9E9E", "#C0504D"]

    for i, model in enumerate(models):
        vals = [per_subject[model][s]["accuracy_mean"] * 100 for s in subjects]
        ax.bar(x + i * width - (n - 1) * width / 2, vals, width,
               label=model, color=palette[i % len(palette)])

    ax.axhline(50, color=GREY, linestyle="--", linewidth=1, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title("Per-subject accuracy (mean over seeds)", fontsize=13,
                 fontweight="bold", pad=10)
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#ddd", ncol=n)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, "per_subject_en.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=DEFAULT_JSON)
    args = parser.parse_args()
    data = load(args.json)
    if not data.get("complete"):
        print("WARNING: benchmark is not complete; charts may be partial.")
    chart_model_comparison(data)
    chart_per_subject(data)


if __name__ == "__main__":
    main()
