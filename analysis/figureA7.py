"""Model-resolved presentation of the verified five-condition axis exclusion test."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import fitz
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "data/exclusion"
sys.path.insert(0, str(ROOT / "core/iclr/paper"))
from persona_paper.style import apply_style, COLORS
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


def main():
    rows = list(csv.DictReader((DATA / "results.csv").open()))
    for row in rows:
        row["pearson_r"] = float(row["observed_r"])
    models = [dict(tag=row["model"], label=row["model_label"]) for row in rows[:8]]
    palette_path = DATA / "colors.json"
    design = dict(conditions=json.loads((DATA / "conditions.json").read_text()))
    colors = json.loads(palette_path.read_text())["colors"]
    for qwen, gemma in [("qwen3_8b", "gemma3_4b"), ("qwen3_32b", "gemma3_27b")]:
        colors[qwen], colors[gemma] = colors[gemma], colors[qwen]
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.1 * 0.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.25, top=0.93, hspace=0.24)
    # Matplotlib fills legends by column: pair each family's smaller/larger model.
    legend = fig.legend(
        handles=[Patch(facecolor=colors[m["tag"]], label=m["label"]) for m in models],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.14),
        ncol=4,
        fontsize=10,
        handlelength=1.7,
        columnspacing=2.0,
        handletextpad=0.6,
    )
    labels = [
        "All axes",
        "Liberal–conservative\nremoved",
        "Collective–individual\nremoved",
        "Soft–hard\nremoved",
        "All three\nremoved",
    ]
    x = np.arange(5) * 1.35
    width = 0.115
    bars = []
    for ax, metric, title in zip(
        axes,
        ["llm_llm", "llm_word2vec"],
        ["A   Agreement with other LLMs (mean over seven models)", "B   Agreement with word2vec"],
    ):
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("Pearson r", fontsize=11, labelpad=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.tick_params(axis="x", length=0, pad=9, labelsize=10)
        ax.grid(axis="y")
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(x[0] - 0.64, x[-1] + 0.64)
        ax.set_xticks(x, labels)
        for mi, m in enumerate(models):
            data = [
                next(
                    r
                    for r in rows
                    if r["model"] == m["tag"]
                    and r["metric"] == metric
                    and r["condition"] == c["id"]
                )
                for c in design["conditions"]
            ]
            rectangles = ax.bar(
                x + (mi - 3.5) * width,
                [r["pearson_r"] for r in data],
                width=width * 0.88,
                color=colors[m["tag"]],
                linewidth=0,
                zorder=3,
            )
            bars.extend(zip(data, rectangles))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    assert legend_box.y1 < min(t.get_window_extent(renderer).y0 for t in axes[1].get_xticklabels())
    ledger = []
    for row, bar in bars:
        assert bar.get_height() == row["pearson_r"] and bar.get_y() == 0
        b = bar.get_window_extent(renderer)
        scale = 72 / fig.dpi
        ledger.append(
            dict(
                row,
                pdf_bbox=[
                    b.x0 * scale,
                    (fig.bbox.height - b.y1) * scale,
                    b.x1 * scale,
                    (fig.bbox.height - b.y0) * scale,
                ],
                color=colors[row["model"]],
            )
        )
    (ROOT / "build").mkdir(exist_ok=True)
    fig.savefig(ROOT / "build/figureA7.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
