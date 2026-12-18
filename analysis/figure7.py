"""Paired stacked flip counts, in the paper's four-condition order."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import fitz

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "core/iclr/paper"))
from persona_paper.style import apply_style, COLORS
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import to_rgb, to_hex


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


import probes

rows = probes.summarize().query("family == 'raw' and model == 'llama31_8b'").to_dict("records")
lookup = {(r["method"], r["task"]): r for r in rows}
assert len(lookup) == 8
methods = ["ordinary_neutral", "mixed_neutral", "ordinary_pooled", "mixed_pooled"]
labels = [
    "Neutral persona\nUncontroversial items",
    "Neutral persona\nAll items",
    "All personas\nUncontroversial items",
    "All personas\nAll items",
]
expected_table = {
    "truth": [(155, 167), (163, 175), (122, 132), (56, 67)],
    "morality": [(209, 212), (202, 207), (113, 117), (32, 44)],
}
dark = {"truth": "#C17C3E", "morality": "#8C73A1"}
light = {k: to_hex(0.36 * np.array(to_rgb(v)) + 0.64) for k, v in dark.items()}
apply_style()
figure_height = 4.032 * 0.85 * 0.90
fig, ax = plt.subplots(figsize=(9.5, figure_height))
fig.subplots_adjust(left=0.16, right=0.985, bottom=0.30, top=0.965)
plot_center = (0.16 + 0.985) / 2
axis_center = (0.30 + 0.965) / 2
vertical_nudge = 2 / (72 * figure_height)
fig.text(
    0.026,
    axis_center - vertical_nudge,
    "Number of classification flips",
    rotation=90,
    ha="center",
    va="center",
    fontsize=11.5,
)
# A bar-shaped direction key sits between the y-axis title and the tick labels.
key_x, key_width, key_height = 0.052, 0.024, 0.56 / 0.85 / 0.90
key_bottom = 0.625 - key_height / 2 - vertical_nudge
key_grey = "#888888"
key_rectangles = []
for offset, fill, text, text_color in [
    (0, key_grey, "expected direction", "white"),
    (0.5, "white", "reverse direction", key_grey),
]:
    rectangle = Rectangle(
        (key_x, key_bottom + offset * key_height),
        key_width,
        key_height / 2,
        transform=fig.transFigure,
        facecolor=fill,
        edgecolor=key_grey,
        linewidth=0.8,
    )
    fig.add_artist(rectangle)
    label = fig.text(
        key_x + key_width / 2,
        key_bottom + (offset + 0.25) * key_height,
        text,
        rotation=90,
        ha="center",
        va="center",
        fontsize=10,
        color=text_color,
    )
    key_rectangles.append((text, rectangle, label))
centers = np.arange(4) * 1.45
width = 0.38
offset = 0.225
ax.set_xlim(-0.72, centers[-1] + 0.72)
ax.set_ylim(0, 235)
ax.set_yticks([0, 50, 100, 150, 200])
ax.tick_params(axis="y", labelsize=10, pad=5, length=3)
ax.set_xticks(centers, labels, fontsize=10)
ax.tick_params(axis="x", length=0, pad=12, labelcolor="#777777")
training_label = ax.set_xlabel("Linear probe training conditions", fontsize=13, labelpad=12)
ax.spines["bottom"].set_visible(False)
ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
plotted = []
rectangles = []
reverse_labels = []
for i, (method, label) in enumerate(zip(methods, labels)):
    for task, shift in [("truth", -offset), ("morality", offset)]:
        r = lookup[method, task]
        n = int(r["n"])
        expected = int(r["expected_direction_changes"])
        total = int(r["total_changes"])
        reverse = total - expected
        assert (expected, total) == expected_table[task][i] and reverse == int(r["reverse_changes"])
        assert (
            n == (358 if task == "truth" else 298)
            and r["position"] == "template_last"
            and int(r["hidden"]) == 25
        )
        x = centers[i] + shift
        lower = ax.bar(x, expected, width=width, color=dark[task], linewidth=0, zorder=3)[0]
        upper = ax.bar(
            x, reverse, bottom=expected, width=width, color=light[task], linewidth=0, zorder=3
        )[0]
        ax.text(
            x,
            expected / 2,
            str(expected),
            ha="center",
            va="center",
            color="white",
            fontsize=10.5,
            fontweight="medium",
            zorder=4,
        )
        reverse_label = ax.text(
            x,
            total + 4,
            str(reverse),
            ha="center",
            va="bottom",
            color="#777777",
            fontsize=10.5,
            fontweight="medium",
            zorder=4,
        )
        reverse_labels.append((method, task, reverse, reverse_label))
        plotted.append(
            dict(
                condition_order=i + 1,
                method=method,
                condition_label=label.replace("\n", " / "),
                task=task,
                eligible_questions=n,
                expected_flips=expected,
                reverse_flips=reverse,
                total_flips=total,
            )
        )
        for segment, bar, color, count, bottom in [
            ("expected", lower, dark[task], expected, 0),
            ("reverse", upper, light[task], reverse, expected),
        ]:
            assert bar.get_height() == count and bar.get_y() == bottom
            rectangles.append(
                (
                    dict(
                        method=method,
                        task=task,
                        segment=segment,
                        count=count,
                        bottom=bottom,
                        color=color,
                    ),
                    bar,
                )
            )
probe_legend = ax.legend(
    handles=[
        Patch(facecolor=dark[task], label=title)
        for task, title in [("truth", "Truth probe"), ("morality", "Morality probe")]
    ],
    loc="upper right",
    bbox_to_anchor=(0.965, 0.995),
    frameon=False,
    ncol=2,
    fontsize=10.5,
    handlelength=1.6,
    handletextpad=0.6,
    columnspacing=1.5,
)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
ledger = []
legend_box = probe_legend.get_window_extent(renderer)
axes_box = ax.get_window_extent(renderer)
assert axes_box.x0 < legend_box.x0 < legend_box.x1 < axes_box.x1
assert axes_box.y0 < legend_box.y0 < legend_box.y1 < axes_box.y1
for _, bar in rectangles:
    assert not legend_box.overlaps(bar.get_window_extent(renderer))
layout_checks = dict(probe_legend_inside_plot=True, probe_legend_overlaps_bars=False)
training_box = training_label.get_window_extent(renderer)
assert abs((training_box.x0 + training_box.x1) / 2 - (axes_box.x0 + axes_box.x1) / 2) < 1e-6
assert all(training_box.y1 < t.get_window_extent(renderer).y0 for t in ax.get_xticklabels())
legend_text_boxes = [t.get_window_extent(renderer) for t in probe_legend.get_texts()]
assert abs(legend_text_boxes[0].y0 - legend_text_boxes[1].y0) < 1e-6
legend_ledger = []
for text, rectangle, label in key_rectangles:
    box = rectangle.get_window_extent(renderer)
    label_box = label.get_window_extent(renderer)
    assert (
        box.x0 < label_box.x0 < label_box.x1 < box.x1
        and box.y0 < label_box.y0 < label_box.y1 < box.y1
    )
    scale = 72 / fig.dpi
    legend_ledger.append(
        dict(
            label=text,
            pdf_bbox=[
                box.x0 * scale,
                (fig.bbox.height - box.y1) * scale,
                box.x1 * scale,
                (fig.bbox.height - box.y0) * scale,
            ],
            fill=list(rectangle.get_facecolor()[:3]),
        )
    )
for row, bar in rectangles:
    box = bar.get_window_extent(renderer)
    scale = 72 / fig.dpi
    bbox = [
        box.x0 * scale,
        (fig.bbox.height - box.y1) * scale,
        box.x1 * scale,
        (fig.bbox.height - box.y0) * scale,
    ]
    ledger.append(dict(row, pdf_bbox=bbox))
pdf = ROOT / "build/figure7.pdf"
pdf.parent.mkdir(exist_ok=True)
fig.savefig(pdf, metadata={"CreationDate": None})
