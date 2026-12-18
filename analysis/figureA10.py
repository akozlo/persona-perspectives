"""Model-by-model presentation of verified topic-balanced probe gaps."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb, to_hex
import fitz

P = Path(__file__).resolve().parents[1]
R = P / "build"
R.mkdir(exist_ok=True)
SOURCE = P / "data/depth"
sys.path.insert(0, str(P / "core/iclr/paper"))
from persona_paper.geometry_data import MODEL_LABELS
from persona_paper.style import COLORS, apply_style

apply_style()
data = pd.read_csv(SOURCE / "results.csv", float_precision="round_trip")
assert len(data) == 448
items = pd.read_csv(SOURCE / "paired_items.csv")
sign = np.where(items.comparison.str.contains("__liberal__"), 1, -1)
items["gap"] = 100 * sign * (items.liberal_probability - items.conservative_probability)
means = items.groupby(["comparison", "topic"]).gap.mean().groupby(level=0).mean()
np.testing.assert_allclose(means.loc[data.comparison], data.expected_mean_gap_pp, atol=1e-10)
rows = []
for key, g in data.groupby(["model", "task", "family", "depth_index"], sort=True):
    assert len(g) == 2 and set(g.side) == {"liberal", "conservative"}
    assert g.hidden.nunique() == g.actual_percent.nunique() == 1
    v = g.set_index("side").expected_mean_gap_pp
    rows.append(
        dict(
            zip(["model", "task", "family", "depth_index"], key),
            hidden=int(g.hidden.iloc[0]),
            block=int(g.block.iloc[0]),
            model_depth=int(g.model_depth.iloc[0]),
            actual_percent=float(g.actual_percent.iloc[0]),
            liberal_side_gap_pp=float(v.liberal),
            conservative_side_gap_pp=float(v.conservative),
            gap_mean_pp=float(v.mean()),
            gap_low_pp=float(v.min()),
            gap_high_pp=float(v.max()),
        )
    )
summary = pd.DataFrame(rows)
assert len(summary) == 224
summary.to_csv(R / "summary.csv", index=False)
fig, axes = plt.subplots(8, 2, figsize=(7, 9), sharex=True, sharey=True)
fig.subplots_adjust(left=0.20, right=0.98, bottom=0.14, top=0.94, wspace=0.16, hspace=0.30)
bases = [COLORS[k] for k in ["liberal", "conservative", "morality", "honesty"]]
palette = [c for base in bases for c in [base, to_hex(0.67 * np.array(to_rgb(base)) + 0.33)]]
colors = dict(zip(MODEL_LABELS, palette))
styles = {"raw": "-", "word": "--"}
markers = {"raw": "o", "word": "s"}
(R / "model_colors.json").write_text(
    json.dumps(
        dict(
            colors=colors,
            line_alpha=0.88,
            reference="final_figures/model_alignment_by_depth_combined_20260925.pdf",
        ),
        indent=2,
    )
    + "\n"
)
labels = {"raw": "Learned linear probe", "word": "Word-based probe"}
ledger = []
panels = []
for ri, (model, label) in enumerate(MODEL_LABELS.items()):
    for ci, task in enumerate(["truth", "morality"]):
        ax = axes[ri, ci]
        ax.set_xlim(10, 95)
        ax.set_ylim(-75, 100)
        ax.set_xticks([20, 40, 60, 80])
        ax.set_yticks([-50, 0, 50, 100])
        ax.tick_params(axis="both", labelsize=7, length=2.2, pad=2)
        ax.grid(axis="y", lw=0.45)
        ax.axhline(0, color="#717985", ls=":", lw=0.65, zorder=1)
        for family in ["raw", "word"]:
            g = summary[
                (summary.model == model) & (summary.task == task) & (summary.family == family)
            ].sort_values("depth_index")
            x = g.actual_percent.to_numpy()
            y = g.gap_mean_pp.to_numpy()
            lo = g.gap_low_pp.to_numpy()
            hi = g.gap_high_pp.to_numpy()
            assert len(g) == 7 and lo.min() > -75 and hi.max() < 100
            ax.fill_between(x, lo, hi, color=colors[model], alpha=0.14, lw=0, zorder=2)
            (line,) = ax.plot(
                x,
                y,
                color=colors[model],
                alpha=0.88,
                ls=styles[family],
                marker=markers[family],
                lw=1.15,
                markersize=2.8,
                markeredgewidth=0.4,
                markeredgecolor="white",
                zorder=4,
            )
            assert np.array_equal(line.get_xdata(), x) and np.array_equal(line.get_ydata(), y)
            for r, xx, yy, ll, hh in zip(g.itertuples(), x, y, lo, hi):
                ledger.append(
                    dict(
                        model=model,
                        task=task,
                        family=family,
                        depth_index=r.depth_index,
                        x=float(xx),
                        y=float(yy),
                        low=float(ll),
                        high=float(hh),
                    )
                )
        bounds = ax.get_position().bounds
        panels.append(
            dict(
                model=model,
                task=task,
                left=bounds[0],
                bottom=bounds[1],
                width=bounds[2],
                height=bounds[3],
                xlim=[10, 95],
                ylim=[-75, 100],
            )
        )
        if ri == 0:
            ax.set_title("Truth" if task == "truth" else "Morality", fontsize=12, pad=10)
    pos = axes[ri, 0].get_position()
    fig.text(
        0.107,
        pos.y0 + pos.height / 2,
        label,
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="medium",
        color=colors[model],
    )
fig.text(
    0.026,
    0.54,
    "Expected-direction probability gap (percentage points)",
    rotation=90,
    ha="center",
    va="center",
    fontsize=9,
)
fig.text(0.59, 0.093, "Layer depth (%)", ha="center", va="center", fontsize=9)
handles = [
    Line2D(
        [0],
        [0],
        color=COLORS["ink"],
        marker=markers[f],
        ls=styles[f],
        lw=1.4,
        markersize=3.3,
        label=labels[f],
    )
    for f in ["raw", "word"]
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.59, 0.043),
    ncol=2,
    columnspacing=1.8,
    fontsize=8.5,
)
fig.text(
    0.59,
    0.022,
    "Lines: average of two statement sides · Shading: range",
    ha="center",
    va="center",
    fontsize=7.5,
    color="#717985",
)
fig.savefig(R / "figureA10.pdf", metadata={"CreationDate": None, "ModDate": None})
