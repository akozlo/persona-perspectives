"""Cross-model pattern agreement, separately from the magnitude of reorganization."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from .io import paper_root, sha256, write_json
from .models import MODELS
from .style import apply_style, COLORS, SEQUENTIAL, panel_label, save_figure
from .geometry_data import data_directory, load_data


def inventory(root):
    directory = data_directory(root)
    return {key: {"available": (directory / (key + ".npz")).exists(),
                  "status": "complete" if (directory / (key + ".npz")).exists() else "missing"}
            for key in MODELS}


def build(root, output, model_ids, layout="individual"):
    if len(model_ids) < 2:
        return []
    apply_style()
    directory = data_directory(root)
    matrices, actual_blocks, receipts = [], [], {}
    refs, names = None, None
    triangle = np.tril_indices(33, -1)
    for tag in model_ids:
        data, receipt = load_data(directory, tag)
        current_refs = data["reference_layers"].tolist()
        if refs is not None and current_refs != refs:
            raise ValueError("Cross-model depth definitions differ")
        refs = current_refs
        current_names = data["names"].tolist()
        if names is not None and current_names != names:
            raise ValueError("Cross-model axis identities/order differ")
        names = current_names
        personas = data["personas"].tolist()
        delta = data["axis_cosine"][personas.index("liberal")] - data["axis_cosine"][personas.index("conservative")]
        matrices.append(delta[:, triangle[0], triangle[1]])
        actual_blocks.append(data["layers"])
        receipts[tag] = {"data_sha256": receipt["data_sha256"], "source": receipt["source"]}
    all_edges = np.stack(matrices)
    actual_blocks = np.stack(actual_blocks)
    layer = refs.index(24)
    edges = all_edges[:, layer]
    actual = actual_blocks[:, layer]
    ix = range(len(model_ids))
    if not np.isfinite(edges).all() or edges.shape[1] != 528:
        raise ValueError("Cross-model comparison requires 528 finite unique axis pairs")
    corr = np.corrcoef(edges)
    magnitude = np.abs(edges).mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7),
                             gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.16, right=.96, bottom=.29, top=.86, wspace=.6)
    labels = [MODELS[key]["label"] for key in model_ids]
    mask = np.triu(np.ones_like(corr, dtype=bool), 1)
    im = axes[0].imshow(np.ma.array(corr, mask=mask), cmap=SEQUENTIAL, vmin=0, vmax=1)
    axes[0].set_xticks(range(len(ix)), labels, rotation=55, ha="right", rotation_mode="anchor")
    axes[0].set_yticks(range(len(ix)), labels)
    axes[0].tick_params(length=0)
    for i in range(len(ix)):
        for j in range(i + 1):
            axes[0].text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                         fontsize=8, color="white" if corr[i, j] > .72 else COLORS["ink"])
    axes[0].set_title("Agreement in the pattern of changes", loc="left", pad=12)
    fig.colorbar(im, ax=axes[0], fraction=.04, pad=.02, shrink=.7, label="Pearson r")
    y = np.arange(len(ix))
    axes[1].hlines(y, 0, magnitude, color=COLORS["grid"], lw=2)
    axes[1].scatter(magnitude, y, color=COLORS["liberal"], s=32, zorder=3)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(magnitude) * 1.22)
    for value, yi in zip(magnitude, y):
        axes[1].annotate(f"{value:.3f}", (value, yi), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8)
    axes[1].set_xlabel("Mean absolute cosine change")
    axes[1].set_title("Magnitude of changes", loc="left", pad=12)
    axes[1].grid(axis="x")
    for ax, letter in zip(axes, "AB"):
        panel_label(ax, letter)
    fig.text(.16, .97, "Persona-induced reorganization across models", fontsize=13, weight="medium")
    fig.text(.16, .02, "Liberal − conservative; 528 unique relationships among 33 axes. Matched reference block 24/32.\n"
             "Pattern correlations are descriptive; shared axes do not provide independent observations.",
             fontsize=8, color=COLORS["muted"])
    out = Path(output)
    paths = save_figure(fig, out / "model_geometry_agreement")
    support = out / "supplementary_files"
    numeric = support / "model_geometry_agreement.csv"
    with numeric.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reference_block", "model_a", "model_b", "pearson_r", "mean_abs_delta_a", "actual_block_a"])
        for k, ref in enumerate(refs):
            layer_corr = np.corrcoef(all_edges[:, k])
            for i, key_a in enumerate(model_ids):
                for j in range(i + 1):
                    writer.writerow([ref, key_a, model_ids[j], layer_corr[i, j],
                                     np.abs(all_edges[i, k]).mean(),
                                     int(actual_blocks[i, k])])
    receipt = support / "model_geometry_agreement.json"
    write_json(receipt, {"source": "Same full-bank geometry arrays used by the geometry figures",
                        "source_receipts": receipts, "models": model_ids,
                        "reference_block": 24, "actual_blocks": actual.tolist(),
                        "estimator": "Pearson across 528 strict-lower-triangle liberal-minus-conservative differences",
                        "inference": "Descriptive; no independent-edge p-values",
                        "historical_source_difference": "Six newer checkpoints previously used anchor-only banks for cross-model comparisons. This presentation consistently uses full-bank axes; the original anchor-only comparison is retained separately in data/comparison."})
    return paths + [numeric, receipt]
