"""Experimental static-embedding comparison interface; training is intentionally separate."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .io import paper_root, sha256, write_json
from .style import COLORS, apply_style, save_figure


def paired_differences(liberal, conservative):
    """Subtract relation matrices within seed, then average; never average vectors."""
    liberal, conservative = np.asarray(liberal, float), np.asarray(conservative, float)
    if liberal.shape != conservative.shape or liberal.ndim != 3:
        raise ValueError("Expected matched seed × axis × axis matrices")
    if liberal.shape[0] < 1 or liberal.shape[1] < 2 or liberal.shape[1] != liberal.shape[2]:
        raise ValueError("Each seed must provide a square relation matrix")
    for values in (liberal, conservative):
        if not np.isfinite(values).all() or not np.allclose(values, values.swapaxes(-1, -2), atol=1e-7):
            raise ValueError("Relation matrices must be finite and symmetric")
        if np.max(np.abs(values)) > 1 + 1e-6:
            raise ValueError("Expected cosine or correlation matrices in [-1, 1]")
        if not np.allclose(np.diagonal(values, axis1=-2, axis2=-1), 1, atol=1e-6):
            raise ValueError("Within-persona relation matrices must have unit diagonals")
    differences = liberal - conservative
    return differences.mean(axis=0), differences


def compare(llm_delta, static_delta):
    llm_delta, static_delta = np.asarray(llm_delta, float), np.asarray(static_delta, float)
    if llm_delta.shape != static_delta.shape or llm_delta.ndim != 2 or llm_delta.shape[0] != llm_delta.shape[1]:
        raise ValueError("Expected two matched square relation-change matrices")
    if not np.isfinite(llm_delta).all() or not np.isfinite(static_delta).all():
        raise ValueError("Nonfinite relation change")
    if not np.allclose(llm_delta, llm_delta.T, atol=1e-7) or not np.allclose(static_delta, static_delta.T, atol=1e-7):
        raise ValueError("Relation changes must be symmetric")
    triangle = np.tril_indices(len(llm_delta), -1)
    a, b = llm_delta[triangle], static_delta[triangle]
    if np.std(a) == 0 or np.std(b) == 0:
        raise ValueError("Pattern correlation is undefined for a constant change matrix")
    return float(np.corrcoef(a, b)[0, 1])


def build(root, output, model_ids, layout="panels"):
    if "llama31_8b" not in model_ids:
        return []
    apply_style()
    source = paper_root() / "data/static/exploratory_edges.csv"
    frame = pd.read_csv(source)
    settings = list(frame.groupby(["mode", "dimension", "epochs"], sort=False))
    fig, axes = plt.subplots(2, len(settings), figsize=(11.5, 5.5), sharex="row", sharey="row")
    fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.83, hspace=.53, wspace=.17)
    rows = (("llm_layer24_delta", "word2vec_axis_cosine_change", "Axis cosine change"),
            ("llm_projection_correlation_change", "word2vec_projection_correlation_change", "Projection correlation change"))
    summaries = []
    for row_index, (xcol, ycol, label) in enumerate(rows):
        limit = np.ceil(np.abs(frame[[xcol, ycol]].to_numpy()).max() * 10) / 10
        for column, (setting, sub) in enumerate(settings):
            ax = axes[row_index, column]
            political = (sub.axis_a == "liberal-conservative") | (sub.axis_b == "liberal-conservative")
            ax.axhline(0, color=COLORS["grid"], lw=.6)
            ax.axvline(0, color=COLORS["grid"], lw=.6)
            ax.scatter(sub.loc[~political, xcol], sub.loc[~political, ycol],
                       s=7, color=COLORS["muted"], alpha=.33, edgecolors="none", rasterized=True)
            ax.scatter(sub.loc[political, xcol], sub.loc[political, ycol],
                       s=10, color=COLORS["factuality"], alpha=.8, edgecolors="none", rasterized=True)
            r = sub[[xcol, ycol]].corr().iloc[0, 1]
            r_nonpolitical = sub.loc[~political, [xcol, ycol]].corr().iloc[0, 1]
            ax.text(.03, .97, f"r = {r:.2f}\nexcl. political = {r_nonpolitical:.2f}",
                    transform=ax.transAxes, va="top", fontsize=7)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
            if row_index == 0:
                mode, dimension, epochs = setting
                ax.set_title(f"{'Continued' if mode == 'pretrained' else 'From scratch'}\n{dimension}d · {epochs} epochs", fontsize=9)
            ax.set_xlabel("Llama change", fontsize=8)
            if column == 0:
                ax.set_ylabel(f"{label}\nWord2vec change", fontsize=8)
            summaries.append(dict(mode=setting[0], dimension=setting[1], epochs=setting[2],
                                  relation=label, pearson=r, pearson_excluding_political=r_nonpolitical))
    fig.text(.075, .97, "Static embeddings: exploratory comparison", fontsize=13, weight="medium")
    fig.text(.075, .035, "Each point is one of 528 axis relationships. Blue points involve the political axis; gray points do not.\n"
             "Liberal − conservative; 3-seed average; 33 matched axes / 296 anchor pairs; 14,028 shared projection words.\n"
             "Recipes differ in initialization, vocabulary, frequencies, and learning rate. Continued setting chosen after prior results.",
             fontsize=7.5, color=COLORS["muted"])
    paths = save_figure(fig, Path(output) / "experimental_static_embedding_comparison")
    support = Path(output) / "supplementary_files"
    table = support / "experimental_static_embedding_summary.csv"
    pd.DataFrame(summaries).to_csv(table, index=False)
    receipt = support / "experimental_static_embedding_provenance.json"
    write_json(receipt, {"status": "experimental_not_finalized", "source_sha256": sha256(source),
                        "input_receipt": json.loads((source.parent / "provenance.json").read_text()),
                        "inference": "Descriptive; no independent-edge p-values"})
    return paths + [table, receipt]


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare a new, explicitly matched static-embedding recipe")
    p.add_argument("--input", type=Path, required=True,
                   help="NPZ with liberal/conservative [seed,axis,axis], llm_difference [axis,axis], axis_names and seed_ids")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.output.exists():
        raise FileExistsError(a.output)
    with np.load(a.input, allow_pickle=False) as data:
        names = data["axis_names"].tolist()
        seeds = data["seed_ids"].tolist()
        if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
            raise ValueError("Axis names and seed IDs must be unique and consistently ordered")
        average, each = paired_differences(data["liberal"], data["conservative"])
        if len(names) != len(average) or len(seeds) != len(each):
            raise ValueError("Axis/seed identities do not match the arrays")
        result = {"status": "experimental", "axis_names": names, "seed_ids": seeds,
                  "pearson": compare(data["llm_difference"], average),
                  "per_seed_pearson": [compare(data["llm_difference"], matrix) for matrix in each],
                  "source_sha256": sha256(a.input), "inference": "Descriptive; no independent-edge p-values"}
    write_json(a.output, result)


if __name__ == "__main__":
    main()
