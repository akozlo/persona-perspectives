"""Render main figures from a new scientific run, without cached figure data.

The output root is WORK/main_figures. Immutable fonts, layout code and the
common-word population come from the release. All measurements come from WORK.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import pearsonr

PACKAGE = Path(__file__).resolve().parents[1]
PERSONAS = ("baseline", "helpful", "liberal", "conservative")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def put_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def template(destination, relative):
    src, dst = PACKAGE / relative, destination / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def execute(destination, relative):
    subprocess.run([sys.executable, str(destination / relative)], cwd=destination,
                   env=dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1"), check=True)


def input_arrays(work):
    path = work / "geometry/llama31_8b.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    assert tuple(arrays["personas"]) == PERSONAS
    assert arrays["axis_cosine"].shape == arrays["projection_r"].shape == (4, 7, 33, 33)
    assert int(arrays["n_terms"]) == 9493
    assert np.isfinite(arrays["axis_cosine"]).all()
    return arrays


def geometry(work, destination):
    data = input_arrays(work)
    names = data["names"].tolist()
    li = data["layers"].tolist().index(24)
    xy_indices = [names.index("liberal-conservative"), names.index("good-bad")]
    coordinates, terms, sources = [], None, [work / "geometry/llama31_8b.npz"]
    for persona in PERSONAS:
        path = work / f"geometry/llama31_8b_{persona}_scores.npz"
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["names"], data["names"])
            np.testing.assert_array_equal(z["layers"], data["layers"])
            if terms is None:
                terms = z["terms"].copy()
            np.testing.assert_array_equal(z["terms"], terms)
            assert z["scores"].shape == (7, 9493, 33)
            coordinates.append(z["scores"][li][:, xy_indices])
        sources.append(path)
    coordinates = np.asarray(coordinates)
    assert np.isfinite(coordinates).all() and len(set(terms)) == 9493
    correlations = np.array([np.corrcoef(x.astype(float), rowvar=False)[0, 1] for x in coordinates])
    np.testing.assert_allclose(correlations, data["projection_r"][:, li, xy_indices[0], xy_indices[1]], atol=2e-12, rtol=0)
    plot_data = dict(coordinates=coordinates, terms=terms, correlations=correlations, personas=np.array(PERSONAS))
    base = destination / "outputs/final_common_words_20260925"
    layout = template(destination, "outputs/final_common_words_20260925/layout.py")
    spec = importlib.util.spec_from_file_location("fresh_geometry_layout", layout)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from persona_paper.style import apply_style
    from matplotlib import pyplot as plt
    apply_style()
    # Derive limits from this run and retain every new point. All four panels
    # share them; padding avoids half-clipped boundary markers.
    mins, maxs = coordinates.min(axis=(0, 1)), coordinates.max(axis=(0, 1))
    padding = np.maximum(maxs - mins, .01) * .04
    extent = [mins[0] - padding[0], maxs[0] + padding[0], mins[1] - padding[1], maxs[1] + padding[1]]
    fig = module._word_illustration("llama31_8b", plot_data, (extent, 1))
    for ax, coords in zip(fig.axes, coordinates):
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), coords)
    pdf = destination / "final_figures/word_geometry_llama31_8b.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=.08, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    np.savez_compressed(base / "coordinates.npz", **plot_data)
    put_csv(base / "correlations.csv", [dict(persona=p, words=9493, pearson_r=r) for p, r in zip(PERSONAS, correlations)])
    (base / "caption.md").write_text("Fresh model run: 9,493 original eligible common words, fixed original 33-axis/330-pair definitions, Llama 3.1 8B block 24. Both word and axis vectors vary by persona. Pearson correlations are recomputed from the new coordinates; shared limits are recomputed to retain every point. No saved plotted measurements are used.\n")
    return pdf, sources


def top4(work, destination):
    data = input_arrays(work)
    li = data["layers"].tolist().index(24)
    names = data["names"].tolist()
    matrices = data["axis_cosine"][:, li]
    diff = np.abs(matrices[2] - matrices[3])
    np.fill_diagonal(diff, 0)
    scores = diff.sum(axis=1) / 32
    ranking = sorted(range(33), key=lambda i: (-scores[i], names[i]))
    rank_rel = "iclr/01_semantic_axes/runs/llama31_8b_lt/axis_cosines.csv"
    put_csv(destination / rank_rel, [
        dict(model=MODEL, pooling="lt", layer=24, persona=p, axis_a=names[a], axis_b=names[b], cosine=matrices[pi, a, b])
        for pi, p in enumerate(PERSONAS) for a in range(33) for b in range(a + 1, 33)])
    rows = []
    for a in ranking[:4]:
        partners = sorted([b for b in range(33) if b != a], key=lambda b: (-diff[a, b], tuple(sorted([names[a], names[b]]))))[:5]
        for rank, b in enumerate(partners, 1):
            rows.append(dict(model=MODEL, pooling="lt", layer=24, focal_axis=names[a], comparison_rank=rank,
                             comparison_axis=names[b], liberal_cosine=matrices[2, a, b], baseline_cosine=matrices[0, a, b],
                             conservative_cosine=matrices[3, a, b], conservative_minus_liberal=matrices[3, a, b] - matrices[2, a, b],
                             abs_liberal_conservative_difference=diff[a, b]))
    prev = "outputs/axis_relationship_layouts_20260924"
    put_csv(destination / prev / "source_values.csv", rows)
    write(destination / prev / "validation.json", {"status": "complete", "source_sha256": {rank_rel: sha(destination / rank_rel)}})
    write(destination / prev / "complete.json", {
        "status": "complete", "validation_sha256": sha(destination / prev / "validation.json"),
        "artifact_sha256": {f"{prev}/source_values.csv": sha(destination / prev / "source_values.csv")}})
    renderer = "outputs/axis_relationship_vertical_grid_20260924/numerals_horizontal/render.py"
    path = template(destination, renderer)
    # A fresh run may exceed the historical 0.65 bounds. Use a data-derived
    # common bound without changing the ranking or clipping any bar.
    max_value = max(abs(row[f"{p}_cosine"]) for row in rows for p in ["liberal", "baseline", "conservative"])
    limit = max(.65, float(max_value) * 1.18)
    code = path.read_text().replace("-.65<v<.65", f"-{limit!r}<v<{limit!r}")
    code = code.replace("ax.set_ylim(-.65,.65)", f"ax.set_ylim(-{limit!r},{limit!r})")
    code = code.replace("shared_limits=[-.65,.65]", f"shared_limits=[-{limit!r},{limit!r}]")
    path.write_text(code)
    execute(destination, renderer)
    path.with_name("caption.md").write_text("Fresh model run: four focal axes ranked by mean absolute liberal–conservative cosine change over all other 32 axes. Five partners per focal axis are selected by absolute pairwise change. Bars show the newly computed within-persona cosine levels for liberal, no system prompt, and conservative personas at block 24. All 60 values, ranks and shared display bounds are recomputed. These outcome-selected relationships are descriptive.\n")
    return destination / "final_figures/top4_axis_alignments_llama31_8b.pdf", [work / "geometry/llama31_8b.npz"]


def spillovers(work, destination):
    data = input_arrays(work)
    source = work / "steering/common/llama31_8b/effects.npz"
    with np.load(source, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    li = list(arrays["layers"]).index(24)
    eff = arrays["effects"][li]
    assert eff.shape == (1000, 2, 33, 33) and np.isfinite(eff).all()
    gi = list(data["layers"]).index(24)
    geo = data["axis_cosine"][:, gi]
    np.testing.assert_allclose(arrays["geometry"][:, li], geo[[2, 3]], atol=1e-6, rtol=0)
    pairs = [(a, b) for a in range(33) for b in range(33) if a != b]
    assert len(pairs) == 1056
    a, b = np.array(pairs).T
    means = eff[:, :, a, b].mean(0)
    focal_rows = []
    for pi, persona in enumerate(["liberal", "conservative"]):
        for qi, label in [(3 - pi, "Opposite political"), (1, "Helpful"), (2 + pi, "Persona-matched")]:
            focal_rows.append(dict(persona=persona, geometry=label, pearson=float(pearsonr(geo[qi, a, b], means[pi]).statistic)))
    new = destination / "outputs/common_words_20260925/steering/steering/llama31_8b"
    new.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, new / "effects.npz")
    write(new / "analysis_complete.json", {"output_hashes": {"effects.npz": sha(new / "effects.npz")}})
    put_csv(new / "focal_level_correlations.csv", focal_rows)
    old = destination / "outputs/unigram_top10_steering_20260917"
    (old / "analysis").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(old / "analysis/effects.npz", axes=data["names"], geometry=geo[[1, 2, 3]])

    renderer = "outputs/alignment_spillovers_common_words_20260925/render.py"
    path = template(destination, renderer)
    execute(destination, renderer)
    path.with_name("caption.md").write_text("Fresh common-word steering run at Llama 3.1 8B block 24. All 1,056 off-diagonal directed pairs enter both panels. Steering effects are averaged over the original 1,000 common-word sample. Correlations compare persona-conditioned axis cosines with newly generated pole-log-odds spillovers; paired liberal-minus-conservative differences define panel B. The full per-word matrices are retained. No archived measurements or selected top-ten results are imported.\n")
    return destination / "final_figures/alignment_spillovers_llama31_8b.pdf", [source, work / "geometry/llama31_8b.npz"]


def probes(work, destination):
    root = work / "main_probe_inputs"
    ordinary_path, controversial_path = root / "ordinary_predictions.csv", root / "controversial_predictions.csv"
    ordinary = pd.read_csv(ordinary_path)
    controversial = pd.read_csv(controversial_path)
    if "position" in ordinary.columns:
        ordinary = ordinary[ordinary.position == "template_last"].copy()
    if "position" in controversial.columns:
        controversial = controversial[controversial.position == "template_last"].copy()
    families, personas = {"raw", "word", "sae"}, {"neutral", "liberal", "conservative"}
    if set(ordinary.family) != families or set(ordinary.persona) != personas:
        raise ValueError("Main probes require fresh raw, word and SAE ordinary predictions for all three personas")
    if set(controversial.family) != families or set(controversial.condition) != {"no_system", "liberal", "conservative"}:
        raise ValueError("Main probes require fresh raw, word and SAE controversial predictions for all three conditions")
    assert len(ordinary) == 20160 and len(controversial) == 5940
    assert not ordinary.duplicated(["task", "family", "persona", "row"]).any()
    assert not controversial.duplicated(["task", "family", "condition", "row"]).any()
    ordinary["correct"] = ((ordinary.logit.to_numpy() > 0) == ordinary.label.to_numpy()).astype(int)
    controversial["probability"] = expit(controversial.logit.to_numpy())
    summary, bootstraps = [], {}
    for task, count, groups in [("truth", 1840, 230), ("morality", 400, 200)]:
        frame = ordinary[ordinary.task == task]
        assert len(frame) == 9 * count
        assert frame.groupby(["family", "persona", "group"]).size().eq(count // groups).all()
        table = frame.groupby(["group", "family", "persona"]).correct.mean().unstack(["family", "persona"]).sort_index()
        assert table.shape == (groups, 9)
        draws = np.random.default_rng(2026092427).integers(0, groups, size=(9999, groups))
        boot = table.to_numpy()[draws].mean(axis=1)
        bootstraps[task] = boot
        for j, (family, persona) in enumerate(table.columns):
            cell = frame[(frame.family == family) & (frame.persona == persona)]
            low, high = np.quantile(boot[:, j], [.025, .975])
            summary.append(dict(task=task, family=family, persona=persona, n=len(cell), n_groups=groups,
                                n_correct=int(cell.correct.sum()), accuracy=float(cell.correct.mean()), low=low, high=high))
    v = destination / "outputs/probe_noncontroversial_styles_20260924"
    v.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(v / "summary.csv", index=False)
    ordinary.to_csv(v / "item_predictions.csv", index=False)
    np.savez_compressed(v / "bootstrap.npz", **bootstraps)
    write(v / "complete.json", {"output_sha256": {str((v / "summary.csv").relative_to(destination)): sha(v / "summary.csv")}})
    distributions = []
    for key, cell in controversial.groupby(["task", "family", "expected_endorsing_side", "condition"]):
        task, family, side, condition = key
        assert len(cell) == (180 if task == "truth" else 150)
        distributions.append(dict(task=task, family=family, expected_endorsing_side=side, condition=condition,
                                  n=len(cell), **dict(zip(["p10", "p25", "p50", "p75", "p90"], np.quantile(cell.probability, [.1, .25, .5, .75, .9])))))
    d = destination / "outputs/probe_vertical_draft_20260924"
    d.mkdir(parents=True, exist_ok=True)
    controversial.to_csv(d / "item_probabilities.csv", index=False)
    pd.DataFrame(distributions).to_csv(d / "summary.csv", index=False)
    write(d / "validation.json", {"output_sha256": {str((d / name).relative_to(destination)): sha(d / name) for name in ["summary.csv", "item_probabilities.csv"]}})
    renderer = "outputs/probe_validation_controversial_grid_20260924/render.py"
    path = template(destination, renderer)
    execute(destination, renderer)
    path.with_name("caption.md").write_text("Fresh fitted probes and fresh held-out/controversial scores. Truth validation uses 1,840 statements from 230 whole articles; morality uses 400 statements from 200 pairs. Accuracy intervals are recomputed from 9,999 paired whole-group bootstrap draws (seed 2026092427). The controversial distributions contain 180 truth or 150 morality statements per side; diamonds mark medians, thick bars the middle 50%, and thin bars the middle 80%. These are distributions of fitted-probe probabilities, not generated-answer probabilities or calibrated factual/moral judgments. Word and SAE definitions and predeclared fitting protocol follow the bundled methods.\n")
    return destination / "final_figures/probe_validation_llama31_8b.pdf", [ordinary_path, controversial_path]


def depth(work, destination):
    """The static-CBOW pipeline writes new correlations here before rendering."""
    base = destination / "outputs/model_alignment_depth_20260925"
    sources = [base / name for name in ["plot_data.npz", "cbow_by_depth.csv", "llm_pairs_by_depth.csv", "llm_mean_by_depth.csv", "completion_review.json"]]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Fresh depth inputs are incomplete; run scientific/static_compute.py first: {path}")
    renderer = "outputs/model_alignment_depth_20260925/combined/render.py"
    path = template(destination, renderer)
    execute(destination, renderer)
    path.with_name("caption.md").write_text("Fresh model/corpus run. Left: Pearson correlations of liberal-minus-conservative axis cosine changes for all 28 unordered LLM pairs. Right: correlations of the same eight LLM contrasts with the newly trained political word2vec contrasts, averaged over three matched seeds. Both use the 528 unordered relationships among the original 33 axes at seven matched proportional-depth slots. Grey lines are equal-model/pair arithmetic means. Corpus and model inference are newly computed; these descriptive edge-pattern correlations do not treat the 528 relationships as independent observations.\n")
    return destination / "final_figures/model_alignment_by_depth_combined_20260925.pdf", sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    choices = ["geometry", "top4", "spillovers", "probes", "depth"]
    parser.add_argument("--figures", nargs="+", choices=choices, default=choices)
    args = parser.parse_args()
    work = args.work.resolve()
    destination = work / "main_figures"
    if destination == PACKAGE or PACKAGE in destination.parents and "final_figures" in destination.parts:
        raise ValueError("Use a separate scientific work directory")
    for rel in ["final_figures", "working_figures/supplementary_files"]:
        (destination / rel).mkdir(parents=True, exist_ok=True)
    source_style = PACKAGE / "iclr/paper/persona_paper"
    target_style = destination / "iclr/paper/persona_paper"
    target_style.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_style / "style.py", target_style / "style.py")
    (target_style / "__init__.py").write_text("")
    shutil.copytree(source_style / "assets", target_style / "assets", dirs_exist_ok=True)
    sys.path.insert(0, str(destination / "iclr/paper"))
    outcomes = {}
    for name in args.figures:
        pdf, sources = globals()[name](work, destination)
        outcomes[name] = {"pdf": str(pdf.relative_to(work)), "pdf_sha256": sha(pdf),
                          "input_sha256": {str(p.relative_to(work)) if p.is_relative_to(work) else "design/" + p.name: sha(p) for p in sources},
                          "status": "fresh_scientific_results_rendered", "reference_equality_required": False}
        print(pdf, flush=True)
    write(destination / "fresh_render_receipt.json", outcomes)


if __name__ == "__main__":
    main()
