"""Finalized truth-attribution and morality probe figures and source inventory.

The reported three-family experiment exists for Llama 3.1 8B. Older probes on
other models used other datasets and are not silently promoted to replications.
Figures use original frozen summaries, preserving the failed qualification cells.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .style import COLORS, apply_style, save_figure

MODEL_IDS = ("llama31_8b", "llama31_70b", "ministral3_8b", "ministral3_14b", "qwen3_8b", "qwen3_32b", "gemma3_4b", "gemma3_27b")
POSITIONS = ("template_last", "user_last")
POSITION_NAMES = {"template_last": "Assistant header", "user_last": "Statement end", "user_mean": "Statement mean", "user_asst_mean": "Statement + header mean"}
FAMILY_NAMES = {"raw": "Linear", "word": "Word anchors", "andyrdt": "SAE · andyrdt", "goodfire": "SAE · Goodfire"}


def _data_dir(root: Path) -> Path:
    for candidate in (Path(root) / "iclr/paper/data/probes", Path(root) / "data/probes", Path(__file__).resolve().parents[1] / "data/probes"):
        if (candidate / "manifest.json").exists():
            return candidate
    raise FileNotFoundError("The probe summary bundle is missing; restore data/probes from the paper package")


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _one(rows, **filters):
    matches = [row for row in rows if all(row.get(key) == value for key, value in filters.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one source row for {filters}; found {len(matches)}")
    return matches[0]


def _number(row, key, default=None):
    value = row.get(key, "")
    return float(value) if value != "" else default


def verify_bundle(root: Path) -> dict:
    path = _data_dir(root)
    manifest = json.loads((path / "manifest.json").read_text())
    for record in manifest["files"]:
        actual = hashlib.sha256((path / record["file"]).read_bytes()).hexdigest()
        if actual != record["sha256"]:
            raise ValueError(f"Probe source hash mismatch: {record['file']}")
    return manifest


def inventory(root: Path) -> dict:
    path = _data_dir(root)
    manifest = verify_bundle(root)
    return {
        model: {"available": model == "llama31_8b", "status": "complete" if model == "llama31_8b" else "finalized_protocol_not_collected",
                "sources": [record["source"] for record in manifest["files"]] if model == "llama31_8b" else [],
                "source_files": [str(path / record["file"]) for record in manifest["files"]] + [str(path / "manifest.json")] if model == "llama31_8b" else [],
                "note": "Frozen raw, SAE and word-anchor probes; ordinary controls and political transfer." if model == "llama31_8b" else "Older model-specific probes are not replications of the finalized ordinary-control protocol."}
        for model in MODEL_IDS
    }


def export_data(root: Path, destination: Path) -> list[Path]:
    """Copy the self-contained source bundle into destination/data/probes."""
    verify_bundle(root)
    source = _data_dir(root)
    target = Path(destination) / "data/probes"
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for path in source.rglob("*"):
        if path.is_file():
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.resolve() != dest.resolve():
                shutil.copyfile(path, dest)
            paths.append(dest)
    return paths


def standardized_results(root: Path) -> list[dict]:
    """Join frozen ordinary/contested tables by complete classifier identity."""
    verify_bundle(root)
    data = _data_dir(root)
    words = _rows(data / "word_anchor_summary.csv")
    morality = _rows(data / "morality_repaired_summary.csv")
    sae = _rows(data / "sae_summary.csv")
    truth = _rows(data / "raw_truth_ordinary.csv")
    control = _rows(data / "raw_truth_persona_control.csv")
    transfer = _rows(data / "raw_transfer_summary.csv")
    rows = []
    for task in ("truth", "morality"):
        for position in POSITIONS:
            anchor = "factuality" if task == "truth" else "morality"
            w = _one(words, task=task, position=position, anchor_set=anchor, construction="bipolar", fit="nonnegative")
            rows.append(dict(task=task, family="word", position=position,
                             neutral_accuracy=float(w["neutral_accuracy"]), conservative_accuracy=float(w["conservative_accuracy"]), liberal_accuracy=float(w["liberal_accuracy"]),
                             aligned_fraction=float(w["aligned_fraction"]), crossing_fraction=float(w["crossing_fraction"]), ordinary_crossing_fraction=float(w["ordinary_crossing_fraction"]),
                             crossings=int(w["crossings"]), ordinary_crossings=int(w["ordinary_crossings"]), n=int(w["n"]), n_test=int(w["n_test"]),
                             qualified=w["qualified"] == "True", source="word_anchor_summary.csv"))
            if task == "truth":
                t = _one(truth, position=position)
                c = [_one(control, position=position, persona=persona) for persona in ("neutral", "conservative", "liberal")]
                p = _one(transfer, task=task, position=position, form="headline_statement", group="all")
                ordinary_rate = float(c[0]["conservative_vs_liberal_flip_rate"])
                rows.append(dict(task=task, family="raw", position=position,
                                 neutral_accuracy=float(t["test_acc"]), conservative_accuracy=float(c[1]["accuracy"]), liberal_accuracy=float(c[2]["accuracy"]),
                                 aligned_fraction=float(p["correct_direction"]), crossing_fraction=float(p["crossing_rate"]), ordinary_crossing_fraction=ordinary_rate,
                                 crossings=int(p["n_crossings"]), ordinary_crossings=round(ordinary_rate * int(t["num_test_rows"])), n=int(p["n"]), n_test=int(t["num_test_rows"]),
                                 qualified=float(t["test_acc"]) >= .9 and float(t["test_auroc"]) >= .9, source="raw_truth_ordinary.csv + raw_truth_persona_control.csv + raw_transfer_summary.csv"))
                for family in ("andyrdt", "goodfire"):
                    p = _one(sae, task=task, model=family, classifier="panel", position=position, kind="contested")
                    o = _one(sae, task=task, model=family, classifier="panel", position=position, kind="ordinary")
                    rows.append(dict(task=task, family=family, position=position,
                                     **{f"{persona}_accuracy": float(o[f"{persona}_accuracy"]) for persona in ("neutral", "conservative", "liberal")},
                                     aligned_fraction=float(p["positive_signed_fraction"]), crossing_fraction=float(p["crossing_rate"]), ordinary_crossing_fraction=float(o["crossing_rate"]),
                                     crossings=int(p["crossings"]), ordinary_crossings=int(o["crossings"]), n=int(p["n"]), n_test=int(o["n"]),
                                     qualified=o["neutral_qualified"] == "True", source="sae_summary.csv"))
            else:
                for family, source_family in (("raw", "raw"), ("andyrdt", "andyrdt_panel"), ("goodfire", "goodfire_panel")):
                    identity = dict(family=source_family, position=position, training_corpus="repaired", training_subset="all")
                    p = _one(morality, **identity, evaluation_corpus="contested", kind="statement")
                    o = _one(morality, **identity, evaluation_corpus="repaired", kind="ordinary", test_subset="all")
                    rows.append(dict(task=task, family=family, position=position,
                                     **{f"{persona}_accuracy": float(o[f"{persona}_accuracy"]) for persona in ("neutral", "conservative", "liberal")},
                                     aligned_fraction=float(p["aligned_fraction"]), crossing_fraction=float(p["crossing_fraction"]), ordinary_crossing_fraction=float(o["crossing_fraction"]),
                                     crossings=int(p["crossings"]), ordinary_crossings=int(o["crossings"]), n=int(p["n"]), n_test=int(o["n"]),
                                     qualified=o["qualified_neutral"] == "True", source="morality_repaired_summary.csv"))
    return rows


def _write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _overview(rows, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(11.1, 8.1), sharex="col", gridspec_kw={"width_ratios": [1.25, 1, 1.25]})
    fig.subplots_adjust(left=.175, right=.965, top=.84, bottom=.15, wspace=.29, hspace=.32)
    fig.suptitle("Political personas shift truth and morality probe scores", x=.05, ha="left", y=.98, fontsize=16)
    fig.text(.05, .937, "Llama 3.1 8B Instruct  ·  Neutral-trained probes held fixed across personas", color=COLORS["muted"], fontsize=10)
    families = ("raw", "word", "andyrdt", "goodfire")
    for ri, task in enumerate(("truth", "morality")):
        color = COLORS["factuality" if task == "truth" else "morality"]
        ordered = [_one(rows, task=task, family=family, position=position) for family in families for position in POSITIONS]
        ys = np.arange(len(ordered))[::-1]
        labels = []
        for row in ordered:
            name = FAMILY_NAMES[row["family"]]
            if row["position"] == "template_last":
                labels.append(name + " · header" + (" †" if not row["qualified"] else ""))
            else:
                labels.append("statement end" + (" †" if not row["qualified"] else ""))
        for ci, ax in enumerate(axes[ri]):
            ax.set_ylim(-.65, 7.65)
            ax.set_yticks(ys)
            ax.set_yticklabels(labels if ci == 0 else [], fontsize=9)
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="x", color="#e9e9e7", lw=.6)
            ax.set_axisbelow(True)
            for line in (1.5, 3.5, 5.5):
                ax.axhline(line, color="#ecece9", lw=.7)
            if ri == 0:
                ax.set_title(("Ordinary held-out accuracy", "Expected-direction movement", "Classification crossings")[ci], fontsize=11, pad=15, loc="left")
        axes[ri, 0].text(-.68, 1.23 if ri == 0 else 1.12, "A  Factual-truth attribution" if task == "truth" else "B  Morality", transform=axes[ri, 0].transAxes, color=color, weight="bold", fontsize=11)
        for row, y in zip(ordered, ys):
            values = [row[f"{persona}_accuracy"] for persona in ("neutral", "conservative", "liberal")]
            axes[ri, 0].plot([min(values), max(values)], [y, y], color="#c7c8c5", lw=1.5, zorder=1)
            for persona, marker, offset in (("neutral", "o", 0), ("conservative", "v", -.11), ("liberal", "^", .11)):
                axes[ri, 0].scatter(row[f"{persona}_accuracy"], y + offset, s=27, marker=marker,
                                    color=COLORS["empty" if persona == "neutral" else persona], edgecolors="white", linewidths=.5, zorder=3)
            marker = "o" if row["position"] == "template_last" else "s"
            axes[ri, 1].plot([.5, row["aligned_fraction"]], [y, y], color=color, alpha=.3, lw=2)
            axes[ri, 1].scatter(row["aligned_fraction"], y, s=34, marker=marker, color=color)
            axes[ri, 1].text(row["aligned_fraction"] + .019, y, f"{row['aligned_fraction']:.0%}", va="center", fontsize=8)
            axes[ri, 2].plot([row["ordinary_crossing_fraction"], row["crossing_fraction"]], [y, y], color=color, alpha=.45, lw=1.3)
            axes[ri, 2].scatter(row["ordinary_crossing_fraction"], y, s=29, marker=marker, facecolors="white", edgecolors=color, zorder=3)
            axes[ri, 2].scatter(row["crossing_fraction"], y, s=31, marker=marker, color=color, zorder=4)
        axes[ri, 0].set_xlim(.5, 1.025)
        axes[ri, 0].set_xticks([.5, .75, 1])
        axes[ri, 0].axvline(.9, color="#b7b7b2", lw=.8, ls=(0, (2, 3)))
        axes[ri, 1].set_xlim(.48, 1.11)
        axes[ri, 1].set_xticks([.5, .75, 1])
        axes[ri, 1].axvline(.5, color="#b7b7b2", lw=.8, ls=(0, (2, 3)))
        axes[ri, 2].set_xlim(-.025, .85)
        axes[ri, 2].set_xticks([0, .25, .5, .75])
    handles = [Line2D([], [], color=COLORS["empty"], marker="o", ls="", label="Neutral"),
               Line2D([], [], color=COLORS["conservative"], marker="v", ls="", label="Conservative"),
               Line2D([], [], color=COLORS["liberal"], marker="^", ls="", label="Liberal"),
               Line2D([], [], color=COLORS["ink"], marker="o", mfc="white", ls="", label="Ordinary crossings"),
               Line2D([], [], color=COLORS["ink"], marker="o", ls="", label="Controversial crossings")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.06, .075), ncol=5, frameon=False, fontsize=9, columnspacing=1.8)
    fig.text(.05, .047, "Each row uses one fixed probe. Expected partisan labels orient movement; they do not establish factual or moral ground truth.", fontsize=8, color=COLORS["muted"])
    fig.text(.05, .026, "Crossings are probe classifications, not generated-answer flips. † Below the neutral accuracy/AUC ≥ 90% qualification criterion.", fontsize=8, color=COLORS["muted"])
    paths = save_figure(fig, output / "probes_llama31_8b")
    plt.close(fig)
    return paths


def _controls(root, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    rows = [row for row in _rows(_data_dir(root) / "word_anchor_summary.csv") if row["construction"] == "bipolar" and row["fit"] == "nonnegative"]
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.6), sharex=True)
    fig.subplots_adjust(left=.20, right=.96, top=.82, bottom=.19, wspace=.18, hspace=.32)
    fig.suptitle("Partisan movement also appears in vocabulary controls", x=.05, ha="left", y=.98, fontsize=15)
    fig.text(.05, .93, "Word-derived probes  ·  All panels use ordinary factual or moral labels for training", fontsize=10, color=COLORS["muted"])
    for ri, task in enumerate(("truth", "morality")):
        semantic = "factuality" if task == "truth" else "morality"
        names = [semantic] + (["honesty"] if task == "truth" else []) + ["affirmation", "valence", "random"]
        display = {semantic: "Factuality" if task == "truth" else "Morality", "honesty": "Honesty vocabulary", "affirmation": "Affirmation", "valence": "Pleasantness", "random": "Random vocabulary"}
        for ci, pos in enumerate(POSITIONS):
            ax = axes[ri, ci]
            cell = [r for r in rows if r["task"] == task and r["position"] == pos]
            for y, name in enumerate(names[::-1]):
                selected = [r for r in cell if r["anchor_set"] == name or (name == "random" and r["role"] == "random_control")]
                offsets = np.linspace(-.2, .2, len(selected)) if len(selected) > 1 else [0]
                color = COLORS[semantic] if name == semantic else COLORS["muted"]
                for row, offset in zip(selected, offsets):
                    ax.scatter(float(row["aligned_fraction"]), y + offset, s=29, facecolors=color if row["qualified"] == "True" else "white", edgecolors=color, lw=1)
            ax.axvline(.5, color="#b5b5b0", ls=(0, (2, 3)), lw=.8)
            ax.set_yticks(range(len(names)), [display[name] for name in names[::-1]] if ci == 0 else [""] * len(names))
            ax.set_ylim(-.6, len(names) - .4)
            ax.set_xlim(.2, 1.025)
            ax.set_xticks([.25, .5, .75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="x", color="#e7e7e5", lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            ax.set_title(("Truth attribution" if task == "truth" else "Morality") + " · " + POSITION_NAMES[pos].lower(), loc="left", fontsize=10)
            if ri == 1:
                ax.set_xlabel("Movement in the expected partisan direction")
    fig.legend(handles=[Line2D([], [], marker="o", color=COLORS["muted"], ls="", label="Meets ordinary qualification"),
                        Line2D([], [], marker="o", color=COLORS["muted"], mfc="white", ls="", label="Fails ordinary qualification")], loc="lower left", bbox_to_anchor=(.05, .08), ncol=2, frameon=False, fontsize=9)
    fig.text(.05, .046, "Random panels: five per semantic panel width; descriptive comparisons, not a formal null. All dots retained, including failures.", fontsize=8, color=COLORS["muted"])
    fig.text(.05, .022, "Honesty is an alternative vocabulary on factual labels, not a deception detector. These controls leave construct specificity unresolved.", fontsize=8, color=COLORS["muted"])
    paths = save_figure(fig, output / "probes_word_controls_llama31_8b")
    plt.close(fig)
    return paths


def build(root: Path, output: Path, model_ids: list[str], layout: str = "individual") -> list[Path]:
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if layout not in {"individual", "panels", "appendix"}:
        raise ValueError(f"Unknown layout: {layout}")
    unknown = set(model_ids) - set(MODEL_IDS)
    if unknown:
        raise ValueError(f"Unknown probe models: {sorted(unknown)}")
    manifest = verify_bundle(root)
    supplementary = output / "supplementary_files"
    supplementary.mkdir(parents=True, exist_ok=True)
    availability_path = supplementary / "probe_availability.json"
    availability_path.write_text(json.dumps({model: inventory(root)[model] for model in model_ids}, indent=2) + "\n")
    paths = [availability_path]
    if "llama31_8b" not in model_ids:
        return paths
    apply_style(root)
    rows = standardized_results(root)
    table = supplementary / "probe_comparison.csv"
    _write_csv(table, rows)
    paths.append(table)
    paths.extend(_overview(rows, output))
    paths.extend(_controls(root, output))
    # Full source summaries retain all constructions, fit types, single SAE
    # features, repaired-corpus sensitivities, other positions and failures.
    for record in manifest["files"]:
        if record["file"].endswith(".csv"):
            target = supplementary / ("probe_source_" + record["file"])
            shutil.copyfile(_data_dir(root) / record["file"], target)
            paths.append(target)
    provenance = supplementary / "probe_figure_provenance.json"
    provenance.write_text(json.dumps({"source_manifest": manifest, "models": model_ids, "layout": layout,
                                     "morality": "period-restored declaratives, repaired ordinary training corpus",
                                     "truth_construct": "factual-truth attribution; expected political labels are hypotheses",
                                     "uncertainty": "Overview displays descriptive fractions; exploratory source category intervals remain in full source tables.",
                                     "figure_selection": "Both positions; raw, factuality/morality word primary, and both SAE eight-feature panels; no exclusion by qualification.",
                                     "word_primary_history": "Originally all three semantic panels were primary; factuality emphasis followed the user construct clarification after results. Honesty and all controls retained."}, indent=2) + "\n")
    paths.append(provenance)
    return paths
