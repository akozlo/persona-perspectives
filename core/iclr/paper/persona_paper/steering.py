"""Validated steering results and paper figures, independent of GPU collection.

The report consumes only completed analyses. It never combines partial all-axis
collection with the earlier completed top-ten design. All interval endpoints are
read from the frozen paired-word bootstrap, with no new significance selection.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .style import COLORS, DIVERGING, apply_style, save_figure


MODEL_NAMES = {
    "llama31_8b": "Llama 3.1 8B", "llama31_70b": "Llama 3.1 70B",
    "ministral3_8b": "Ministral 3 8B", "ministral3_14b": "Ministral 3 14B",
    "qwen3_8b": "Qwen3 8B", "qwen3_32b": "Qwen3 32B",
    "gemma3_4b": "Gemma 3 4B", "gemma3_27b": "Gemma 3 27B",
}
TOP10 = Path("outputs/unigram_top10_steering_20260917")
ALL33 = Path("outputs/all33_model_steering_20260922")
FOCUSED = Path("outputs/all33_fast_steering_20260923")
TABLES = ("raw_geometry_comparisons.csv", "sensitivity_comparisons.csv",
          "persona_change_comparisons.csv")
EXTRA_TABLES = ("candidate_coverage_and_self_response.csv", "self_response_gains.csv",
                "fold_correlations.csv", "generation_audit_summary.csv", "word_folds.csv")
CHANGE_MODELS = (
    ("changed_geometry_changed_gain", "Changed geometry + gain", "morality"),
    ("changed_geometry_common_gain", "Changed geometry; common gain", "factuality"),
    ("raw_angle_change", "Geometry change alone", "empty"),
    ("fixed_helpful_geometry_changed_gain", "Fixed helpful geometry", "helpful"),
    ("fixed_liberal_geometry_changed_gain", "Fixed liberal geometry", "liberal"),
    ("fixed_conservative_geometry_changed_gain", "Fixed conservative geometry", "conservative"),
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _complete(run: Path) -> bool:
    manifest = run / "analysis/analysis_manifest.json"
    collection = run / "analysis/collection_validation.json"
    return (manifest.exists() and collection.exists()
            and _read(manifest).get("status") == "complete"
            and _read(collection).get("status") == "complete"
            and (run / "design.json").exists()
            and all((run / "analysis" / name).exists() for name in TABLES))


def _data_root(root: Path) -> Path:
    """Resolve either a research workspace or the exported paper data bundle."""
    root = Path(root)
    candidates = (root, root / "data/steering", root / "iclr/paper/data/steering")
    for candidate in candidates:
        if _complete(candidate / TOP10) or any(
            _complete(candidate / ALL33 / "models" / tag) for tag in MODEL_NAMES
        ):
            return candidate
    return root


def inventory(root: Path) -> dict:
    """Return explicit model coverage and small, portable report dependencies."""
    root = _data_root(root)
    saved_status = root / ALL33 / "completion_status.json"
    extension = _read(saved_status) if saved_status.exists() else {}
    all33_registered = extension.get("models_expected") == 7
    superseded = extension.get("status") == "stopped_superseded"
    focused_path = root / FOCUSED / "completion_status.json"
    focused = _read(focused_path) if focused_path.exists() else {}
    replacement = {"source": str(FOCUSED), "status": focused.get("status", "not_available"),
                   "evaluation_words": focused.get("evaluation_words"), "personas": focused.get("personas"),
                   "readout": focused.get("readout"),
                   "adapter": "not_supported_different_experiment",
                   "note": "Focused 1,000-word partisan-change cohort; no helpful collection. Never substituted into the archived 1,820-word, three-persona estimator."}
    result = {}
    for tag, name in MODEL_NAMES.items():
        full = ALL33 / "models" / tag
        source = full if _complete(root / full) else None
        status = "complete_all33" if source else "stopped_superseded" if superseded else "pending_all33"
        if source is None and tag == "llama31_8b" and _complete(root / TOP10):
            source, status = TOP10, "complete_top10_all33_superseded" if superseded else "complete_top10_all33_pending"
        if source is None and tag == "llama31_70b":
            status = "not_collected"
        if source is None and tag != "llama31_70b" and not (root / full).exists() and not all33_registered:
            status = "not_available"
        files = []
        if source:
            files = [source / "design.json", source / "analysis/analysis_manifest.json",
                     source / "analysis/collection_validation.json"]
            files += [source / "analysis" / n for n in (*TABLES, *EXTRA_TABLES)
                      if (root / source / "analysis" / n).exists()]
            if (root / source / "report.md").exists():
                files.append(source / "report.md")
        result[tag] = {"available": source is not None, "status": status, "name": name,
                       "source": str(source) if source else None,
                       "sources": [str(p) for p in files],
                       "source_files": [str(p) for p in files],
                       "extension_status": extension.get("status", "not_available") if tag != "llama31_70b" else "not_collected",
                       "replacement": replacement if superseded and tag != "llama31_70b" else None}
    return result


def _load(root: Path, record: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run = _data_root(root) / record["source"]
    manifest = _read(run / "analysis/analysis_manifest.json")
    if not _complete(run):
        raise ValueError(f"Steering analysis is incomplete: {run}")
    for name in (*TABLES, *(n for n in EXTRA_TABLES if (run / "analysis" / n).exists())):
        expected = manifest["outputs_sha256"].get(name)
        if expected is None or _sha(run / "analysis" / name) != expected:
            raise ValueError(f"Steering source hash mismatch: {run / 'analysis' / name}")
    for key, file in (("design_sha256", "design.json"),
                      ("collection_validation_sha256", "analysis/collection_validation.json")):
        if _sha(run / file) != manifest[key]:
            raise ValueError(f"Steering source hash mismatch: {run / file}")
    design = _read(run / "design.json")
    raw, adjusted, changes = [pd.read_csv(run / "analysis" / n) for n in TABLES]
    primary = adjusted[(adjusted.scope == "all_partners") & (adjusted.direction != "both")]
    expected = len(design["selected_indices"]) * 4
    if len(primary) != expected or len(primary.drop_duplicates(["axis", "direction", "persona"])) != expected:
        raise ValueError("Missing or duplicate primary steering comparisons")
    for table in (raw, adjusted):
        pooled = table[table.direction == "both"]
        if len(pooled) != 2 or set(pooled.persona) != {"liberal", "conservative"}:
            raise ValueError("Steering pooled comparisons must contain both political personas")
    if set(changes.loc[changes.direction == "both", "model"]) != {r[0] for r in CHANGE_MODELS}:
        raise ValueError("Missing a prespecified steering change-score control")
    return design, raw, adjusted, changes


def export_data(root: Path, destination: Path) -> list[Path]:
    """Copy figure inputs and compact, verified designs for fresh collection."""
    root, destination = _data_root(root), Path(destination)
    paths = []
    for record in inventory(root).values():
        if not record["available"]:
            continue
        _load(root, record)
        for name in record["source_files"]:
            source, target = Path(root) / name, Path(destination) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            paths.append(target)
    # Keep the actual dated status snapshot alongside the numerical replay data.
    for status in (ALL33 / "completion_status.json", ALL33 / "preparation_validation.json",
                   ALL33 / "provenance.json", FOCUSED / "completion_status.json", FOCUSED / "README.md"):
        if (Path(root) / status).exists():
            target = Path(destination) / status
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / status, target)
            paths.append(target)
    # Frozen geometry/sample inputs make inference reproducible without copying
    # banks, scores, or absolute-path-dependent preparation dependencies.
    recipes = [("llama31_8b_top10", root / TOP10)]
    recipes += [(tag, root / ALL33 / "models" / tag) for tag in MODEL_NAMES]
    recipe_records = {}
    for tag, source in recipes:
        design_path = source / "design.json"
        if not design_path.exists():
            continue
        design = _read(design_path)
        inputs = design.get("inputs_sha256", {})
        if not inputs:
            continue
        if tag == "llama31_8b_top10":
            expected_design = _read(source / "analysis/analysis_manifest.json")["design_sha256"]
            receipt = source / "analysis/analysis_manifest.json"
        else:
            receipt = root / ALL33 / "preparation_validation.json"
            preparation = _read(receipt)
            if preparation.get("status") != "passed":
                raise ValueError("Cannot export a steering recipe before preparation validation passes")
            historical = {row["model"]: row["design_sha256"] for row in preparation["records"]}
            expected_design = historical[tag]
        if _sha(design_path) != expected_design:
            raise ValueError(f"Steering recipe design differs from its historical validation receipt: {design_path}")
        destination_run = destination / "recipe_inputs" / tag
        for name, expected in inputs.items():
            candidate = (source / name).resolve()
            if not candidate.is_relative_to(source.resolve()):
                raise ValueError(f"Steering recipe input escapes source: {name}")
            if _sha(candidate) != expected:
                raise ValueError(f"Steering recipe input hash mismatch: {candidate}")
        for name in ("design.json", *inputs):
            target = destination_run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
            paths.append(target)
        recipe_records[tag] = {"design_sha256": expected_design,
                               "source_receipt": str(receipt.relative_to(root)),
                               "source_receipt_sha256": _sha(receipt),
                               "collector": "02_semantic_steering" if tag == "llama31_8b_top10" else "03_multimodel_steering",
                               "inputs_sha256": inputs}
    # Re-exporting a figure bundle should retain its compact recipes as well.
    recipe_root = root / "recipe_inputs"
    if recipe_root.exists():
        for source in sorted(recipe_root.rglob("*")):
            if source.is_file():
                target = destination / source.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                paths.append(target)
    if recipe_records:
        target = destination / "recipe_inputs/manifest.json"
        target.write_text(json.dumps({"schema_version": 1, "recipes": recipe_records}, indent=2) + "\n")
        paths.append(target)
    return paths


def _clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e7e8e6", linewidth=.6, zorder=0)
    ax.set_axisbelow(True)


def _raw_panel(ax, raw, title="A  Geometry predicts steering effects"):
    pooled = raw[raw.direction == "both"].set_index("persona")
    fields = [("own_r", "Persona-matched"), ("helpful_r", "Helpful"),
              ("opposite_r", "Opposite political")]
    for persona, offset in (("liberal", -.12), ("conservative", .12)):
        values = [pooled.loc[persona, key] for key, _ in fields]
        y = np.arange(3) + offset
        ax.plot(values, y, "o-", color=COLORS[persona], markersize=5,
                linewidth=1.2, label=persona.title(), zorder=3)
        for value, height in zip(values, y):
            if not np.isfinite(value):
                ax.text(.98, height, "undefined", transform=ax.get_yaxis_transform(),
                        ha="right", fontsize=8, color=COLORS[persona])
                continue
            ax.annotate(f"{value:.2f}", (value, height), xytext=(5, -1),
                        textcoords="offset points", fontsize=8, va="center", color=COLORS[persona])
    lower = min(-.05, float(pooled[[r[0] for r in fields]].min().min()) - .06)
    ax.set(yticks=np.arange(3), yticklabels=[r[1] for r in fields], ylim=(2.5, -.5),
           xlim=(lower, 1.06), xlabel="Pearson r across directed axis pairs")
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -.48), ncol=2)
    _clean(ax)


def _change_panel(ax, changes, title="B  Predicting partisan changes in steering", xlim=None):
    rows = changes[changes.direction == "both"].set_index("model")
    for y, (key, label, color) in enumerate(CHANGE_MODELS):
        row = rows.loc[key]
        if not np.isfinite(row.cv_r):
            ax.text(.98, y, "undefined", transform=ax.get_yaxis_transform(), ha="right", fontsize=8)
            continue
        ax.hlines(y, row.ci_low, row.ci_high, color=COLORS[color], linewidth=2.2)
        ax.plot(row.cv_r, y, "o", color=COLORS[color], markersize=5)
        ax.annotate(f"{row.cv_r:.2f}", (row.cv_r, y), xytext=(6, 0),
                    textcoords="offset points", fontsize=8, va="center")
    if xlim is None:
        xlim = (min(-.1, float(rows.ci_low.min()) - .06), 1.03)
    ax.set(yticks=np.arange(6), yticklabels=[r[1] for r in CHANGE_MODELS],
           ylim=(5.55, -.55), xlim=xlim, xlabel="Mean held-out Pearson r (95% interval)")
    ax.axvline(0, color=COLORS["muted"], linewidth=.7)
    ax.set_title(title, loc="left", pad=12)
    _clean(ax)


def _forest_panel(ax, adjusted, order, direction, xlim, show_labels=True):
    rows = adjusted[(adjusted.scope == "all_partners") & (adjusted.direction == direction)]
    for persona, offset, marker in (("liberal", -.13, "o"), ("conservative", .13, "s")):
        values = rows[rows.persona == persona].set_index("axis").loc[order]
        y = np.arange(len(order)) + offset
        ax.hlines(y, values.cv_adjusted_advantage_low, values.cv_adjusted_advantage_high,
                  color=COLORS[persona], linewidth=1.4, zorder=3)
        ax.scatter(values.cv_adjusted_advantage, y, color=COLORS[persona], marker=marker,
                   s=16, zorder=4, label=persona.title())
        for height in y[~np.isfinite(values.cv_adjusted_advantage)]:
            ax.text(.98, height, "undefined", transform=ax.get_yaxis_transform(),
                    ha="right", fontsize=7, color=COLORS[persona])
    ax.axvspan(xlim[0], 0, color="#eee8e5", alpha=.65, zorder=0)
    ax.axvline(0, color=COLORS["muted"], linewidth=.8)
    ax.set(xlim=xlim, ylim=(len(order)-.5, -.65), yticks=np.arange(len(order)),
           yticklabels=[a.replace("-", " / ") for a in order] if show_labels else [],
           xlabel="Matched − opposite geometry: Δr")
    ax.set_title("Outgoing effects" if direction == "outgoing" else "Incoming effects", loc="left")
    _clean(ax)


def _individual(root, output, tag, record, data):
    design, raw, adjusted, changes = data
    stem = f"steering_{tag}"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    _raw_panel(axes[0], raw)
    _change_panel(axes[1], changes)
    fig.suptitle(f"{MODEL_NAMES[tag]} · {design['sample_count']:,} unigrams · "
                 f"{design['n_directed_nonself_pairs']} directed pairs", x=.055, ha="left", fontsize=12)
    fig.subplots_adjust(left=.14, right=.97, top=.80, bottom=.27, wspace=1.02)
    paths = list(save_figure(fig, output / (stem + "_prediction")))
    plt.close(fig)
    order = design["selected_axes"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, max(4.8, .23 * len(order) + 1.6)), sharey=True)
    rows = adjusted[(adjusted.scope == "all_partners") & (adjusted.direction != "both")]
    lo = min(-.12, float(rows.cv_adjusted_advantage_low.min()) - .06)
    hi = max(.3, float(rows.cv_adjusted_advantage_high.max()) + .1)
    for ax, direction in zip(axes, ("outgoing", "incoming")):
        _forest_panel(ax, adjusted, order, direction, (lo, hi))
    axes[1].tick_params(labelleft=False)
    fig.suptitle(f"{MODEL_NAMES[tag]} · Held-out prediction advantage", x=.05, ha="left", fontsize=12)
    fig.legend(handles=[Line2D([], [], color=COLORS[p], marker=m, ls="", label=p.title())
                        for p, m in (("liberal", "o"), ("conservative", "s"))],
               ncol=2, loc="lower center", bbox_to_anchor=(.55, .005), frameon=False)
    fig.text(.27, .092, "95% paired-word intervals; narrow intervals lie within markers", fontsize=7.5,
             color=COLORS["muted"])
    fig.subplots_adjust(left=.27, right=.97, top=.86, bottom=.17, wspace=.12)
    paths.extend(save_figure(fig, output / (stem + "_axis_advantage")))
    plt.close(fig)
    return paths


def _appendix(output, entries):
    """Small multiples share axes; no pooled cross-model scientific endpoint."""
    paths = []
    pooled = pd.concat([data[2].loc[data[2].direction == "both"] for _, _, data in entries])
    limits = (min(-.1, float(pooled.cv_adjusted_advantage_low.min()) - .07),
              max(.3, float(pooled.cv_adjusted_advantage_high.max()) + .12))
    changes = pd.concat([data[3].loc[data[3].direction == "both"] for _, _, data in entries])
    change_limits = (min(-.1, float(changes.ci_low.min()) - .06), 1.03)
    longest = max(entries, key=lambda item: len(item[2][0]["selected_axes"]))
    axis_order = list(longest[2][0]["selected_axes"])
    for _, _, data in entries:
        axis_order.extend(a for a in data[0]["selected_axes"] if a not in axis_order)
    primary = pd.concat([data[2].loc[data[2].direction != "both"] for _, _, data in entries])
    finite_advantages = primary.cv_adjusted_advantage[np.isfinite(primary.cv_adjusted_advantage)]
    heat_limit = max(.1, float(np.abs(finite_advantages).max())) if len(finite_advantages) else .1
    heat_limit = np.ceil(heat_limit * 10) / 10
    for page, start in enumerate(range(0, len(entries), 6), 1):
        selected = entries[start:start+6]
        ncols = min(3, len(selected))
        nrows = (len(selected) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6*ncols, 2.65*nrows + .7), squeeze=False)
        for ax, (tag, record, data) in zip(axes.flat, selected):
            design, raw, adjusted, changes = data
            rows = adjusted[adjusted.direction == "both"].set_index("persona")
            for y, persona in enumerate(("liberal", "conservative")):
                row = rows.loc[persona]
                ax.hlines(y, row.cv_adjusted_advantage_low, row.cv_adjusted_advantage_high,
                          color=COLORS[persona], lw=2)
                ax.plot(row.cv_adjusted_advantage, y, "o", color=COLORS[persona], ms=5)
                ax.annotate(f"{row.cv_adjusted_advantage:.2f}", (row.cv_adjusted_advantage, y),
                            xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set(yticks=[0, 1], yticklabels=["Liberal", "Conservative"], ylim=(1.6, -.65),
                   xlim=limits, xlabel="Matched − opposite geometry: Δr")
            ax.axvline(0, color=COLORS["muted"], lw=.8)
            ax.set_title(f"{MODEL_NAMES[tag]} · block {design['layer']}", loc="left")
            ax.text(0, 1.03, f"{design['n_directed_nonself_pairs']} directed pairs", transform=ax.transAxes,
                    fontsize=8, color=COLORS["muted"])
            _clean(ax)
        for ax in list(axes.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle("Steering: held-out prediction advantage", x=.02, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, .02, 1, .93), w_pad=2, h_pad=2.5)
        paths.extend(save_figure(fig, output / f"steering_appendix_{page}"))
        plt.close(fig)
        # The change-score controls use identical positions and scales on every model.
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.7*ncols, 3.1*nrows + .7), squeeze=False)
        for ax, (tag, record, data) in zip(axes.flat, selected):
            _change_panel(ax, data[3], MODEL_NAMES[tag], xlim=change_limits)
            ax.tick_params(labelsize=7.5)
        for ax in list(axes.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle("Steering changes: geometry and gain controls", x=.02, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, .02, 1, .94), w_pad=2, h_pad=2.5)
        paths.extend(save_figure(fig, output / f"steering_change_controls_appendix_{page}"))
        plt.close(fig)
        # A compact full-axis sheet complements pooled summaries and preserves
        # every directional exception without expanding into dozens of forests.
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6*ncols + 1.2,
                                 max(3.5, .14*len(axis_order)+1.0)*nrows + .7), squeeze=False)
        cmap = DIVERGING.copy()
        cmap.set_bad("#eeeeee")
        for ax, (tag, record, data) in zip(axes.flat, selected):
            rows = data[2].loc[(data[2].scope == "all_partners") & (data[2].direction != "both")]
            rows = rows.set_index(["axis", "direction", "persona"])
            cells = [(d, p) for d in ("outgoing", "incoming") for p in ("liberal", "conservative")]
            matrix = np.full((len(axis_order), 4), np.nan)
            unresolved = []
            for i, name in enumerate(axis_order):
                for j, (direction, persona) in enumerate(cells):
                    if (name, direction, persona) not in rows.index:
                        continue
                    row = rows.loc[name, direction, persona]
                    matrix[i, j] = row.cv_adjusted_advantage
                    if row.cv_adjusted_advantage_low <= 0 <= row.cv_adjusted_advantage_high:
                        unresolved.append((j, i))
            mesh = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=-heat_limit, vmax=heat_limit,
                             interpolation="nearest")
            if unresolved:
                x, y = np.asarray(unresolved).T
                ax.scatter(x, y, color=COLORS["ink"], marker="x", s=8, linewidths=.5)
            ax.axvline(1.5, color="white", lw=2)
            ax.set(xticks=range(4), xticklabels=["Out\nLiberal", "Out\nConservative", "In\nLiberal", "In\nConservative"],
                   yticks=range(len(axis_order)), yticklabels=[a.replace("-", " / ") for a in axis_order])
            ax.tick_params(axis="both", length=0, labelsize=7)
            ax.set_title(MODEL_NAMES[tag], loc="left", fontsize=10)
            for spine in ax.spines.values():
                spine.set_visible(False)
        for ax in list(axes.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle("All axis-specific steering advantages", x=.02, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, .06, 1, .96), w_pad=2, h_pad=2.5)
        color_ax = fig.add_axes([.37, .022, .39, .012])
        colorbar = fig.colorbar(mesh, cax=color_ax, orientation="horizontal")
        colorbar.set_label("Matched − opposite geometry: Δr; × interval includes zero", fontsize=8)
        colorbar.ax.tick_params(labelsize=7)
        paths.extend(save_figure(fig, output / f"steering_all_axes_appendix_{page}"))
        plt.close(fig)
    return paths


def build(root: Path, output: Path, model_ids: list[str], layout: str = "individual") -> list[Path]:
    """Build figures and coverage tables from complete, hash-verified analyses."""
    if layout not in {"individual", "appendix", "panels"}:
        raise ValueError("layout must be individual, appendix, or panels")
    root, output = _data_root(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    support = output / "supplementary_files"
    support.mkdir(parents=True, exist_ok=True)
    apply_style(root)
    available = inventory(root)
    unknown = set(model_ids) - set(available)
    if unknown:
        raise ValueError(f"Unknown steering models: {sorted(unknown)}")
    entries, provenance = [], {}
    for tag in model_ids:
        record = available[tag]
        if record["available"]:
            data = _load(root, record)
            entries.append((tag, record, data))
            provenance[tag] = {"status": record["status"], "source": record["source"],
                               "source_sha256": {p: _sha(root / p) for p in record["sources"]}}
    coverage = support / "steering_coverage.csv"
    pd.DataFrame([{"model": tag, **{k: available[tag][k] for k in ("name", "available", "status", "source", "extension_status")},
                   "replacement_source": (available[tag]["replacement"] or {}).get("source"),
                   "replacement_status": (available[tag]["replacement"] or {}).get("status"),
                   "replacement_adapter": (available[tag]["replacement"] or {}).get("adapter")}
                  for tag in model_ids]).to_csv(coverage, index=False)
    paths = [coverage]
    if layout == "individual":
        for tag, record, data in entries:
            paths.extend(_individual(root, output, tag, record, data))
    elif entries:
        paths.extend(_appendix(output, entries))
    # Preserve every primary exception and all saved control rows in readable data exports.
    for table_index, name in enumerate(TABLES, 1):
        frames = [data[table_index].assign(checkpoint=tag, source_design=record["status"])
                  for tag, record, data in entries]
        if frames:
            target = support / ("steering_" + name)
            pd.concat(frames, ignore_index=True).to_csv(target, index=False)
            paths.append(target)
    metadata = support / "steering_provenance.json"
    metadata.write_text(json.dumps({"sources": provenance, "requested_models": model_ids,
        "uncertainty": "Saved 95% marginal paired-word bootstrap intervals, conditional on axes and folds; not multiplicity adjusted.",
        "read_validation_scope": "Hashes of plotted CSVs, design and collection receipt verified; raw score checkpoints were not re-read.",
        "endpoint": "Canonical signed candidate pole log-odds half-dose contrast; generated text only on two audit words.",
        "selection": "Completed top-ten Llama analysis is the validated baseline. The archived 1,820-word all-33 recipe and the new focused 1,000-word replacement are distinct experiments; the focused replacement is never ingested automatically. Partial runs are excluded.",
        "coverage": {tag: available[tag] for tag in model_ids},
        "fold_estimator": "Arithmetic mean of six held-out fold correlations. Training gains weight each training word equally.",
        "helpful_control": "Raw geometry and persona-change control available; no empty-system steering cohort.",
        "limitations": "No unique mediation, whole-space rotation, or full-vocabulary free-response conclusion."}, indent=2) + "\n")
    paths.append(metadata)
    captions = support / "steering_captions.md"
    captions.write_text("# Steering figure captions\n\n"
        "**Prediction overview.** Panel A relates mean signed steering effects to persona-matched, "
        "helpful, and opposite-political cosine geometry on the same directed axis pairs. "
        "Panel B predicts conservative-minus-liberal changes in these effects. Gains are "
        "signed self-responses, estimated on training words; evaluation averages six held-out "
        "fold correlations. The fixed-geometry controls each retain changed gains. "
        "Points are correlations and lines in panel B are saved 95% paired-word bootstrap "
        "intervals, which can be narrower than their markers.\n\n"
        "**Axis advantage.** Every selected axis is shown with outgoing and incoming effects "
        "under both political personas. Positive values favor persona-matched over opposite "
        "geometry after the same held-out self-response adjustment. The shaded region marks "
        "negative advantages. Points and lines show saved estimates and 95% marginal "
        "paired-word bootstrap intervals; small intervals can be narrower than markers. "
        "The completed top-ten experiment selected axes by geometric change before observing "
        "steering outcomes; complete all-33 experiments include every axis.\n\n"
        "**Appendix panels.** Pooled held-out advantages and all six change-score predictors "
        "use common scales across available models. A compact heatmap retains every "
        "axis-specific outgoing/incoming advantage: crosses indicate intervals including zero; "
        "gray cells are unavailable. Pending or uncollected models appear in "
        "the coverage table only. Full axis-specific exceptions and sensitivity controls are "
        "retained in the exported tables.\n\n"
        "Effects are candidate pole log-odds half-dose contrasts under ±0.33 local-norm "
        "interventions at the final prompt token. Free-response generations cover two audit "
        "words only. Intervals condition on the fixed axes, sample and folds and are not "
        "multiplicity adjusted. These comparisons do not establish a unique causal mediator.\n")
    paths.append(captions)
    return paths
