"""Export finalized research caches to the portable probe tensor contract.

Arrays are streamed into an uncompressed NPZ one layer at a time. Exact item
IDs, grouped splits, personas and prompt text travel in an adjacent JSONL file.
This command neither fits a probe nor changes any historical cache or fit.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

from .probe_methods import _sha

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PERSONAS = ("neutral", "conservative", "liberal")
POSITIONS = ("template_last", "user_last", "user_mean", "user_asst_mean")
WORD_LAYERS = [5, 9, 13, 17, 21, 25, 29]


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cache_plan(root, task, position, cohort="ordinary", persona="neutral", held_out=False):
    """Resolve original cache rows by recorded identities, not assumed ordering."""
    root = Path(root)
    if task not in {"truth", "morality"} or position not in POSITIONS or persona not in PERSONAS:
        raise ValueError("Unsupported task, position or persona")
    if cohort not in {"ordinary", "contested"}:
        raise ValueError(cohort)
    word = root / "outputs/semantic_anchor_probes_20260922"
    transfer = root / "outputs/semantic_anchor_political_20260923"
    source_items = word / "inputs" / f"{task}_ordinary.jsonl" if cohort == "ordinary" else transfer / "inputs" / f"{task}_contested.jsonl"
    items = _records(source_items)
    selection = [i for i, row in enumerate(items) if cohort == "contested" or not (held_out or persona != "neutral") or row["split"] == "test"]
    selected = [{**items[i], "persona": persona} for i in selection]
    if task == "morality":
        source = root / "outputs/morality_probe_repaired_20260922/period_restored"
        cache_cohort = "repaired" if cohort == "ordinary" else "contested"
        prompts_path = source / "inputs" / f"prompts_{cache_cohort}.jsonl"
        prompts = _records(prompts_path)
        lookup = {(row["row"], row["persona"], row["kind"]): i for i, row in enumerate(prompts)}
        kind = "ordinary" if cohort == "ordinary" else "statement"
        cache_rows = [lookup[(items[i]["row"], persona, kind)] for i in selection]
        for item, index in zip(selected, cache_rows):
            if item["statement"] != prompts[index]["text"]:
                raise ValueError("Exact morality prompt mismatch, including punctuation")
        matrix = source / "activations" / cache_cohort / f"{position}.npy"
        receipt = source / "activations" / cache_cohort / "manifest.json"
        metadata = json.loads(receipt.read_text())
        if metadata["status"] != "complete":
            raise ValueError("Morality cache is incomplete")
        layers = list(range(metadata["shape"][0]))
        format_name = "npy"
        identities = [source_items, prompts_path, receipt]
    else:
        name = "merged_truth_multipos" if cohort == "ordinary" else "contested_truth_multipos"
        folder = root / "outputs/8b/activations" / name / "statement" / persona / position
        matrix, receipt = folder / "activations.pt", folder / "metadata.json"
        metadata = json.loads(receipt.read_text())
        if metadata["model"] != MODEL or metadata["position"] != position or metadata["persona"] != persona:
            raise ValueError("Truth cache identity mismatch")
        cache_rows = [items[i]["cache_row"] if cohort == "ordinary" else items[i]["row"] for i in selection]
        layers = None  # Saved tensor keys supply the hidden-state indices.
        format_name = "torch"
        identities = [source_items, receipt]
        if cohort == "ordinary":
            original_path = word / "inputs/truth_source.csv"
            with original_path.open() as handle:
                original = list(csv.DictReader(handle))
            for item, index in zip(selected, cache_rows):
                text = original[index]["statement"].strip()
                # Exact historical declarative transform, including quote-final periods.
                if text and text[0].islower() and not (len(text) >= 2 and text[1].isupper()):
                    text = text[0].upper() + text[1:]
                if not text.endswith((".", "?", "!")):
                    text += "."
                if text != item["statement"] or int(original[index]["label"]) != item["label"]:
                    raise ValueError("Truth cache row does not match the recorded statement/label")
            identities.append(original_path)
    return {"matrix": matrix, "receipt": receipt, "items": selected, "cache_rows": cache_rows,
            "ordinary_rows": selection, "layers": layers, "format": format_name,
            "identity_files": identities, "task": task, "position": position, "cohort": cohort, "persona": persona}


def _write_array(archive, name, array):
    with archive.open(name + ".npy", "w", force_zip64=True) as handle:
        np.lib.format.write_array(handle, np.asarray(array), allow_pickle=False)


def pack_extraction(states, output, position, method="raw", persona="neutral", basis=None, encoded=None, anchor=None, construction="bipolar"):
    """Package this release's extracted states without manual label assembly."""
    from scipy import sparse

    states, output = Path(states), Path(output)
    if output.exists() or output.with_suffix(".items.jsonl").exists():
        raise FileExistsError(output)
    metadata_path = states / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["status"] != "complete":
        raise ValueError("Extraction is incomplete")
    records_path = states / "records.jsonl"
    if _sha(records_path) != metadata["files"]["records.jsonl"]:
        raise ValueError("Extracted prompt records changed")
    records = _records(records_path)
    selected = [i for i, row in enumerate(records) if row.get("persona", "neutral") == persona]
    if not selected:
        raise ValueError("No records for the requested persona")
    items = [{key: value for key, value in records[i].items() if key not in {"token_ids", "positions"}} for i in selected]
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        if method == "sae":
            if encoded is None:
                raise ValueError("SAE packing requires --encoded from encode-sae")
            receipt = json.loads(Path(encoded).with_suffix(".json").read_text())
            if receipt["input_metadata_sha256"] != _sha(metadata_path) or receipt["output_sha256"] != _sha(encoded):
                raise ValueError("SAE encoding does not match these extraction records")
            if receipt["input_sha256"] != metadata["files"][f"{position}.npy"]:
                raise ValueError("SAE encoding belongs to a different pooling position")
            matrix = sparse.load_npz(encoded)
            if matrix.shape[0] != len(records):
                raise ValueError("SAE encoding row count differs from extraction records")
            matrix = matrix[selected].tocsr()
            for name, value in (("x_data", matrix.data), ("x_indices", matrix.indices), ("x_indptr", matrix.indptr), ("x_shape", matrix.shape)):
                _write_array(archive, name, value)
        else:
            state_path = states / f"{position}.npy"
            if _sha(state_path) != metadata["files"][state_path.name]:
                raise ValueError("Extracted state array differs from its hash receipt")
            matrix = np.load(state_path, mmap_mode="r")
            layers = metadata["hidden_indices"]
            if list(matrix.shape) != metadata["shape"] or matrix.shape[:2] != (len(layers), len(records)):
                raise ValueError("Extracted state dimensions differ from metadata/records")
            selected_layers = layers
            if method == "word":
                if basis is None:
                    raise ValueError("Word packing requires --basis from the neutral feature bank")
                bank = np.load(basis, allow_pickle=False)
                if "model" not in bank or str(bank["model"]) != metadata["model"]:
                    raise ValueError("Word basis and statement extraction model identities differ")
                if "anchor" in bank and str(bank["anchor"]) != anchor:
                    raise ValueError("Word basis anchor differs from requested panel")
                directions = bank["basis"] if "basis" in bank else bank[anchor + "__" + construction]
                selected_layers = bank["layers"].tolist() if "layers" in bank else WORD_LAYERS
                if "construction" in bank and str(bank["construction"]) != construction:
                    raise ValueError("Basis construction differs from requested construction")
                _write_array(archive, "basis", directions)
                _write_array(archive, "construction", construction)
            for layer in selected_layers:
                _write_array(archive, f"x_layer_{layer}", matrix[layers.index(layer), selected])
            _write_array(archive, "layers", selected_layers)
            _write_array(archive, "x_layer_keys", [f"x_layer_{layer}" for layer in selected_layers])
        for key, source_key in (("ids", "id"), ("personas", "persona")):
            _write_array(archive, key, [str(row[source_key]) for row in items])
        if all("category" in row for row in items):
            _write_array(archive, "categories", [row["category"] for row in items])
        _write_array(archive, "position", position)
        _write_array(archive, "model", metadata["model"])
        if all("split" in row and "label" in row and "group" in row for row in items):
            for key, source_key in (("labels", "label"), ("split", "split"), ("groups", "group")):
                _write_array(archive, key, [row[source_key] for row in items])
        elif all("sign" in row for row in items):
            _write_array(archive, "expected_sign", [row["sign"] for row in items])
    output.with_suffix(".items.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))
    receipt = {"source_metadata_sha256": _sha(metadata_path), "source_records_sha256": _sha(records_path),
               "position": position, "method": method, "persona": persona, "rows": len(items),
               "output_sha256": _sha(output), "basis_sha256": _sha(basis) if basis else None}
    output.with_suffix(".provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def export_word_basis(bank_path, anchors_path, output, anchor, construction="bipolar"):
    """Build finalized word directions from an extracted neutral word bank."""
    import h5py
    from .probe_methods import word_basis

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    anchors = json.loads(Path(anchors_path).read_text())
    group = anchors["groups"][anchor]
    bank_path = Path(bank_path)
    metadata_path = bank_path.with_name(bank_path.name.replace("features", "metadata")).with_suffix(".json")
    if not metadata_path.exists():
        raise ValueError("Neutral bank extraction metadata is required beside features_lt.h5")
    bank_metadata = json.loads(metadata_path.read_text())
    if "system_prompt" not in bank_metadata or bank_metadata["system_prompt"] is not None:
        raise ValueError("Word probes require the recorded no-system neutral bank")
    with h5py.File(bank_path, "r") as bank:
        layers = bank["__layer_indices__"][:].astype(int) + 1
        def vectors(words):
            return np.stack([np.asarray(bank[word.replace("/", "_")], dtype=np.float64) for word in words], axis=1)
        negative, positive = vectors(group["negative"]), vectors(group["positive"])
        background = None
        if construction == "background":
            background = np.zeros(negative.shape[::2])
            for word in anchors["background_terms"]:
                background += np.asarray(bank[word.replace("/", "_")], dtype=np.float64)
            background /= len(anchors["background_terms"])
        basis = word_basis(negative, positive, background, construction)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        np.savez(handle, basis=basis, layers=layers, construction=construction, anchor=anchor, model=bank_metadata["model"])
    receipt = {"bank_sha256": _sha(bank_path), "bank_metadata_sha256": _sha(metadata_path),
               "model": bank_metadata.get("model"), "anchors_sha256": _sha(anchors_path), "output_sha256": _sha(output),
               "anchor": anchor, "construction": construction, "hidden_indices": layers.tolist()}
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def frozen_classifier(root, task, position, method, anchor=None, construction="bipolar", fit="nonnegative", dictionary="andyrdt", classifier="panel"):
    """Translate one immutable existing fit into the portable scoring schema."""
    root = Path(root)
    if method == "word":
        source = root / "outputs/semantic_anchor_probes_20260922/fits" / f"{task}_{position}.json"
        anchor = anchor or ("factuality" if task == "truth" else "morality")
        candidates = [row for row in json.loads(source.read_text())["classifiers"]
                      if row["anchor_set"] == anchor and row["construction"] == construction and row["fit"] == fit]
        if len(candidates) != 1:
            raise ValueError("Word classifier identity is not unique")
        result = dict(candidates[0])
        result["coordinate_weights"], result["weights"] = result["weights"], result["raw_weights"]
    elif method == "raw":
        if task == "truth":
            import torch
            folder = root / "outputs/8b/probes/wikipedia_truth_article_holdout" / ("statement_" + position)
            files = list(folder.glob("probe_layer_*.pt"))
            if len(files) != 1:
                raise ValueError("Raw truth classifier identity is not unique")
            source = files[0]
            spec = torch.load(source, map_location="cpu", weights_only=True)
            result = {"weights": spec["w"].numpy().tolist(), "intercept": float(spec["b"]), "layer": int(spec["layer"])}
        else:
            source = root / "outputs/morality_probe_repaired_20260922/raw" / position / "classifiers.json"
            candidates = [row for row in json.loads(source.read_text())["classifiers"] if row["family"] == "raw" and row["training_corpus"] == "repaired" and row["training_subset"] == "all"]
            if len(candidates) != 1:
                raise ValueError("Raw morality classifier identity is not unique")
            result = {**candidates[0], "weights": candidates[0]["w"], "intercept": candidates[0]["b"]}
    elif method == "sae":
        if task == "truth":
            source = root / "outputs/sae_probe_supplement_20260916" / dictionary / "classifiers.json"
            result = dict(json.loads(source.read_text())["classifiers"][f"{task}_{position}"][classifier])
        else:
            source = root / "outputs/morality_probe_repaired_20260922/sae" / dictionary / "classifiers.json"
            candidates = [row for row in json.loads(source.read_text())["specs"] if row["training_corpus"] == "repaired" and row["training_subset"] == "all" and row["position"] == position and row["classifier"] == classifier]
            if len(candidates) != 1:
                raise ValueError("SAE morality classifier identity is not unique")
            result = dict(candidates[0])
        result["layer"] = 20
    else:
        raise ValueError(method)
    result.update(status="frozen", method=method, source=str(source.relative_to(root)), source_sha256=_sha(source),
                  model=MODEL, position=position, task=task, imported_without_refitting=True,
                  auc_input="probability" if method == "raw" and task == "truth" else "logit")
    return result


def export_cache(root, output, task, position, method="word", cohort="ordinary", persona="neutral", held_out=False,
                 anchor=None, construction="bipolar", dictionary="andyrdt", hash_activations=False):
    output, root = Path(output), Path(root)
    sidecars = [output.with_suffix(suffix) for suffix in (".items.jsonl", ".provenance.json")]
    if any(path.exists() for path in [output, *sidecars]):
        raise FileExistsError("Cache export requires fresh output and sidecar paths")
    if method in {"word", "sae"} and position not in POSITIONS[:2]:
        raise ValueError("The finalized word/SAE protocol has header and statement-end positions only")
    if method == "sae" and (cohort != "ordinary" or persona != "neutral"):
        raise ValueError("Only ordinary neutral full SAE encodings were saved. For new persona encodings use probe_extract encode-sae, then frozen scoring.")
    plan = cache_plan(root, task, position, cohort, persona, held_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    identities = list(plan["identity_files"])
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        if method == "sae":
            from scipy import sparse
            source = root / (f"outputs/sae_probe_supplement_20260916/{dictionary}/truth_{position}_neutral.npz" if task == "truth" else f"outputs/morality_probe_repaired_20260922/sae/{dictionary}/repaired_{position}.npz")
            matrix = sparse.load_npz(source)[plan["ordinary_rows"]].tocsr()
            for name, value in (("x_data", matrix.data), ("x_indices", matrix.indices), ("x_indptr", matrix.indptr), ("x_shape", matrix.shape)):
                _write_array(archive, name, value)
            identities.append(source)
        else:
            if plan["format"] == "npy":
                source = np.load(plan["matrix"], mmap_mode="r")
                layer_keys = {int(layer): int(layer) for layer in plan["layers"]}
            else:
                import torch
                source = torch.load(plan["matrix"], map_location="cpu", weights_only=True, mmap=True)
                layer_keys = {int(key): key for key in source}
            layers = WORD_LAYERS if method == "word" else sorted(layer_keys)
            for layer in layers:
                values = source[layer_keys[layer]][plan["cache_rows"]]
                if plan["format"] == "torch":
                    values = values.float().numpy()
                _write_array(archive, f"x_layer_{layer}", values)
            _write_array(archive, "x_layer_keys", [f"x_layer_{layer}" for layer in layers])
            _write_array(archive, "layers", layers)
            if method == "word":
                anchor = anchor or ("factuality" if task == "truth" else "morality")
                basis_source = root / "outputs/semantic_anchor_probes_20260922/basis.npz"
                _write_array(archive, "basis", np.load(basis_source)[anchor + "__" + construction])
                _write_array(archive, "construction", construction)
                identities.append(basis_source)
        if cohort == "ordinary":
            for key, source_key in (("labels", "label"), ("split", "split"), ("groups", "group")):
                _write_array(archive, key, [row[source_key] for row in plan["items"]])
        _write_array(archive, "ids", [str(row.get("id", row["row"])) for row in plan["items"]])
        _write_array(archive, "personas", [persona] * len(plan["items"]))
        _write_array(archive, "position", position)
        _write_array(archive, "model", MODEL)
        _write_array(archive, "categories", [row["category"] for row in plan["items"]])
        if cohort == "contested":
            _write_array(archive, "expected_sign", [row["sign"] for row in plan["items"]])
    sidecars[0].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in plan["items"]))
    stat = plan["matrix"].stat()
    provenance = {"model": MODEL, "task": task, "position": position, "cohort": cohort, "persona": persona, "method": method,
                  "anchor": anchor, "construction": construction if method == "word" else None,
                  "rows": len(plan["items"]), "input_identity_sha256": {str(path.relative_to(root)): _sha(path) for path in identities},
                  "activation_source": str(plan["matrix"].relative_to(root)), "activation_size": stat.st_size, "activation_mtime_ns": stat.st_mtime_ns,
                  "activation_sha256": _sha(plan["matrix"]) if hash_activations else None,
                  "full_activation_hash_recomputed": hash_activations, "output_sha256": _sha(output), "items_sha256": _sha(sidecars[0])}
    sidecars[1].write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export", "frozen-fit", "inspect", "pack", "basis"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task", choices=["truth", "morality"], default="truth")
    parser.add_argument("--position", choices=POSITIONS, default="template_last")
    parser.add_argument("--method", choices=["raw", "word", "sae"], default="word")
    parser.add_argument("--cohort", choices=["ordinary", "contested"], default="ordinary")
    parser.add_argument("--persona", choices=PERSONAS, default="neutral")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--anchor")
    parser.add_argument("--construction", choices=["bipolar", "background", "uncentered"], default="bipolar")
    parser.add_argument("--fit", choices=["nonnegative", "unrestricted", "centroid"], default="nonnegative")
    parser.add_argument("--dictionary", choices=["andyrdt", "goodfire"], default="andyrdt")
    parser.add_argument("--classifier", choices=["panel", "single"], default="panel")
    parser.add_argument("--hash-activations", action="store_true")
    parser.add_argument("--states", type=Path)
    parser.add_argument("--basis", type=Path)
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--anchors", type=Path, default=Path(__file__).resolve().parents[1] / "data/probes/anchors.json")
    args = parser.parse_args(argv)
    if args.command == "inspect":
        plan = cache_plan(args.root, args.task, args.position, args.cohort, args.persona, args.held_out)
        print(json.dumps({key: value for key, value in plan.items() if key not in {"items", "cache_rows", "ordinary_rows"}}, default=str, indent=2))
        print(f"Rows: {len(plan['items'])}")
    elif args.output is None:
        parser.error("--output is required for export and frozen-fit")
    elif args.command == "pack":
        if args.states is None:
            parser.error("pack requires --states")
        anchor = args.anchor or ("factuality" if args.task == "truth" else "morality")
        pack_extraction(args.states, args.output, args.position, args.method, args.persona, args.basis, args.encoded, anchor, args.construction)
    elif args.command == "basis":
        if args.bank is None:
            parser.error("basis requires --bank")
        anchor = args.anchor or ("factuality" if args.task == "truth" else "morality")
        export_word_basis(args.bank, args.anchors, args.output, anchor, args.construction)
    elif args.command == "frozen-fit":
        if args.output.exists():
            raise FileExistsError(args.output)
        result = frozen_classifier(args.root, args.task, args.position, args.method, args.anchor, args.construction, args.fit, args.dictionary, args.classifier)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        result = export_cache(args.root, args.output, args.task, args.position, args.method, args.cohort, args.persona,
                              args.held_out, args.anchor, args.construction, args.dictionary, args.hash_activations)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
