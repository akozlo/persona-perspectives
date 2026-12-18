"""Small, validated geometry tables from the fixed semantic-axis experiment.

This module performs CPU analysis only. It never extracts model activations.
Run ``python -m persona_paper.geometry_data --help`` for the explicit rebuild.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
COMMON=set(json.loads((Path(__file__).parent/"common_words.json").read_text()))

PERSONAS = ("baseline", "helpful", "liberal", "conservative")
REFERENCE_LAYERS = (4, 8, 12, 16, 20, 24, 28)
MODEL_LABELS = {
    "llama31_8b": "Llama 3.1 8B", "llama31_70b": "Llama 3.1 70B",
    "ministral3_8b": "Ministral 3 8B", "ministral3_14b": "Ministral 3 14B",
    "qwen3_8b": "Qwen3 8B", "qwen3_32b": "Qwen3 32B",
    "gemma3_4b": "Gemma 3 4B", "gemma3_27b": "Gemma 3 27B",
}
MODEL_DEPTHS = dict(zip(MODEL_LABELS, (32, 80, 34, 40, 36, 64, 34, 62)))
MODEL_CHECKPOINTS = {
    "llama31_8b":"meta-llama/Llama-3.1-8B-Instruct",
    "llama31_70b":"meta-llama/Llama-3.1-70B-Instruct",
    "ministral3_8b":"mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "ministral3_14b":"mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "qwen3_8b":"Qwen/Qwen3-8B", "qwen3_32b":"Qwen/Qwen3-32B",
    "gemma3_4b":"google/gemma-3-4b-it", "gemma3_27b":"google/gemma-3-27b-it",
}
# These are the fixed study definitions, shared with portable 01_semantic_axes.
INPUT_HASHES = {
    "axes.json":"c7fc53ce509ae328df3914499ddc6865fec444d6392f5cce798b431647a53987",
    "terms.json":"ed79cc56f4403db2946aca72705fccad7c36eaded7ae57b540d4db20246bec9b",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cosine_matrix(axes):
    """Float64 cosine of canonical axes; axes are constructed in float32."""
    axes = np.asarray(axes, dtype=np.float64)
    norms = np.linalg.norm(axes, axis=-1, keepdims=True)
    if not np.isfinite(axes).all() or np.any(norms == 0):
        raise ValueError("Axis vectors must be finite and nonzero")
    units = axes / norms
    return units @ np.swapaxes(units, -1, -2)


def construct_axes(vectors, definitions):
    """Preserve float32 raw pair averaging before frozen sign/normalization."""
    raw = np.stack([np.mean(np.stack([vectors[p]-vectors[n] for p,n in a["pairs"]]),axis=0)
                    for a in definitions], axis=1).astype(np.float32)
    signs = np.asarray([a["sign"] for a in definitions], np.float32)[None,:,None]
    canonical = raw * signs
    cosine_matrix(canonical)  # Reject zero or nonfinite directions before use.
    return raw, canonical


def projection_correlations(scores):
    """Pearson across unigram rows; zero-variance coordinates fail explicitly."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite unigram score rows")
    centered = values - values.mean(axis=0)
    products = centered.T @ centered
    norms = np.sqrt(np.diag(products))
    if np.any(norms <= 0):
        raise ValueError("A projection coordinate has zero variance")
    return products / np.outer(norms, norms)


def eligible_terms(terms, definitions):
    anchors = {word for axis in definitions for pair in axis["pairs"] for word in pair}
    return [r for r in terms if r["term"] in COMMON and r["term"] not in anchors and not r["is_stop"] and not r["is_bigram"]]


def validate_arrays(data):
    names, personas, layers = list(data["names"]), list(data["personas"]), list(data["layers"])
    if len(names) != 33 or len(set(names)) != 33 or personas != list(PERSONAS):
        raise ValueError("Expected the canonical 33 axes and all four personas")
    if len(layers) != 7 or len(set(layers)) != 7:
        raise ValueError("Expected seven distinct saved blocks")
    if list(data["reference_layers"]) != list(REFERENCE_LAYERS):
        raise ValueError("Invalid proportional-depth reference mapping")
    for key in ("axis_cosine", "projection_r"):
        matrix = data[key]
        if matrix.shape != (4, 7, 33, 33) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {key} matrix shape or values")
        np.testing.assert_allclose(matrix, np.swapaxes(matrix, -1, -2), atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.diagonal(matrix, axis1=-2, axis2=-1), 1, atol=1e-12, rtol=0)
        if np.max(np.abs(matrix)) > 1 + 1e-12:
            raise ValueError(f"Out-of-range {key}")
    if int(data["n_terms"]) != 9493:
        raise ValueError("Unigram universe must contain exactly 9,493 eligible terms")


def _save(destination, model_id, arrays, receipt):
    validate_arrays(arrays)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{model_id}.npz"
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    receipt.update(status="complete", model_id=model_id, label=MODEL_LABELS[model_id],
                   analysis_code_sha256=sha256(__file__),
                   data_sha256=sha256(path), personas=list(PERSONAS), n_axes=33,
                   n_terms=9493, reference_layers=list(REFERENCE_LAYERS),
                   layers=list(map(int, arrays["layers"])), pooling="lt",
                   axis_estimator="mean of 10 raw pair differences; frozen canonical signs; float64 cosine",
                   projection_estimator="historical float32 dot-then-divide cosine; float64 Pearson across 9,493 non-stop non-anchor unigrams",
                   interpretation="Descriptive relations. Both term and axis vectors vary by persona; no isolated attribution to axis movement.")
    write_json(destination / f"{model_id}.json", receipt)
    return path


def from_analysis(source, destination, model_id, source_root=None):
    """Import a completed portable 01_semantic_axes run, with hash verification."""
    if model_id not in MODEL_LABELS:
        raise ValueError(f"Unknown or excluded model: {model_id}")
    source = Path(source).resolve()
    source_root = Path(source_root).resolve() if source_root else source
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if any(manifest.get("inputs_sha256",{}).get(name)!=digest for name,digest in INPUT_HASHES.items()):
        raise ValueError("Analysis does not use the frozen paper axis signs, anchors and term catalogue")
    if manifest["config"]["model"] != MODEL_CHECKPOINTS[model_id]:
        raise ValueError("Selected model ID differs from the completed analysis checkpoint")
    expected_layers=[int(np.floor(ref*MODEL_DEPTHS[model_id]/32+.5)) for ref in REFERENCE_LAYERS]
    if manifest["layers"] != expected_layers:
        raise ValueError("The paper import requires all seven fixed proportional-depth blocks")
    if manifest["status"] != "complete" or manifest["include_bigrams"] or manifest["include_stops"]:
        raise ValueError("Saved focal analysis is not the completed unigram specification")
    files = [source / "projection_correlations.csv"] + [source / f"axes/lt/{p}/vectors.npz" for p in PERSONAS]
    hashes = {}
    for path in files:
        digest = sha256(path)
        expected = manifest["outputs_sha256"][str(path.relative_to(source))]
        if digest != expected:
            raise ValueError(f"Saved focal artifact hash mismatch: {path}")
        hashes[str(path.relative_to(source_root))] = digest
    names, layers, cosines = None, None, []
    for persona in PERSONAS:
        with np.load(source / f"axes/lt/{persona}/vectors.npz", allow_pickle=False) as vectors:
            if names is None:
                names, layers = vectors["names"], vectors["layers"]
            np.testing.assert_array_equal(vectors["names"], names)
            np.testing.assert_array_equal(vectors["layers"], layers)
            cosines.append(cosine_matrix(vectors["canonical"]))
    correlations = np.broadcast_to(np.eye(33), (4, 7, 33, 33)).copy()
    seen = set()
    ni, li = {n:i for i,n in enumerate(names)}, {int(l):i for i,l in enumerate(layers)}
    with (source / "projection_correlations.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["pooling"] != "lt":
                continue
            p, l, a, b = PERSONAS.index(row["persona"]), li[int(row["layer"])], ni[row["axis_a"]], ni[row["axis_b"]]
            key = (p,l,min(a,b),max(a,b))
            if key in seen or a == b or int(row["n_terms"]) != 9493:
                raise ValueError("Duplicate pair or unexpected unigram coverage")
            seen.add(key)
            correlations[p,l,a,b] = correlations[p,l,b,a] = float(row["pearson_r"])
    if len(seen) != 4 * 7 * 528:
        raise ValueError("Incomplete focal correlation coverage")
    arrays = dict(axis_cosine=np.stack(cosines), projection_r=correlations,
                  names=names, layers=layers, personas=np.asarray(PERSONAS),
                  reference_layers=np.asarray(REFERENCE_LAYERS), n_terms=np.asarray(9493))
    return _save(destination, model_id, arrays, dict(
        source="validated saved canonical vectors and unigram correlation table",
        sources_sha256={**hashes, str(manifest_path.relative_to(source_root)):sha256(manifest_path)},
        validation={"source_hashes":len(hashes), "unique_projection_pairs":len(seen)},
        model_depth=MODEL_DEPTHS[model_id], model_revision=manifest["config"].get("model_revision"),
        qualification="Saved activations are preserved. Legacy 8B banks do not pin revision or compute dtype; extraction sites mix carrier templates. Tiny changes from old float32-normalized axis exports are expected."))


def bank_location(root, model_id):
    if model_id == "llama31_8b":
        return root / "feature_bank/output/llama-3.1-8b", root / "iclr/01_semantic_axes/configs/llama31_8b.json"
    if model_id == "llama31_70b":
        base = root / "outputs/feature_bank_llama31_70b_instruct_20260922"
        return base / "banks", base / "inputs/semantic_axes/configs/llama31_70b_instruct.json"
    base = root / "outputs/feature_bank_models_20260922"
    return base / "models" / model_id / "banks", base / "configs" / f"{model_id}.json"


def _from_banks(root, destination, model_id):
    import h5py
    banks, config_path = bank_location(root, model_id)
    config = json.loads(config_path.read_text())
    axes_path = root / "iclr/01_semantic_axes/inputs/axes.json"
    terms_path = root / "iclr/01_semantic_axes/inputs/terms.json"
    for path in (axes_path,terms_path):
        if sha256(path)!=INPUT_HASHES[path.name]:
            raise ValueError(f"Fixed scientific input changed: {path.name}")
    definitions = json.loads(axes_path.read_text())["axes"]
    terms = json.loads(terms_path.read_text())
    if len(definitions) != 33 or any(len(a["pairs"]) != 10 for a in definitions):
        raise ValueError("Expected unchanged 33 axes / 10 pairs")
    objects = eligible_terms(terms, definitions)
    if len(objects) != 9493:
        raise ValueError("Unexpected eligible unigram count")
    names, layers = [a["name"] for a in definitions], config["layers"]
    all_cosines, all_correlations, source_records = [], [], []
    max_scalar_error, max_correlation_error = 0., 0.
    anchors = sorted({word for axis in definitions for pair in axis["pairs"] for word in pair})
    scalar_count = 0
    for persona in PERSONAS:
        suffix = "" if persona == "baseline" else f"_sys-{persona}"
        bank_path, metadata_path = banks / f"features{suffix}_lt.h5", banks / f"metadata{suffix}_lt.json"
        metadata = json.loads(metadata_path.read_text())
        for field, expected in (("model", config["model"]), ("system_prompt", config["personas"][persona]),
                                ("pooling", "last_token"), ("terms", terms), ("layer_indices", layers)):
            if metadata.get(field) != expected:
                raise ValueError(f"{model_id}/{persona}: {field} mismatch")
        if metadata.get("model_revision") != config.get("model_revision"):
            raise ValueError("Model revision differs from configuration")
        before = bank_path.stat()
        digest = sha256(bank_path)
        if metadata.get("bank_sha256") and digest != metadata["bank_sha256"]:
            raise ValueError(f"Bank content hash mismatch: {bank_path}")
        print(f"{model_id} / {persona}: hash verified; projecting {len(objects):,} unigrams", flush=True)
        expected_shape = (7, metadata["hidden_dim"])
        def read_vector(bank, term):
            vector = bank[term.replace("/", "_")][:]
            if vector.shape != expected_shape or not np.isfinite(vector).all() or np.any(np.linalg.norm(vector, axis=1) <= 0):
                raise ValueError(f"Invalid feature vector: {term}")
            return vector
        with h5py.File(bank_path, "r") as bank:
            np.testing.assert_array_equal(bank["__layer_indices__"][:], layers)
            if set(bank) != {r["term"].replace("/", "_") for r in terms} | {"__layer_indices__"}:
                raise ValueError("Bank vocabulary differs from the fixed catalogue")
            vectors = {t:read_vector(bank,t) for t in anchors}
            raw, canonical = construct_axes(vectors,definitions)
            units = canonical / np.linalg.norm(canonical, axis=-1, keepdims=True)
            all_cosines.append(cosine_matrix(canonical))
            scores = np.empty((7, len(objects), 33), dtype=np.float32)
            for start in range(0, len(objects), 256):
                entries = objects[start:start+256]
                values = np.stack([read_vector(bank,r["term"]) for r in entries])
                for layer in range(7):
                    x = values[:,layer,:]
                    scores[layer,start:start+len(entries)] = (x @ units[layer].T) / np.linalg.norm(x,axis=1,keepdims=True)
                if start == 0:
                    # Independent float64 scalar cosines include every axis and block.
                    for layer in range(7):
                        for ai in range(33):
                            x, a = values[0,layer].astype(float), canonical[layer,ai].astype(float)
                            scalar = float(np.dot(x,a)/(np.linalg.norm(x)*np.linalg.norm(a)))
                            error = abs(scalar-float(scores[layer,0,ai]))
                            max_scalar_error = max(max_scalar_error,error)
                            scalar_count += 1
                            if error > 2e-6:
                                raise ValueError("Independent projection cosine disagrees")
            matrices = []
            for layer in range(7):
                matrix = projection_correlations(scores[layer])
                independent = np.corrcoef(scores[layer].astype(float), rowvar=False)
                max_correlation_error = max(max_correlation_error,float(np.max(np.abs(matrix-independent))))
                np.testing.assert_allclose(matrix, independent, rtol=0, atol=2e-12)
                matrices.append(matrix)
            all_correlations.append(np.stack(matrices))
            np.savez_compressed(Path(destination)/f"{model_id}_{persona}_scores.npz", scores=scores, terms=[r["term"] for r in objects], names=names, layers=layers)
        after = bank_path.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise ValueError("Source bank changed during analysis")
        source_records.append(dict(persona=persona, bank=str(bank_path),
                                   bank_sha256=digest, metadata_sha256=sha256(metadata_path),
                                   size_bytes=after.st_size, mtime_ns=after.st_mtime_ns))
    arrays = dict(axis_cosine=np.stack(all_cosines), projection_r=np.stack(all_correlations),
                  names=np.asarray(names), layers=np.asarray(layers), personas=np.asarray(PERSONAS),
                  reference_layers=np.asarray(REFERENCE_LAYERS), n_terms=np.asarray(len(objects)))
    return _save(destination, model_id, arrays, dict(
        source="read-only CPU recomputation from completed full feature banks",
        sources_sha256={str(p.relative_to(root)):sha256(p) for p in (config_path,axes_path,terms_path)},
        banks=source_records, model_revision=config.get("model_revision"),
        model_depth=config.get("model_depth",80 if model_id == "llama31_70b" else 32),
        validation={"scalar_projections":scalar_count,"scalar_projection_max_abs_error":max_scalar_error,
                    "correlation_matrices":28,"correlation_max_abs_error":max_correlation_error,
                    "bank_hashes":4,"all_source_sizes_and_mtimes_unchanged":True},
        qualification="Model-specific templates differ. Saved layer mapping is proportional depth, never chosen using the observed effects. Helpful is a prompt-presence control, not guaranteed ideological neutrality."))


def prepare(root, destination, model_ids=None, force=False):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    paths = []
    for model_id in model_ids or MODEL_LABELS:
        if model_id not in MODEL_LABELS:
            raise ValueError(f"Unknown or excluded model: {model_id}")
        path, receipt = destination / f"{model_id}.npz", destination / f"{model_id}.json"
        if path.exists() and receipt.exists() and not force:
            load_data(destination, model_id)
            paths.append(path)
            continue
        paths.append(from_analysis(root/"iclr/01_semantic_axes/runs/llama31_8b_lt_unigrams",destination,model_id,root) if model_id == "llama31_8b"
                     else _from_banks(root,destination,model_id))
    return paths


def data_directory(root):
    root = Path(root)
    candidates = (root / "data/geometry", root / "iclr/paper/data/geometry",
                  Path(__file__).resolve().parent / "data/geometry",
                  Path(__file__).resolve().parents[1] / "data/geometry")
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.npz")):
            return candidate
    return candidates[0]


def export_word_illustration(analysis, destination, model_id="llama31_8b"):
    """All focal unigram coordinates on two prespecified axes, without selection."""
    import pyarrow.parquet as pq
    source, destination = Path(analysis), Path(destination)
    manifest = json.loads((source/"manifest.json").read_text())
    path = source/"projections.parquet"
    if model_id not in MODEL_CHECKPOINTS or manifest["status"]!="complete" or manifest["config"]["model"]!=MODEL_CHECKPOINTS[model_id]:
        raise ValueError("Word illustration requires a complete analysis of the selected model")
    if manifest["include_bigrams"] or manifest["include_stops"] or manifest["objects_per_cell"]!=9493:
        raise ValueError("Word illustration requires the unchanged unigram universe")
    if sha256(path)!=manifest["outputs_sha256"]["projections.parquet"]:
        raise ValueError("Source unigram projection hash mismatch")
    axes=["liberal-conservative","good-bad"]
    data,_=load_data(destination,model_id)
    layer=int(data["layers"][5])
    columns=["term","persona"]+[a+"_projection" for a in axes]
    table=pq.read_table(path,columns=columns,filters=[("pooling","=","lt"),("layer","=",layer)]).to_pydict()
    terms=sorted(set(table["term"]))
    if len(terms)!=9493 or len(table["term"])!=4*9493:
        raise ValueError("Incomplete focal unigram coordinates")
    coordinates=[]
    for persona in PERSONAS:
        indices=[i for i,p in enumerate(table["persona"]) if p==persona]
        lookup={table["term"][i]:i for i in indices}
        if len(indices)!=len(lookup) or set(lookup)!=set(terms):
            raise ValueError("Unigram identities differ by persona")
        values=np.asarray([[table[a+"_projection"][lookup[t]] for a in axes] for t in terms],dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite unigram coordinates")
        coordinates.append(values)
    coordinates=np.stack(coordinates)
    correlations=[]
    for p in range(4):
        r=float(np.corrcoef(coordinates[p].astype(float),rowvar=False)[0,1])
        expected=data["projection_r"][p,5,list(data["names"]).index(axes[0]),list(data["names"]).index(axes[1])]
        if abs(r-expected)>2e-12:
            raise ValueError("Illustration correlation disagrees with the canonical matrix")
        correlations.append(r)
    destination.mkdir(parents=True,exist_ok=True)
    result=destination/f"{model_id}_word_illustration.npz"
    np.savez_compressed(result,coordinates=coordinates,terms=np.asarray(terms),personas=np.asarray(PERSONAS),axes=np.asarray(axes),layer=layer,correlations=np.asarray(correlations))
    write_json(result.with_suffix(".json"),dict(status="complete",data_sha256=sha256(result),source_sha256=sha256(path),
        source=str(path),model=model_id,layer=layer,reference_layer=24,
        axes=axes,n_words=9493,personas=list(PERSONAS),correlations=correlations,
        selection="All eligible unigrams; political and good-bad axes fixed before this visualization; no word selection or subsampling",
        validation="All four Pearson correlations reproduced from coordinates and checked against saved full-vocabulary projection matrices"))
    return result


def load_data(directory, model_id):
    path, receipt_path = Path(directory)/f"{model_id}.npz", Path(directory)/f"{model_id}.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("status") != "complete" or receipt.get("data_sha256") != sha256(path):
        raise ValueError(f"Geometry data integrity failure: {model_id}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key:archive[key] for key in archive.files}
    validate_arrays(data)
    return data, receipt


def export_data(root, destination):
    source, destination = data_directory(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for model_id in MODEL_LABELS:
        if not (source/f"{model_id}.npz").exists():
            continue
        load_data(source,model_id)
        for suffix in (".npz", ".json"):
            target = destination / (model_id + suffix)
            if target.resolve() != (source/target.name).resolve():
                shutil.copy2(source/target.name,target)
            copied.append(target)
    auxiliary = source / "source_comparison.json"
    if auxiliary.exists():
        target = destination / auxiliary.name
        if target.resolve() != auxiliary.resolve():
            shutil.copy2(auxiliary,target)
        copied.append(target)
    for auxiliary in source.glob("*_word_illustration.*"):
        target=destination/auxiliary.name
        if target.resolve()!=auxiliary.resolve():
            shutil.copy2(auxiliary,target)
        copied.append(target)
    return copied


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Research repository with saved feature banks")
    parser.add_argument("--analysis", type=Path, help="Import a completed standalone 01_semantic_axes analysis; select exactly one --models ID")
    parser.add_argument("--output", type=Path, required=True, help="Compact geometry data directory")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_LABELS))
    parser.add_argument("--force", action="store_true", help="Recompute existing compact tables")
    parser.add_argument("--word-illustration", action="store_true", help="Also export all focal Llama unigram coordinates from a completed analysis")
    args = parser.parse_args(argv)
    if args.analysis:
        if not args.models or len(args.models)!=1:
            parser.error("--analysis requires exactly one --models ID")
        from_analysis(args.analysis,args.output,args.models[0])
    else:
        if not args.root:
            parser.error("Provide --root or --analysis")
        prepare(args.root,args.output,args.models,args.force)
    if args.word_illustration:
        source=args.analysis or args.root/"iclr/01_semantic_axes/runs/llama31_8b_lt_unigrams"
        export_word_illustration(source,args.output,args.models[0] if args.analysis else "llama31_8b")


if __name__ == "__main__":
    main()
