"""CPU analysis of complete four-condition feature banks, in bounded memory."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import (ROOT, POOLINGS, bank_paths, code_hashes, environment, inputs,
                     key, normalize, sha256, write_json)


def inspect_banks(bank_dir, config, terms, poolings, layers):
    """Fail before writing outputs if conditions, term identities or layers differ."""
    expected_terms = {r["term"]: r for r in terms}
    records = {}
    dimensions = set()
    for pooling, persona in itertools.product(poolings, config["personas"]):
        h5_path, meta_path = bank_paths(bank_dir, persona, pooling)
        meta = json.loads(meta_path.read_text())
        for field, expected in (("model", config["model"]),
                                ("system_prompt", config["personas"][persona]),
                                ("pooling", POOLINGS[pooling])):
            if meta.get(field) != expected:
                raise ValueError(f"{meta_path.name}: {field} mismatch")
        observed = {r["term"]: r for r in meta["terms"]}
        if len(observed) != len(meta["terms"]) or observed != expected_terms:
            raise ValueError(f"{meta_path.name}: vocabulary/annotation mismatch")
        if meta["num_terms"] != len(terms):
            raise ValueError(f"{meta_path.name}: incorrect num_terms")
        saved = meta["layer_indices"]
        if len(set(saved)) != len(saved) or not set(layers).issubset(saved):
            raise ValueError(f"{meta_path.name}: missing or duplicate layers")
        dimensions.add(meta["hidden_dim"])
        with h5py.File(h5_path, "r") as bank:
            if list(bank["__layer_indices__"][:]) != saved:
                raise ValueError(f"{h5_path.name}: layer mapping disagrees with metadata")
            if {k for k in bank if not k.startswith("__")} != {key(t) for t in observed}:
                raise ValueError(f"{h5_path.name}: bank and metadata vocabulary differ")
            # Validate shapes when loading values below. Opening every compressed
            # dataset twice causes avoidable random I/O on remote filesystems.
        records[pooling, persona] = (h5_path, meta_path, meta)
    if len(dimensions) != 1:
        raise ValueError("Hidden dimensions differ across conditions")
    return records


def read_vector(bank, term, layer_indices, expected_shape=None):
    array = bank[key(term)][:]
    if expected_shape is not None and array.shape != expected_shape:
        raise ValueError(f"Malformed vector shape for {term!r}: {array.shape} != {expected_shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite vector for {term!r}")
    return array[layer_indices]


def construct_axes(bank, definitions, layer_indices, expected_shape=None):
    """Mean raw pair differences, then apply the frozen paper-facing signs."""
    anchors = {t for a in definitions for pair in a["pairs"] for t in pair}
    vectors = {t: read_vector(bank, t, layer_indices, expected_shape) for t in anchors}
    raw = np.stack([
        np.mean(np.stack([vectors[p] - vectors[n] for p, n in a["pairs"]]), axis=0)
        for a in definitions
    ], axis=1).astype(np.float32)  # [layers, axes, hidden]
    canonical = raw * np.asarray([a["sign"] for a in definitions], dtype=np.float32)[None, :, None]
    normalize(canonical)  # validate before returning
    return raw, canonical


def csv_rows(path, fields, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(config_path, bank_dir, output, poolings=None, layers=None, chunk_size=256,
            include_stops=False, include_bigrams=False):
    config, definitions, terms = inputs(config_path)
    poolings = poolings or config["poolings"]
    layers = layers or config["layers"]
    if (len(set(poolings)) != len(poolings) or not set(poolings).issubset(config["poolings"])
            or len(set(layers)) != len(layers) or not set(layers).issubset(config["layers"])
            or chunk_size < 1):
        raise ValueError("Invalid layer/pooling selection or chunk size")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    banks = inspect_banks(bank_dir, config, terms, poolings, layers)
    output.mkdir(parents=True)
    names = [a["name"] for a in definitions]
    anchors = {t for a in definitions for pair in a["pairs"] for t in pair}
    objects = [r for r in terms if r["term"] not in anchors and (include_stops or not r["is_stop"])
               and (include_bigrams or not r["is_bigram"])]
    if len(objects) < 2:
        raise ValueError("Too few projection objects")
    axes_by_cell, within, cross, correlations, bank_manifest = {}, [], [], [], []
    row_count = 0
    # An interrupted run keeps its .partial file and has no completion manifest.
    temporary = output / "projections.partial.parquet"
    writer = None
    try:
        for (pooling, persona), (h5_path, meta_path, meta) in banks.items():
            print(f"Analyzing {persona}/{pooling}: {len(objects):,} objects, {len(layers)} layers", flush=True)
            fingerprint = {"bank": h5_path.name, "bank_sha256": sha256(h5_path),
                           "metadata_sha256": sha256(meta_path)}
            indices = [meta["layer_indices"].index(layer) for layer in layers]
            with h5py.File(h5_path, "r") as bank:
                expected_shape = (len(meta["layer_indices"]), meta["hidden_dim"])
                raw, axes = construct_axes(bank, definitions, indices, expected_shape)
                unit_axes = normalize(axes)
                dest = output / "axes" / pooling / persona
                dest.mkdir(parents=True)
                np.savez_compressed(dest / "vectors.npz", raw=raw, canonical=axes,
                                    layers=layers, names=names,
                                    raw_names=[a["raw_name"] for a in definitions])
                sums = np.zeros((len(layers), len(names)), dtype=np.float64)
                products = np.zeros((len(layers), len(names), len(names)), dtype=np.float64)
                for start in range(0, len(objects), chunk_size):
                    entries = objects[start:start + chunk_size]
                    values = np.stack([read_vector(bank, r["term"], indices, expected_shape) for r in entries])
                    normalize(values)  # explicit fail on zero/nonfinite vectors
                    for index, layer in enumerate(layers):
                        x = values[:, index, :]
                        # Preserve the historical dot-then-divide estimator.
                        scores = ((x @ unit_axes[index].T) / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
                        columns = {"model": [config["model"]] * len(entries),
                                   "persona": [persona] * len(entries), "pooling": [pooling] * len(entries),
                                   "layer": np.full(len(entries), layer, dtype=np.int32),
                                   **{k: [r[k] for r in entries] for k in ("term", "pos", "is_bigram", "is_stop")},
                                   **{name + "_projection": scores[:, j] for j, name in enumerate(names)}}
                        table = pa.table(columns)
                        if writer is None:
                            writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                        writer.write_table(table)
                        row_count += len(entries)
                        x64 = scores.astype(np.float64)
                        sums[index] += x64.sum(axis=0)
                        products[index] += x64.T @ x64
                for index, layer in enumerate(layers):
                    axes_by_cell[pooling, layer, persona] = unit_axes[index]
                    matrix = unit_axes[index] @ unit_axes[index].T
                    covariance = products[index] - np.outer(sums[index], sums[index]) / len(objects)
                    sd = np.sqrt(np.maximum(np.diag(covariance), 0))
                    for i, j in itertools.combinations(range(len(names)), 2):
                        base = {"model": config["model"], "pooling": pooling, "layer": layer,
                                "persona": persona, "axis_a": names[i], "axis_b": names[j]}
                        within.append({**base, "cosine": float(matrix[i, j])})
                        denominator = sd[i] * sd[j]
                        correlations.append({**base, "n_terms": len(objects),
                                             "pearson_r": float(covariance[i, j] / denominator) if denominator > 0 else ""})
            bank_manifest.append(fingerprint)
    finally:
        if writer is not None:
            writer.close()
    for pooling, layer in itertools.product(poolings, layers):
        cells = [(p, n, axes_by_cell[pooling, layer, p][i])
                 for p in config["personas"] for i, n in enumerate(names)]
        for (pa_, a, av), (pb, b, bv) in itertools.combinations(cells, 2):
            if pa_ != pb:
                cross.append({"model": config["model"], "pooling": pooling, "layer": layer,
                              "persona_a": pa_, "axis_a": a, "persona_b": pb, "axis_b": b,
                              "cosine": float(av @ bv)})
    csv_rows(output / "axis_cosines.csv", list(within[0]), within)
    csv_rows(output / "cross_persona_cosines.csv", list(cross[0]), cross)
    csv_rows(output / "projection_correlations.csv", list(correlations[0]), correlations)
    temporary.replace(output / "projections.parquet")
    manifest = {"status": "complete", "config": config, "poolings": poolings, "layers": layers,
                "environment": environment(), "code_sha256": code_hashes(),
                "config_sha256": sha256(config_path),
                "inputs_sha256": {p.name: sha256(p) for p in sorted((ROOT / "inputs").glob("*.json"))},
                "banks": bank_manifest, "axis_count": len(names), "vocabulary_count": len(terms),
                "anchor_count": len(anchors), "include_stops": include_stops,
                "include_bigrams": include_bigrams,
                "objects_per_cell": len(objects), "projection_rows": row_count,
                "within_cosine_rows": len(within), "cross_persona_cosine_rows": len(cross),
                "orientation": "frozen canonical; raw vectors also saved",
                "projection": "uncentered cosine; persona-matched term and axis"}
    manifest["outputs_sha256"] = {str(p.relative_to(output)): sha256(p)
                                  for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", manifest)
    print(f"Complete: {row_count:,} projection rows", flush=True)
    return manifest
