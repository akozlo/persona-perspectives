"""Explicit, resumable model extraction into new, provenance-checked banks."""
from __future__ import annotations

import hashlib
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np

from .common import (ROOT, POOLINGS, bank_paths, code_hashes, environment, inputs,
                     key, sha256, write_json)


def extract(config_path, output, revision=None, personas=None, poolings=None,
            device="auto", resume=False):
    # GPU dependencies are deliberately absent from the CPU analysis path.
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from .representations import build_prompt_templates, extract_activations_multi_pool_batched

    config, _, terms = inputs(config_path)
    revision = revision or config.get("model_revision")
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Supply --revision with the exact 40-character model/tokenizer commit SHA")
    personas = personas or list(config["personas"])
    poolings = poolings or config["poolings"]
    if not set(personas).issubset(config["personas"]) or not set(poolings).issubset(config["poolings"]):
        raise ValueError("Persona/pooling selection is outside the config")
    if len(set(poolings)) != len(poolings) or len(set(personas)) != len(personas):
        raise ValueError("Persona/pooling selections must be unique")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer_digest = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    run = {"config": config, "revision": revision, "tokenizer_sha256": tokenizer_digest,
           "code_sha256": code_hashes(), "terms_sha256": sha256(ROOT / "inputs/terms.json"),
           "environment": environment(), "attention_implementation": "eager", "device": device,
           "pooling_execution": "shared_forward_per_carrier",
           "batching": "fixed_vocabulary_batches_including_on_resume"}
    signature = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    # Check every existing target before loading weights or mutating a bank.
    for persona in personas:
        for pooling in poolings:
            path, meta_path = bank_paths(output, persona, pooling)
            if path.exists() or meta_path.exists():
                if not resume or not path.exists() or not meta_path.exists():
                    raise FileExistsError(f"Existing/inconsistent bank: {path}; use a fresh directory or --resume")
                with h5py.File(path, "r") as bank:
                    if bank.attrs.get("extraction_signature") != signature:
                        raise ValueError(f"Refusing incompatible resume: {path}")
                if json.loads(meta_path.read_text()).get("extraction_signature") != signature:
                    raise ValueError(f"Metadata signature mismatch: {meta_path}")
    model_class = config.get("model_class", "AutoModelForCausalLM")
    if model_class not in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        raise ValueError("Unsupported model_class")
    loader = AutoModelForImageTextToText if model_class == "AutoModelForImageTextToText" else AutoModelForCausalLM
    model = loader.from_pretrained(
        config["model"], revision=revision, torch_dtype=getattr(torch, config["dtype"]),
        device_map=device, attn_implementation="eager")
    model.eval()
    model_config = getattr(model.config, "text_config", None) or model.config
    if max(config["layers"]) >= model_config.num_hidden_layers:
        raise ValueError("Configured block index is outside the model")
    input_device = model.get_input_embeddings().weight.device
    for persona in personas:
        templates = build_prompt_templates(config["personas"][persona])
        prompt_audit = []
        for template in templates:
            encoded = template.build(terms[0]["term"], tokenizer)
            ids = encoded["input_ids"][0].tolist()
            prompt_audit.append({"term": terms[0]["term"], "token_ids": ids,
                                 "decoded": tokenizer.decode(ids), "system_end": encoded["system_end"]})
        expected_shape = (len(config["layers"]), model_config.hidden_size)
        expected_keys = {key(r["term"]) for r in terms}
        # Validate all banks for this persona before changing any checkpoint.
        for pooling in poolings:
            path, _ = bank_paths(output, persona, pooling)
            if path.exists():
                with h5py.File(path, "r") as bank:
                    if not np.array_equal(bank["__layer_indices__"][:], config["layers"]):
                        raise ValueError(f"Invalid checkpoint layers: {path}")
                    for name in bank:
                        if not name.startswith("__"):
                            array = bank[name][:]
                            if name not in expected_keys or array.shape != expected_shape or not np.isfinite(array).all():
                                raise ValueError(f"Invalid checkpoint: {path.name}/{name}")
        metadata_by_pool = {}
        with ExitStack() as stack:
            banks = {}
            for pooling in poolings:
                path, meta_path = bank_paths(output, persona, pooling)
                metadata = {"model": config["model"], "model_revision": revision,
                            "num_layers": model_config.num_hidden_layers, "hidden_dim": model_config.hidden_size,
                            "layer_indices": config["layers"], "num_terms": len(terms), "terms": terms,
                            "system_prompt": config["personas"][persona],
                            "system_prompt_tag": None if persona == "baseline" else persona,
                            "pooling": POOLINGS[pooling], "storage_dtype": "float32",
                            "extraction_signature": signature, "extraction": run,
                            "prompt_audit": prompt_audit, "status": "incomplete"}
                write_json(meta_path, metadata)
                metadata_by_pool[pooling] = metadata
                bank = stack.enter_context(h5py.File(path, "a"))
                banks[pooling] = bank
                bank.attrs["extraction_signature"] = signature
                bank.attrs["complete"] = False
                if "__layer_indices__" not in bank:
                    bank.create_dataset("__layer_indices__", data=config["layers"])
                bank.flush()
            # Preserve original batch membership/padding on interrupted resumes.
            # A partially written batch is recomputed once, but valid datasets
            # in any pooling are never overwritten.
            for start in range(0, len(terms), config["batch_size"]):
                batch = [r["term"] for r in terms[start:start + config["batch_size"]]]
                needed = [p for p, bank in banks.items() if any(key(t) not in bank for t in batch)]
                if not needed:
                    continue
                vectors = extract_activations_multi_pool_batched(
                    model, tokenizer, batch, templates, input_device, config["layers"],
                    tuple(POOLINGS[p] for p in needed))
                # Validate the full batch before writing any pooling.
                for pooling in needed:
                    values = vectors[POOLINGS[pooling]]
                    if len(values) != len(batch):
                        raise ValueError("Incorrect extracted batch length")
                    for term, vector in zip(batch, values):
                        if vector.shape != expected_shape or not np.isfinite(vector).all():
                            raise ValueError(f"Invalid extracted vector: {term}/{pooling}")
                for pooling in needed:
                    bank = banks[pooling]
                    for term, vector in zip(batch, vectors[POOLINGS[pooling]]):
                        if key(term) not in bank:
                            bank.create_dataset(key(term), data=vector.astype(np.float32), compression="gzip")
                    bank.flush()
                if start % (100 * config["batch_size"]) == 0:
                    counts = {p: len(bank) - 1 for p, bank in banks.items()}
                    print(f"{persona}: {start + len(batch):,}/{len(terms):,}; pooled counts={counts}", flush=True)
            for bank in banks.values():
                if {k for k in bank if not k.startswith("__")} != expected_keys:
                    raise ValueError("Extraction vocabulary is incomplete or has unexpected terms")
                bank.attrs["complete"] = True
        # Hash only after closing HDF5: completion metadata binds final bytes.
        for pooling, metadata in metadata_by_pool.items():
            path, meta_path = bank_paths(output, persona, pooling)
            metadata["status"] = "complete"
            metadata["bank_sha256"] = sha256(path)
            write_json(meta_path, metadata)
            print(f"Complete: {path.name}", flush=True)
