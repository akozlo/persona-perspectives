"""Explicit statement-state extraction and pinned-checkpoint SAE encoding.

This module is optional: paper figures consume completed summaries and never
invoke it. Input text is already finalized, including punctuation. Output records
preserve exact tokens, positions, persona prompts, model revision and file hashes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .probe_methods import _sha

POSITIONS = ("user_last", "template_last", "user_mean", "user_asst_mean")
SAE_CHECKPOINTS = {
    "andyrdt": {"width": 131072, "sha256": "de3f94ce3c11c7fbae1b5920a7d2c9c60d215cd09a58d0ab577e4ebf300273d9"},
    "goodfire": {"width": 65536, "sha256": "bbdc6fad591d3d420e8859dcb6eefa4ec642026090f7f39a963b1c0f27290e4f"},
}


def _chat_ids(tokenizer, text, system, generation):
    messages = ([] if system is None else [{"role": "system", "content": system}]) + [{"role": "user", "content": text}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation)


def tokenize_statement(tokenizer, text, system=None):
    """Historical declarative pooling contract, checked on each exact prompt."""
    only = _chat_ids(tokenizer, text, system, False)
    ids = _chat_ids(tokenizer, text, system, True)
    if only != ids[:len(only)]:
        raise ValueError("Chat template is not prefix-consistent")
    a, b = [_chat_ids(tokenizer, sentinel, system, False) for sentinel in ("0", "1")]
    if len(a) != len(b):
        raise ValueError("Sentinel token lengths differ; explicit pooling adapter required")
    different = [i for i, (av, bv) in enumerate(zip(a, b)) if av != bv]
    if not different:
        raise ValueError("Could not locate user-content token interval")
    start, trailing = different[0], len(a) - different[-1] - 1
    end = len(only) - trailing
    if tokenizer.decode(ids[start:end]) != text:
        raise ValueError("Decoded content does not exactly match the finalized input text")
    return ids, {"user_last": end - 1, "template_last": len(ids) - 1,
                 "user_mean": (start, end), "user_asst_mean": (start, len(ids))}


def extract(records_path, output, model_name, revision, device="cuda", dtype="bfloat16", layers=None, model_id=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Extraction requires a fresh output directory: {output}")
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError("Extraction requires an immutable 40-character model commit, not a moving tag")
    if Path(model_name).is_dir() and model_id is None:
        raise ValueError("Local model directories require an explicit canonical --model-id")
    records = [json.loads(line) for line in Path(records_path).read_text().splitlines() if line.strip()]
    if not records or any(not isinstance(row.get("text"), str) or not row["text"] for row in records):
        raise ValueError("Each record needs nonempty, finalized text")
    records = [{**row, "id": str(row.get("id", i)), "persona": row.get("persona", "neutral")} for i, row in enumerate(records)]
    identities = [(row["id"], row["persona"]) for row in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate item/persona identities")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa").to(device).eval()
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if resolved_revision is not None and len(revision) == 40 and resolved_revision != revision:
        raise ValueError("Resolved model revision differs from the requested commit")
    output.mkdir(parents=True)
    arrays, tokens = {}, []
    with torch.inference_mode():
        for i, row in enumerate(records):
            ids, positions = tokenize_statement(tokenizer, row["text"], row.get("system_prompt"))
            tensor = torch.tensor([ids], dtype=torch.long, device=device)
            hidden = model.model(input_ids=tensor, attention_mask=torch.ones_like(tensor), output_hidden_states=True, use_cache=False).hidden_states
            if not arrays:
                selected = list(range(len(hidden))) if layers is None else list(layers)
                if len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= len(hidden):
                    raise ValueError("Invalid hidden-state indices")
                for pos in POSITIONS:
                    arrays[pos] = np.lib.format.open_memmap(output / f"{pos}.npy", mode="w+", dtype="float32", shape=(len(selected), len(records), hidden[0].shape[-1]))
            for li, layer in enumerate(selected):
                for pos, offset in positions.items():
                    # Preserve historical compute-dtype mean before float32 export.
                    value = hidden[layer][0, offset[0]:offset[1]].mean(0) if isinstance(offset, tuple) else hidden[layer][0, offset]
                    arrays[pos][li, i] = value.float().cpu().numpy()
            tokens.append({**row, "token_ids": ids, "positions": positions})
    for array in arrays.values():
        array.flush()
    (output / "records.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tokens))
    metadata = {"status": "complete", "model": model_id or model_name, "model_source": model_name,
                "canonical_model_id_source": "explicit caller ID" if model_id else "requested model ID",
                "revision": resolved_revision, "requested_revision": revision,
                "resolved_revision_available": resolved_revision is not None, "local_weight_hashes_recomputed": False,
                "tokenizer_resolved_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"), "dtype": dtype,
                "hidden_indices": selected, "batch_size": 1, "positions": list(POSITIONS),
                "shape": list(next(iter(arrays.values())).shape), "input_sha256": _sha(records_path),
                "files": {path.name: _sha(path) for path in output.iterdir() if path.is_file()}}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def encode_sae(input_path, checkpoint, dictionary, output, device="cuda", layer_index=20):
    """Exact inference adapters for andyrdt and Goodfire block-19 releases."""
    import torch
    import torch.nn.functional as functional
    from scipy import sparse

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata_path = Path(input_path).parent / "metadata.json"
    if not metadata_path.exists():
        raise ValueError("SAE encoding requires extraction metadata.json beside the input array")
    input_metadata = json.loads(metadata_path.read_text())
    if input_metadata.get("status") != "complete" or input_metadata["hidden_indices"][layer_index] != 20:
        raise ValueError("The SAE input must be a completed extraction at hidden index 20")
    if input_metadata.get("model") != "meta-llama/Llama-3.1-8B-Instruct":
        raise ValueError("Finalized SAE dictionaries require Llama 3.1 8B Instruct extraction metadata")
    input_sha256 = _sha(input_path)
    if input_metadata["files"].get(Path(input_path).name) != input_sha256:
        raise ValueError("Extraction array hash differs from its metadata receipt")
    checkpoint_sha256 = _sha(checkpoint)
    if dictionary not in SAE_CHECKPOINTS or checkpoint_sha256 != SAE_CHECKPOINTS[dictionary]["sha256"]:
        raise ValueError("Checkpoint hash differs from the finalized dictionary release")
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if dictionary == "andyrdt":
        enc, bias, center = state["encoder.weight"], state["encoder.bias"], state["b_dec"]
        threshold = float(state["threshold"])
    elif dictionary == "goodfire":
        enc, bias, center = state["encoder_linear.weight"], state["encoder_linear.bias"], None
        threshold = 0.0
    else:
        raise ValueError(dictionary)
    if enc.dtype != torch.float32 or tuple(enc.shape) != (SAE_CHECKPOINTS[dictionary]["width"], 4096) or threshold < 0:
        raise ValueError("Checkpoint does not match the finalized SAE adapter")
    enc, bias = enc.to(device), bias.to(device)
    if center is not None:
        center = center.to(device)
    x = np.load(input_path, mmap_mode="r", allow_pickle=False)
    if x.ndim == 3:
        x = x[layer_index]
    if x.ndim != 2 or x.shape[1] != 4096:
        raise ValueError("Expected a hidden-state matrix with 4096 columns")
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(x), 128):
            value = torch.tensor(np.asarray(x[start:start + 128]), dtype=torch.float32, device=device)
            encoded = functional.relu(functional.linear(value - center if center is not None else value, enc, bias))
            encoded = encoded * (encoded > threshold)
            pieces.append(sparse.csr_matrix(encoded.cpu().numpy()))
    result = sparse.vstack(pieces, format="csr")
    output.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output, result)
    receipt = {"dictionary": dictionary, "checkpoint_sha256": checkpoint_sha256, "input_sha256": input_sha256,
               "input_metadata_sha256": _sha(metadata_path), "extraction_model": input_metadata["model"],
               "output_sha256": _sha(output), "shape": list(result.shape), "array_layer_index": layer_index,
               "required_model_hidden_index": 20, "nnz": result.nnz}
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extraction = sub.add_parser("extract")
    extraction.add_argument("--records", type=Path, required=True)
    extraction.add_argument("--output", type=Path, required=True)
    extraction.add_argument("--model", required=True)
    extraction.add_argument("--revision", required=True)
    extraction.add_argument("--model-id", help="Explicit canonical model ID when loading a local directory")
    extraction.add_argument("--device", default="cuda")
    extraction.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    extraction.add_argument("--layers", type=int, nargs="+")
    encoding = sub.add_parser("encode-sae")
    encoding.add_argument("--input", type=Path, required=True)
    encoding.add_argument("--checkpoint", type=Path, required=True)
    encoding.add_argument("--dictionary", choices=["andyrdt", "goodfire"], required=True)
    encoding.add_argument("--output", type=Path, required=True)
    encoding.add_argument("--device", default="cuda")
    encoding.add_argument("--layer-index", type=int, default=20)
    args = parser.parse_args(argv)
    if args.command == "extract":
        extract(args.records, args.output, args.model, args.revision, args.device, args.dtype, args.layers, args.model_id)
    else:
        encode_sae(args.input, args.checkpoint, args.dictionary, args.output, args.device, args.layer_index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
