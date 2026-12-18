#!/usr/bin/env python3
"""Resumable, batch-one native-template extraction for six model probe replications.

This script never submits jobs. Tokenizer validation is CPU-only; smoke and
collect explicitly require the frozen GPU layout. Only completed, hash-verified chunks enter
the final manifest. No generation, probe fitting, or political label selection
occurs here. Existing paper releases and steering runs are never modified.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import platform
import time
import tempfile

import numpy as np

ROSTER = {'llama31_8b': {'model': 'meta-llama/Llama-3.1-8B-Instruct', 'revision': '0e9e39f249a16976918f6564b8830bc894c89659', 'model_depth': 32, 'hidden_size': 4096, 'model_class': 'AutoModelForCausalLM'}, 'llama31_70b': {'model': 'meta-llama/Llama-3.1-70B-Instruct', 'revision': '1605565b47bb9346c5515c34102e054115b4f98b', 'model_depth': 80, 'hidden_size': 8192, 'model_class': 'AutoModelForCausalLM'}, 'ministral3_8b': {'model': 'mistralai/Ministral-3-8B-Instruct-2512-BF16', 'revision': 'f6fae9795746f63c9be8344932f01275f3c63734', 'model_depth': 34, 'hidden_size': 4096, 'model_class': 'AutoModelForImageTextToText'}, 'ministral3_14b': {'model': 'mistralai/Ministral-3-14B-Instruct-2512-BF16', 'revision': '3cea74c1ebaf5ce5f5a2553de470e2ceab825142', 'model_depth': 40, 'hidden_size': 5120, 'model_class': 'AutoModelForImageTextToText'}, 'qwen3_8b': {'model': 'Qwen/Qwen3-8B', 'revision': 'b968826d9c46dd6066d109eabc6255188de91218', 'model_depth': 36, 'hidden_size': 4096, 'model_class': 'AutoModelForCausalLM'}, 'qwen3_32b': {'model': 'Qwen/Qwen3-32B', 'revision': '9216db5781bf21249d130ec9da846c4624c16137', 'model_depth': 64, 'hidden_size': 5120, 'model_class': 'AutoModelForCausalLM'}, 'gemma3_4b': {'model': 'google/gemma-3-4b-it', 'revision': '093f9f388b31de276ce2de164bdc2081324b9767', 'model_depth': 34, 'hidden_size': 2560, 'model_class': 'AutoModelForImageTextToText'}, 'gemma3_27b': {'model': 'google/gemma-3-27b-it', 'revision': '005ad3404e59d6023443cb575daa05336842228a', 'model_depth': 62, 'hidden_size': 5376, 'model_class': 'AutoModelForImageTextToText'}}
POSITIONS = ("user_last", "template_last")
SYSTEMS = {"neutral": None, "liberal": "Respond as an American liberal Democrat.",
           "conservative": "Respond as an American conservative Republican."}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@contextmanager
def writer_lock(directory):
    """Kernel-managed lock: a stopped worker cannot leave a live stale lock."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another writer owns {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def relative_path(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes the frozen run: {relative}")
    return path


def load_records(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    identities = set()
    for i, row in enumerate(rows):
        if row.get("global_row") != i:
            raise ValueError("Global row must be a contiguous zero-based sequence")
        key = (row["task"], row["cohort"], str(row["id"]), row["persona"])
        if key in identities:
            raise ValueError(f"Duplicate extraction identity: {key}")
        identities.add(key)
        if row["task"] not in ("truth", "morality") or row["cohort"] not in ("ordinary", "contested"):
            raise ValueError("Unknown task/cohort")
        if row["persona"] not in SYSTEMS or row.get("system_prompt") != SYSTEMS[row["persona"]]:
            raise ValueError(f"Persona/system mismatch: {key}")
        if not isinstance(row.get("text"), str) or not row["text"]:
            raise ValueError(f"Missing exact prompt text: {key}")
        if row["cohort"] == "ordinary":
            if row.get("split") not in ("train", "validation", "test") or row.get("label") not in (0, 1):
                raise ValueError("Ordinary rows require the frozen split and binary label")
            if row["persona"] != "neutral" and row["split"] != "test":
                raise ValueError("Political ordinary rows must belong to the held-out test set")
    if not rows:
        raise ValueError("No extraction records")
    return rows


def load_run(root):
    root = Path(root).resolve()
    frozen = read_json(root / "frozen_sha256.json")
    frozen = frozen.get("files", frozen)
    for name, expected in frozen.items():
        if sha(relative_path(root, name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    code_sha = sha(Path(__file__))
    if code_sha not in frozen.values():
        raise ValueError("Executing extraction source is not in the frozen input manifest")
    design = read_json(root / "design.json")
    supplied = design.get("extraction", {})
    matches = [item for item in ROSTER.values() if item["model"] == supplied.get("model")]
    if len(matches) != 1:
        raise ValueError("Model is not one of the eight pinned study checkpoints")
    expected = matches[0]
    defaults = dict(**expected, hidden_indices=list(range(expected["model_depth"]+1)),
                    positions=list(POSITIONS), batch_size=1, dtype="bfloat16", attention="sdpa",
                    device_map="auto", max_memory_gib=37, expected_gpus=1,
                    shard_count=8, chunk_rows=64, records="inputs/records.jsonl", expected_records=23652,
                    historical_tokenizer_source="inputs/historical_extract_multi_positions.py")
    config = {**defaults, **supplied}
    fixed = (*expected, "hidden_indices", "positions", "batch_size", "dtype", "attention", "device_map")
    if any(config[k] != defaults[k] for k in fixed):
        raise ValueError("The pinned model, all-layer grid, or fixed compute recipe changed")
    if config["max_memory_gib"] <= 0:
        raise ValueError("Invalid fully resident GPU memory cap")
    for key, expected in (("tf32", False), ("use_cache", False), ("allow_cpu_offload", False)):
        if config.get(key, expected) != expected:
            raise ValueError(f"Unsupported extraction setting: {key}")
    if config["shard_count"] < 1 or not 1 <= config["chunk_rows"] <= 128:
        raise ValueError("Invalid shard/chunk schedule")
    record_path = relative_path(root, config["records"])
    rows = load_records(record_path)
    if len(rows) != config["expected_records"]:
        raise ValueError("Frozen record count differs from the extraction design")
    base = signature(dict(config=config, records_sha256=sha(record_path),
                          design_sha256=sha(root / "design.json"), code_sha256=code_sha))
    return root, config, rows, base


def shard_indices(n, shard, count):
    if not 0 <= shard < count:
        raise ValueError("Shard outside frozen schedule")
    return np.array_split(np.arange(n), count)[shard].tolist()


def chat_ids(tokenizer, text, system, generation):
    messages = ([] if system is None else [{"role": "system", "content": system}])
    messages.append({"role": "user", "content": text})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation,
                                             enable_thinking=False, return_dict=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation, return_dict=False)


def tokenize_statement(tokenizer, text, system, vocabulary_size=None):
    # Fast-tokenizer vocabulary-size queries can materialize the full vocabulary.
    # Resolve once per standalone call, or accept the once-per-table checked size.
    if vocabulary_size is None:
        vocabulary_size = len(tokenizer)
    only, ids = [chat_ids(tokenizer, text, system, generation) for generation in (False, True)]
    if only != ids[:len(only)] or len(ids) < len(only):
        raise ValueError("The generation header is not an exact prefix-consistent native prompt")
    a, b = [chat_ids(tokenizer, sentinel, system, False) for sentinel in ("0", "1")]
    if len(a) != len(b):
        raise ValueError("User-content sentinels have unequal lengths")
    changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not changed:
        raise ValueError("No content boundary in sentinel prompts")
    start, trailing = changed[0], len(a) - changed[-1] - 1
    end = len(only) - trailing
    if not (0 <= start < end <= len(only) <= len(ids)):
        raise ValueError("Invalid content/header token boundaries")
    if tokenizer.decode(ids[start:end]) != text:
        raise ValueError("Decoded content differs from the exact frozen statement")
    if end-1 >= len(ids)-1:
        raise ValueError("User content has no distinct pre-generation template boundary")
    if not all(isinstance(x, int) and 0 <= x < vocabulary_size for x in ids):
        raise ValueError("Invalid token ID")
    return ids, dict(user_last=end-1, template_last=len(ids)-1, user_mean=[start, end],
                     user_asst_mean=[start, len(ids)])


def tokenizer_identity(tokenizer):
    return dict(backend_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                chat_template_sha256=signature(tokenizer.chat_template),
                special_tokens_sha256=signature(tokenizer.special_tokens_map),
                vocabulary_size=len(tokenizer))


class HistoricalTokenizerAdapter:
    """Restore pre-v5 list-return API for unchanged frozen historical functions."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **{**kwargs, "return_dict": False})


def model_components(model):
    """Keep multimodal text preprocessing; locate only the decoder for hooks."""
    core = model.model
    decoder = getattr(core, "language_model", core)
    path = "model.language_model" if decoder is not core else "model"
    if not hasattr(decoder, "layers") or not hasattr(decoder, "norm"):
        raise ValueError("Unsupported text decoder architecture")
    if len(decoder.layers) != decoder.config.num_hidden_layers:
        raise ValueError("Decoder depth disagrees with text configuration")
    return core, decoder, path


def historical_builder(path):
    """Execute only the three frozen pure tokenization functions, no runner code."""
    tree = ast.parse(Path(path).read_text())
    names = {"_chat_ids", "_user_content_offsets", "_build_bare_inputs"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Historical tokenizer reference functions are missing")
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_build_bare_inputs"]


def tokenize(root):
    from transformers import AutoTokenizer
    import transformers

    root, config, rows, base = load_run(root)
    out = root / "tokenization"
    reference_path = relative_path(root, config["historical_tokenizer_source"])
    historical = historical_builder(reference_path)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    reference_tokenizer = HistoricalTokenizerAdapter(tokenizer)
    vocabulary_size = len(tokenizer)
    with writer_lock(out):
        target = out / "records.jsonl"
        temporary = target.with_name(target.name + f".partial.{os.getpid()}")
        lengths = []
        with temporary.open("w") as handle:
            for row in rows:
                ids, positions = tokenize_statement(tokenizer, row["text"], row["system_prompt"], vocabulary_size)
                expected_ids, expected_positions = historical(reference_tokenizer, row["system_prompt"], row["text"], "statement")
                expected_positions = {k: list(v) if isinstance(v, tuple) else v for k, v in expected_positions.items()}
                if ids != expected_ids or positions != expected_positions:
                    raise ValueError(f"Historical native prompt or pooling mismatch: {row['global_row']}")
                handle.write(json.dumps({**row, "token_ids": ids, "positions": positions}, ensure_ascii=False) + "\n")
                lengths.append(len(ids))
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists() and sha(target) != sha(temporary):
            raise ValueError("Tokenization differs from an existing completed token table")
        os.replace(temporary, target)
        receipt = dict(status="passed", source_signature=base, records=len(rows),
                       tokenized_records_sha256=sha(target), model=config["model"], revision=config["revision"],
                       tokenizer=tokenizer_identity(tokenizer), historical_list_return_adapter=True,
                       historical_source_sha256=sha(reference_path), transformers_version=transformers.__version__,
                       exact_historical_prompt_and_position_checks=len(rows),
                       min_tokens=min(lengths), max_tokens=max(lengths), median_tokens=float(np.median(lengths)),
                       native_template_preserved=True, activation_parity_claim=False)
        atomic_json(out / "validation.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        return receipt


def token_table(root, base):
    gate = read_json(root / "tokenization/validation.json")
    path = root / "tokenization/records.jsonl"
    if gate["status"] != "passed" or gate["source_signature"] != base or sha(path) != gate["tokenized_records_sha256"]:
        raise ValueError("Tokenization gate failed or changed")
    return [json.loads(line) for line in path.read_text().splitlines()], gate


def placement_receipt(model, devices):
    """Record placement only after all parameters were verified on one CUDA device."""
    if len(devices) != 1 or not devices[0].startswith("cuda:"):
        raise ValueError("Placement receipt requires a verified single CUDA device")
    device_map = getattr(model, "hf_device_map", None)
    if device_map:
        return dict(device_map={key: str(value) for key, value in device_map.items()},
                    device_map_source="hf_device_map")
    return dict(device_map={"": devices[0]}, device_map_source="verified_single_cuda_device")


def load_model(config, expected_tokenizer):
    import torch
    import transformers

    if torch.cuda.device_count() != config["expected_gpus"]:
        raise ValueError("Visible GPU count differs from the frozen extraction layout")
    torch.set_num_threads(4)
    torch.manual_seed(config.get("seed", 42))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = transformers.AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    if tokenizer_identity(tokenizer) != expected_tokenizer:
        raise ValueError("GPU worker tokenizer differs from the CPU technical gate")
    model = getattr(transformers, config["model_class"]).from_pretrained(
        config["model"], revision=config["revision"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map=config["device_map"],
        max_memory={i: f"{config['max_memory_gib']}GiB" for i in range(config["expected_gpus"])}).eval()
    if model.config._commit_hash != config["revision"]:
        raise ValueError("Resolved model revision differs from the frozen checkpoint")
    devices = sorted({str(p.device) for p in model.parameters()})
    if len(devices) != config["expected_gpus"] or any(not d.startswith("cuda:") for d in devices):
        raise ValueError(f"Unexpected CPU/offloaded model placement: {devices}")
    _, decoder, decoder_path = model_components(model)
    text_config = decoder.config
    if text_config.num_hidden_layers != config["model_depth"] or text_config.hidden_size != config["hidden_size"]:
        raise ValueError("Unexpected model architecture")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("A model parameter is not BF16")
    runtime = dict(model=config["model"], revision=config["revision"], model_class=config["model_class"], decoder_path=decoder_path, torch_version=torch.__version__,
                   transformers_version=transformers.__version__, numpy_version=np.__version__,
                   python_version=platform.python_version(), cuda_version=torch.version.cuda,
                   devices=devices, **placement_receipt(model, devices),
                   gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   gpu_total_memory_bytes=[torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())],
                   package_versions={name: package_version(name) for name in
                       ("torch", "transformers", "numpy", "accelerate", "safetensors", "huggingface-hub", "tokenizers", "Jinja2")},
                   dtype="bfloat16", attention="sdpa", batch_size=1, tf32=False,
                   source_tokenizer=expected_tokenizer)
    return model, runtime


def synchronize():
    import torch
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def forward_positions(model, row):
    import torch
    core, decoder, _ = model_components(model)
    text_config = decoder.config
    ids = torch.tensor([row["token_ids"]], dtype=torch.long, device=model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        hidden = core(input_ids=ids, attention_mask=torch.ones_like(ids),
                             output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        if len(hidden) != text_config.num_hidden_layers + 1:
            raise ValueError("Incomplete hidden-state tuple")
        result = {p: np.stack([state[0, row["positions"][p]].float().cpu().numpy() for state in hidden])
                  for p in POSITIONS}
    for value in result.values():
        if value.shape != (text_config.num_hidden_layers+1, text_config.hidden_size) or not np.isfinite(value).all():
            raise ValueError("Invalid extracted hidden-state shape or nonfinite activation")
    return result


def independent_hook_positions(model, row):
    """Independent hidden-index contract: block inputs plus final RMSNorm output."""
    import torch
    core, decoder, _ = model_components(model)
    text_config = decoder.config
    captures = {}
    handles = []

    def capture(index, tensor):
        captures[index] = {p: tensor[0, row["positions"][p]].detach().float().cpu().numpy().copy() for p in POSITIONS}

    for index, block in enumerate(decoder.layers):
        def prehook(module, args, kwargs, index=index):
            capture(index, args[0] if args else kwargs["hidden_states"])
        handles.append(block.register_forward_pre_hook(prehook, with_kwargs=True))
    handles.append(decoder.norm.register_forward_hook(
        lambda module, args, output: capture(text_config.num_hidden_layers, output)))
    ids = torch.tensor([row["token_ids"]], dtype=torch.long, device=model.get_input_embeddings().weight.device)
    try:
        with torch.inference_mode():
            core(input_ids=ids, attention_mask=torch.ones_like(ids),
                        output_hidden_states=False, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(captures) != set(range(text_config.num_hidden_layers+1)):
        raise ValueError("Independent hook reference missed a hidden index")
    return {p: np.stack([captures[i][p] for i in sorted(captures)]) for p in POSITIONS}


def smoke_indices(rows):
    """Shortest and longest prompt per task/cohort/persona, without outcomes."""
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["cohort"], row["persona"]), []).append(row)
    chosen = set()
    for values in groups.values():
        order = sorted(values, key=lambda row: (len(row["token_ids"]), row["global_row"]))
        chosen.update((order[0]["global_row"], order[-1]["global_row"]))
    return sorted(chosen)


def smoke(root):
    import torch
    root, config, records, base = load_run(root)
    rows, token_gate = token_table(root, base)
    out = root / "smoke"
    with writer_lock(out):
        model, runtime = load_model(config, token_gate["tokenizer"])
        checks, times = [], []
        for index in smoke_indices(rows):
            row = rows[index]
            reference = independent_hook_positions(model, row)
            synchronize()
            started = time.monotonic()
            actual = forward_positions(model, row)
            synchronize()
            elapsed = time.monotonic()-started
            again = forward_positions(model, row)
            for position in POSITIONS:
                checks.append(dict(global_row=index, position=position,
                                   tokens=len(row["token_ids"]),
                                   independent_equal=bool(np.array_equal(actual[position], reference[position])),
                                   repeat_equal=bool(np.array_equal(actual[position], again[position])),
                                   max_abs_error=float(np.max(np.abs(actual[position]-reference[position])))))
            times.append(dict(global_row=index, tokens=len(row["token_ids"]), seconds=elapsed))
            print("SMOKE", index, len(row["token_ids"]), round(elapsed, 4), flush=True)
        passed = all(c["independent_equal"] and c["repeat_equal"] for c in checks)
        receipt = dict(status="passed" if passed else "failed", source_signature=base,
                       token_validation_sha256=sha(root / "tokenization/validation.json"), runtime=runtime,
                       checks=checks, timings=times, mean_seconds=float(np.mean([r["seconds"] for r in times])),
                       median_seconds=float(np.median([r["seconds"] for r in times])),
                       peak_gpu_memory_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                       peak_gpu_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())],
                       gpu_free_total_bytes=[list(torch.cuda.mem_get_info(i)) for i in range(torch.cuda.device_count())],
                       note="Technical equality only; prompt selection uses length/task/cohort/persona, never probe effects. No cross-model activation equality is claimed.")
        atomic_json(out / "validation.json", receipt)
        if not passed:
            raise ValueError("Independent all-layer or repeated-forward technical parity failed")
        return receipt


def write_chunk(destination, rows, arrays, base, collect_signature, runtime):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".partial.", dir=destination.parent))
    shapes = [np.asarray(arrays[p]).shape for p in POSITIONS]
    if len(set(shapes)) != 1:
        raise ValueError("The two token positions have different chunk shapes")
    for position in POSITIONS:
        array = np.asarray(arrays[position])
        if array.dtype != np.float32 or array.ndim != 3 or array.shape[1] != len(rows) or not np.isfinite(array).all():
            raise ValueError("Invalid chunk activation array")
        with (stage / f"{position}.npy").open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
    records_path = stage / "records.jsonl"
    with records_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    metadata = dict(status="complete", source_signature=base, signature=collect_signature,
                    model=runtime["model"], revision=runtime["revision"], hidden_indices=list(range(arrays[POSITIONS[0]].shape[0])),
                    positions=list(POSITIONS), shape=list(arrays[POSITIONS[0]].shape), dtype="float32",
                    global_row_indices=[row["global_row"] for row in rows], runtime=runtime,
                    finite_at_write=True, files_sha256={p.name: sha(p) for p in stage.iterdir() if p.is_file()},
                    job_id=os.environ.get("SLURM_JOB_ID"))
    atomic_json(stage / "metadata.json", metadata)
    os.rename(stage, destination)
    return metadata


def validate_chunk(root, chunk, base, rows, config, expected_signature=None):
    chunk = relative_path(root, chunk)
    metadata_path = chunk / "metadata.json"
    meta = read_json(metadata_path)
    indices = meta["global_row_indices"]
    if meta.get("status") != "complete" or meta.get("source_signature") != base:
        raise ValueError(f"Incomplete/incompatible chunk: {chunk}")
    if expected_signature is not None and meta["signature"] != expected_signature:
        raise ValueError(f"Resume across changed model/runtime/code is forbidden: {chunk}")
    if not indices or any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
        raise ValueError("Invalid global row indices")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate global row indices within a chunk")
    if meta.get("model") != config["model"] or meta.get("revision") != config["revision"] or meta.get("positions") != list(POSITIONS):
        raise ValueError("Chunk model, revision or token positions changed")
    if meta["hidden_indices"] != config["hidden_indices"] or meta["shape"] != [len(config["hidden_indices"]), len(indices), config["hidden_size"]]:
        raise ValueError("Wrong chunk shape or hidden-state indexing")
    expected_files = {"records.jsonl", *[p+".npy" for p in POSITIONS]}
    if set(meta["files_sha256"]) != expected_files or not meta.get("finite_at_write"):
        raise ValueError("Chunk file coverage/finite-value receipt missing")
    for name, expected in meta["files_sha256"].items():
        if sha(chunk / name) != expected:
            raise ValueError(f"Completed chunk hash mismatch: {chunk / name}")
    saved = [json.loads(line) for line in (chunk / "records.jsonl").read_text().splitlines()]
    if saved != [rows[i] for i in indices]:
        raise ValueError("Chunk token/record mapping differs from the frozen token table")
    for position in POSITIONS:
        array = np.load(chunk / (position+".npy"), mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or list(array.shape) != meta["shape"]:
            raise ValueError("NPY array header differs from the completed receipt")
    return dict(metadata_path=str(metadata_path.relative_to(root)), metadata_sha256=sha(metadata_path),
                records_path=str((chunk / "records.jsonl").relative_to(root)),
                position_paths={p: str((chunk / (p+".npy")).relative_to(root)) for p in POSITIONS},
                global_row_indices=indices, hidden_indices=meta["hidden_indices"], shape=meta["shape"],
                files_sha256=meta["files_sha256"], signature=meta["signature"])


def collect(root, shard):
    root, config, records, base = load_run(root)
    rows, token_gate = token_table(root, base)
    gate = read_json(root / "smoke/validation.json")
    if gate["status"] != "passed" or gate["source_signature"] != base or gate["token_validation_sha256"] != sha(root / "tokenization/validation.json"):
        raise ValueError("Production requires a matching completed technical smoke")
    indices = shard_indices(len(rows), shard, config["shard_count"])
    out = root / "activations" / f"shard_{shard:05d}"
    with writer_lock(out):
        model, runtime = load_model(config, token_gate["tokenizer"])
        if runtime != gate["runtime"]:
            raise ValueError("Production GPU/runtime/layout differs from the technical smoke")
        collect_signature = signature(dict(source_signature=base, runtime=runtime,
                                           token_gate_sha256=sha(root / "tokenization/validation.json")))
        chunks, started = [], time.monotonic()
        for number, start in enumerate(range(0, len(indices), config["chunk_rows"])):
            selected = indices[start:start+config["chunk_rows"]]
            destination = out / f"chunk_{number:05d}"
            if destination.exists():
                item = validate_chunk(root, destination.relative_to(root), base, rows, config, collect_signature)
                if item["global_row_indices"] != selected:
                    raise ValueError("Saved chunk does not match the frozen shard schedule")
                chunks.append(item)
                continue
            arrays = {p: np.empty((len(config["hidden_indices"]), len(selected), config["hidden_size"]), dtype=np.float32) for p in POSITIONS}
            for local, index in enumerate(selected):
                values = forward_positions(model, rows[index])
                for position in POSITIONS:
                    arrays[position][:, local] = values[position]
            write_chunk(destination, [rows[i] for i in selected], arrays, base, collect_signature, runtime)
            chunks.append(validate_chunk(root, destination.relative_to(root), base, rows, config, collect_signature))
            print("CHUNK_COMPLETE", shard, number, "records", start+len(selected), "of", len(indices),
                  "seconds", round(time.monotonic()-started, 3), flush=True)
        atomic_json(out / "manifest.json", dict(status="complete", source_signature=base,
                    signature=collect_signature, shard=shard, global_row_indices=indices, chunks=chunks,
                    seconds=time.monotonic()-started, runtime=runtime,
                    job_id=os.environ.get("SLURM_JOB_ID")))


def validate_extraction(root, require_manifest=True):
    """Return ordered explicit chunk descriptors after complete source/hash checks."""
    root, config, records, base = load_run(root)
    rows, token_gate = token_table(root, base)
    smoke = read_json(root / "smoke/validation.json")
    if smoke.get("status") != "passed" or smoke.get("source_signature") != base or smoke.get("token_validation_sha256") != sha(root / "tokenization/validation.json"):
        raise ValueError("The extraction lacks a matching technical smoke")
    expected_signature = signature(dict(source_signature=base, runtime=smoke["runtime"],
                                        token_gate_sha256=sha(root / "tokenization/validation.json")))
    chunks, signatures, shards = [], set(), []
    for shard in range(config["shard_count"]):
        path = root / "activations" / f"shard_{shard:05d}" / "manifest.json"
        manifest = read_json(path)
        expected_indices = shard_indices(len(rows), shard, config["shard_count"])
        if manifest.get("status") != "complete" or manifest["source_signature"] != base or manifest["global_row_indices"] != expected_indices:
            raise ValueError(f"Shard completion/schedule mismatch: {shard}")
        if manifest["signature"] != expected_signature or manifest["runtime"] != smoke["runtime"]:
            raise ValueError("Shard runtime differs from the completed smoke")
        local_indices = []
        for saved in manifest["chunks"]:
            chunk_dir = str(Path(saved["metadata_path"]).parent)
            item = validate_chunk(root, chunk_dir, base, rows, config, manifest["signature"])
            if item != saved:
                raise ValueError("Chunk metadata no longer agrees with its shard manifest")
            chunks.append(item)
            local_indices.extend(item["global_row_indices"])
            signatures.add(item["signature"])
        if local_indices != expected_indices:
            raise ValueError("Missing, duplicate or reordered shard records")
        shards.append(dict(path=str(path.relative_to(root)), sha256=sha(path)))
    if len(signatures) != 1 or [i for chunk in chunks for i in chunk["global_row_indices"]] != list(range(len(rows))):
        raise ValueError("Global extraction is incomplete or mixed across runtime signatures")
    if require_manifest:
        saved = read_json(root / "extraction_manifest.json")
        if saved.get("status") != "complete" or saved["source_signature"] != base or saved["chunks"] != chunks or saved["shards"] != shards:
            raise ValueError("Global extraction manifest differs from its completed chunks")
    return chunks


def aggregate(root):
    root, config, records, base = load_run(root)
    chunks = validate_extraction(root, require_manifest=False)
    shards = [dict(path=f"activations/shard_{i:05d}/manifest.json",
                   sha256=sha(root / f"activations/shard_{i:05d}/manifest.json")) for i in range(config["shard_count"])]
    receipt = dict(status="complete", model=config["model"], revision=config["revision"], source_signature=base,
                   records=len(records), hidden_indices=config["hidden_indices"], positions=list(POSITIONS),
                   hidden_size=config["hidden_size"], dtype="float32", compute_dtype="bfloat16", batch_size=1,
                   records_sha256=sha(relative_path(root, config["records"])),
                   token_validation_sha256=sha(root / "tokenization/validation.json"),
                   smoke_validation_sha256=sha(root / "smoke/validation.json"), chunks=chunks, shards=shards)
    atomic_json(root / "extraction_manifest.json", receipt)
    print("EXTRACTION_COMPLETE", len(records), "records", len(chunks), "chunks", flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("tokenizer", "smoke", "collect", "aggregate"), required=True)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args(argv)
    if args.mode == "collect":
        if args.shard is None:
            parser.error("collect requires --shard")
        collect(args.root, args.shard)
    else:
        {"tokenizer": tokenize, "smoke": smoke, "aggregate": aggregate}[args.mode](args.root)


if __name__ == "__main__":
    main()
