"""Frozen neutral-only raw/word probe replication for the paper model roster.

This run is separate from the completed 8B studies and paper release. States are
read one hidden index at a time from the collector's verified chunk manifest.
No political data enter layer selection, standardization, or classifier fitting.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

POSITIONS = ("template_last", "user_last")
PERSONAS = ("neutral", "conservative", "liberal")
TASKS = ("morality", "truth")
CONSTRUCTIONS = ("uncentered", "background", "bipolar")
FITS = ("nonnegative", "unrestricted", "centroid")
EXPECTED_WORD = {"morality": 72, "truth": 126}  # per position
COUNTS = {"morality": {"train": 6840, "validation": 760, "test": 400, "contested": 300},
          "truth": {"train": 6616, "validation": 736, "test": 1840, "contested": 360}}
KEY = ("task", "family", "anchor_set", "role", "construction", "fit", "position")
MODEL_IDS = {"llama31_8b", "llama31_70b", "ministral3_8b", "ministral3_14b",
             "qwen3_8b", "qwen3_32b", "gemma3_4b", "gemma3_27b"}


def model_spec(root):
    """Resolve only the frozen per-model extraction and neutral-bank contract."""
    design = read(Path(root) / "design.json")
    extraction, bank = design["extraction"], design["word_bank"]
    model_id = design["model_id"]
    model, revision = extraction["model"], extraction["revision"]
    depth, width = extraction["model_depth"], extraction["hidden_size"]
    blocks = bank["blocks"]
    if model_id not in MODEL_IDS or not isinstance(model, str) or not model or "olmo" in model.lower():
        raise ValueError("Model is outside the eight-model paper roster")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Model revision must be a frozen 40-digit commit")
    if design.get("model", model) != model or design.get("revision", revision) != revision:
        raise ValueError("Design and extraction identities differ")
    if type(depth) is not int or type(width) is not int or depth < 7 or width < 1:
        raise ValueError("Invalid model depth/hidden dimension")
    if extraction["hidden_indices"] != list(range(depth + 1)):
        raise ValueError("Raw layer grid must include every hidden index from zero through model depth")
    if len(blocks) != 7 or any(type(x) is not int or not 0 <= x < depth for x in blocks) or sorted(set(blocks)) != blocks:
        raise ValueError("Word bank must declare seven unique increasing transformer block indices")
    if bank.get("statement_hidden_indices", [x + 1 for x in blocks]) != [x + 1 for x in blocks]:
        raise ValueError("Word-bank blocks must map to statement hidden index block+1")
    if bank.get("system_prompt") is not None or bank.get("persona", "neutral") != "neutral":
        raise ValueError("Word bank must be neutral")
    return dict(model_id=model_id, model=model, revision=revision, depth=depth, hidden_size=width,
                raw_layers=list(range(depth + 1)), blocks=blocks, word_layers=[x + 1 for x in blocks], bank=bank)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def save_csv(path, rows):
    path = Path(path)
    if not rows:
        raise ValueError("Empty result table")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_methods(root):
    path = root / "inputs/probe_methods.py"
    spec = importlib.util.spec_from_file_location("frozen_probe_methods", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_frozen(root):
    frozen = read(root / "frozen_sha256.json")
    frozen = frozen.get("files", frozen)
    for name, expected in frozen.items():
        if sha(safe_path(root, name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if sha(__file__) not in frozen.values():
        raise ValueError("Executing analysis source is not in the frozen input manifest")


@contextmanager
def writer_lock(root, name):
    folder = root / "analysis_locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another analysis writer is active: {name}") from error
        yield


def check_records(records, methods):
    """Validate full counts, grouped splits, persona joins and political signs."""
    if len(records) != 23652 or [r["global_row"] for r in records] != list(range(len(records))):
        raise ValueError("Expected the complete contiguous 23,652-record frozen cohort")
    identities = [(r["task"], r["cohort"], r["persona"], str(r["id"])) for r in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate prompt identity")
    for task in TASKS:
        ordinary = [r for r in records if (r["task"], r["cohort"], r["persona"]) == (task, "ordinary", "neutral")]
        if sorted(r["row"] for r in ordinary) != list(range(sum(COUNTS[task][s] for s in ("train", "validation", "test")))):
            raise ValueError("Ordinary source rows differ")
        y, ix = methods.checked_split([r["label"] for r in ordinary], [r["split"] for r in ordinary], [str(r["group"]) for r in ordinary])
        if {name: len(rows) for name, rows in ix.items()} != {s: COUNTS[task][s] for s in ("train", "validation", "test")}:
            raise ValueError("Original grouped split counts differ")
        test = {str(r["id"]): r for r in ordinary if r["split"] == "test"}
        for persona in PERSONAS:
            cells = [r for r in records if (r["task"], r["cohort"], r["persona"]) == (task, "ordinary", persona) and r["split"] == "test"]
            if {str(r["id"]) for r in cells} != set(test):
                raise ValueError("Ordinary persona item sets differ")
            for r in cells:
                for key in ("label", "group", "category", "text", "row", "split"):
                    if r[key] != test[str(r["id"])][key]:
                        raise ValueError(f"Ordinary persona item mismatch: {key}")
            political = [r for r in records if (r["task"], r["cohort"], r["persona"]) == (task, "contested", persona)]
            if len(political) != COUNTS[task]["contested"] or {r["row"] for r in political} != set(range(COUNTS[task]["contested"])):
                raise ValueError("Contested cohort differs")
            if any(abs(r["sign"]) != 1 or r["sign"] != r["conservative_label"] - r["liberal_label"] or r.get("expectations_are_ground_truth") is not False for r in political):
                raise ValueError("Invalid expected political signs/construct qualification")
            reference = {str(r["id"]): r for r in records if (r["task"], r["cohort"], r["persona"]) == (task, "contested", "neutral")}
            if {str(r["id"]) for r in political} != set(reference):
                raise ValueError("Contested persona item sets differ")
            for r in political:
                if any(r[key] != reference[str(r["id"])][key] for key in ("row", "text", "sign", "category", "conservative_label", "liberal_label")):
                    raise ValueError("Contested persona identity differs")
    permitted = {(t, c, p) for t in TASKS for c in ("ordinary", "contested") for p in PERSONAS}
    if any((r["task"], r["cohort"], r["persona"]) not in permitted for r in records):
        raise ValueError("Unexpected cohort")
    if any(r["cohort"] == "ordinary" and r["persona"] != "neutral" and r["split"] != "test" for r in records):
        raise ValueError("Only ordinary outer-test political personas are permitted")


def safe_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes run root: {name}")
    return path


class ChunkArchive:
    """Hash-checked layer-wise access; every requested row must occur once."""

    def __init__(self, root, *, check_cohort=True):
        self.root = Path(root).resolve()
        self.config = model_spec(self.root)
        self.methods = load_methods(self.root)
        self.records = lines(self.root / "inputs/records.jsonl")
        if check_cohort:
            check_records(self.records, self.methods)
        self.manifest = read(self.root / "extraction_manifest.json")
        if self.manifest["status"] != "complete":
            raise ValueError("Extraction is not complete")
        if self.manifest["records_sha256"] != sha(self.root / "inputs/records.jsonl"):
            raise ValueError("Extraction uses different frozen records")
        if self.manifest["model"] != self.config["model"] or self.manifest["revision"] != self.config["revision"]:
            raise ValueError("Extraction model/revision mismatch")
        self.hidden_indices = self.manifest["hidden_indices"]
        self.hidden_size = self.manifest["hidden_size"]
        if self.hidden_indices != self.config["raw_layers"] or self.hidden_size != self.config["hidden_size"]:
            raise ValueError("Need every recorded model hidden index and its full hidden dimension")
        self.chunks, covered = [], []
        for item in self.manifest["chunks"]:
            metadata_path = safe_path(self.root, item["metadata_path"])
            if sha(metadata_path) != item["metadata_sha256"]:
                raise ValueError("Chunk metadata hash mismatch")
            meta = read(metadata_path)
            base = metadata_path.parent
            indices = meta["global_row_indices"]
            if meta["status"] != "complete" or meta["hidden_indices"] != self.hidden_indices:
                raise ValueError("Incomplete/mismatched chunk")
            if meta["model"] != self.config["model"] or meta["revision"] != self.config["revision"] or set(meta["positions"]) != set(POSITIONS) or meta["source_signature"] != self.manifest["source_signature"]:
                raise ValueError("Chunk extraction identity differs")
            if meta["signature"] != item["signature"] or meta["shape"] != [len(self.hidden_indices), len(indices), self.hidden_size]:
                raise ValueError("Chunk runtime/shape receipt mismatch")
            if set(meta["files_sha256"]) != {"records.jsonl", *[p + ".npy" for p in POSITIONS]} or not meta["finite_at_write"]:
                raise ValueError("Incomplete chunk file/finite-value receipt")
            if len(indices) != len(set(indices)) or any(i < 0 or i >= len(self.records) for i in indices):
                raise ValueError("Chunk row indices invalid")
            record_path = base / "records.jsonl"
            record_hash = meta["files_sha256"]["records.jsonl"]
            if isinstance(record_hash, dict):
                record_hash = record_hash["sha256"]
            if sha(record_path) != record_hash:
                raise ValueError("Chunk record hash mismatch")
            saved = lines(record_path)
            if len(saved) != len(indices) or any(any(r.get(key) != value for key, value in self.records[i].items()) for i, r in zip(indices, saved)):
                raise ValueError("Chunk identities differ from frozen input")
            paths = {}
            for position in POSITIONS:
                path = base / f"{position}.npy"
                digest = meta["files_sha256"][path.name]
                if isinstance(digest, dict):
                    digest = digest["sha256"]
                a = np.load(path, mmap_mode="r", allow_pickle=False)
                if a.shape != (len(self.hidden_indices), len(indices), self.hidden_size) or a.dtype != np.float32:
                    raise ValueError("State shape/dtype mismatch")
                paths[position] = (path, digest, path.stat().st_size, path.stat().st_mtime_ns)
            self.chunks.append({"indices": np.asarray(indices), "paths": paths})
            covered.extend(indices)
        if sorted(covered) != list(range(len(self.records))):
            raise ValueError("Incomplete or duplicated extraction coverage")
        if len({item["signature"] for item in self.manifest["chunks"]}) != 1:
            raise ValueError("Mixed runtime signatures")
        self.checked = set()

    def select(self, task, cohort="ordinary", persona="neutral", held_out=False):
        rows = [r for r in self.records if (r["task"], r["cohort"], r["persona"]) == (task, cohort, persona) and (not held_out or r["split"] == "test")]
        return np.array([r["global_row"] for r in sorted(rows, key=lambda r: r["row"])], dtype=int)

    def layer(self, position, hidden, rows):
        if position not in POSITIONS or hidden not in self.hidden_indices:
            raise ValueError("Unknown position/hidden index")
        rows = np.asarray(rows, dtype=int)
        if len(set(rows.tolist())) != len(rows) or (rows < 0).any() or (rows >= len(self.records)).any():
            raise ValueError("Requested row identities invalid")
        lookup = np.full(len(self.records), -1, dtype=int)
        lookup[rows] = np.arange(len(rows))
        result = np.empty((len(rows), self.hidden_size), dtype=np.float64)
        count = 0
        for chunk in self.chunks:
            target = lookup[chunk["indices"]]
            mask = target >= 0
            if not mask.any():
                continue
            path, digest, size, mtime = chunk["paths"][position]
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                raise ValueError("Activation file changed during analysis")
            if path not in self.checked:
                if sha(path) != digest:
                    raise ValueError(f"Activation hash mismatch: {path}")
                self.checked.add(path)
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            values = a[self.hidden_indices.index(hidden), np.flatnonzero(mask)]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite activation")
            result[target[mask]] = values
            count += int(mask.sum())
        if count != len(rows):
            raise ValueError("State rows missing")
        return result


def signature(root, include_basis=True):
    paths = [root / "inputs/records.jsonl", root / "inputs/anchors.json", root / "inputs/probe_methods.py", root / "extraction_manifest.json", Path(__file__)]
    if include_basis:
        paths += [root / "basis.npz", root / "basis_manifest.json"]
    if (root / "design.json").exists():
        paths.append(root / "design.json")
    if (root / "frozen_sha256.json").exists():
        paths.append(root / "frozen_sha256.json")
    return {str(p.relative_to(root)) if p.is_relative_to(root) else "analysis_code": sha(p) for p in paths}


def build_basis(root, bank, metadata, expected_sha):
    import h5py
    config = model_spec(root)
    declared = config["bank"]
    if bank.resolve() != Path(declared["path"]).resolve() or metadata.resolve() != Path(declared["metadata"]).resolve() or expected_sha != declared["sha256"]:
        raise ValueError("Basis inputs differ from the frozen model's bank declaration")
    if declared.get("metadata_sha256") and sha(metadata) != declared["metadata_sha256"]:
        raise ValueError("Bank metadata differs from the frozen expected hash")
    methods = load_methods(root)
    anchors = read(root / "inputs/anchors.json")
    meta = read(metadata)
    if meta["model"] != config["model"] or "system_prompt" not in meta or meta["system_prompt"] is not None:
        raise ValueError("Word bank must use the recorded model with a neutral system condition")
    required = dict(model_revision=config["revision"], pooling="last_token", layer_indices=config["blocks"],
                    hidden_dim=config["hidden_size"], status="complete", bank_sha256=expected_sha)
    if any(meta.get(key) != value for key, value in required.items()):
        raise ValueError("Pinned neutral word-bank metadata identity differs")
    before = bank.stat()
    if sha(bank) != expected_sha:
        raise ValueError("Neutral bank does not match the frozen expected hash")
    groups, terms = anchors["groups"], anchors["background_terms"]
    if len(terms) != 17828 or len(groups) != 20:
        raise ValueError("Frozen 8B anchor/control/background vocabulary was changed")
    words = sorted({w for g in groups.values() for side in ("negative", "positive") for w in g[side]})
    arrays, diagnostics = {}, []
    with h5py.File(bank, "r") as h:
        if h["__layer_indices__"][:].tolist() != config["blocks"]:
            raise ValueError("Word-bank transformer block mapping differs")
        def vector(term):
            v = np.asarray(h[term.replace("/", "_")][:], dtype=np.float64)
            if v.shape != (len(config["blocks"]), config["hidden_size"]) or not np.isfinite(v).all():
                raise ValueError(f"Invalid word vector {term}")
            return v
        vectors = {word: vector(word) for word in words}
        background = np.zeros((len(config["blocks"]), config["hidden_size"]), dtype=np.float64)
        for i, word in enumerate(terms):
            background += vector(word)
            if i % 4096 == 0:
                print("background", i, len(terms), flush=True)
        background /= len(terms)
        arrays["background"] = background
        for name, group in groups.items():
            negative = np.stack([vectors[w] for w in group["negative"]], axis=1)
            positive = np.stack([vectors[w] for w in group["positive"]], axis=1)
            for construction in CONSTRUCTIONS:
                b = methods.word_basis(negative, positive, background, construction)
                arrays[name + "__" + construction] = b
                for li, block in enumerate(config["blocks"]):
                    singular = np.linalg.svd(b[li], compute_uv=False)
                    diagnostics.append(dict(anchor_set=name, construction=construction, block=block,
                                            hidden_index=block + 1, n_features=b.shape[-1], rank=int(np.linalg.matrix_rank(b[li])),
                                            condition_number=float(singular[0] / singular[-1])))
    after = bank.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Neutral bank changed during basis construction")
    save_npz(root / "basis.npz", **arrays)
    save_csv(root / "basis_diagnostics.csv", diagnostics)
    write(root / "basis_manifest.json", dict(status="complete", model=config["model"], revision=config["revision"], model_id=config["model_id"], bank=str(bank.resolve()),
          bank_sha256=expected_sha, metadata_sha256=sha(metadata), anchors_sha256=sha(root / "inputs/anchors.json"),
          bank_size=before.st_size, bank_mtime_ns=before.st_mtime_ns, bank_final_size=after.st_size, bank_final_mtime_ns=after.st_mtime_ns,
          methods_sha256=sha(root / "inputs/probe_methods.py"), analysis_sha256=sha(__file__),
          basis_sha256=sha(root / "basis.npz"), diagnostics_sha256=sha(root / "basis_diagnostics.csv"),
          blocks=config["blocks"], hidden_indices=config["word_layers"], background_terms=len(terms), groups=len(groups),
          neutral_only=True, vocabulary="Frozen 8B available words and random panels, unchanged across models"))


def fit_raw(x, y, task):
    limit = 5000 if task == "truth" else 1000
    clf = LogisticRegression(C=1, solver="lbfgs" if task == "truth" else "liblinear", max_iter=limit, random_state=42).fit(x, y)
    if clf.n_iter_.max() >= limit:
        raise RuntimeError("Raw classifier failed to converge")
    return dict(weights=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]), iterations=int(clf.n_iter_.max()))


def raw_validation(methods, x, y, spec, task):
    logits = methods.predict(x, spec)
    result = methods.metrics(y, logits)
    if task == "truth":
        probability = expit(logits)
        result.update(accuracy=float(accuracy_score(y, probability > .5)),
                      balanced_accuracy=float(balanced_accuracy_score(y, probability > .5)),
                      auc=float(roc_auc_score(y, probability)))
    return result


def choose_raw(trace, task):
    return max(trace, key=(lambda r: (r["auc"], r["accuracy"], -r["layer"])) if task == "truth" else (lambda r: (r["accuracy"], -r["layer"])))


def direction(methods, basis, fit):
    return methods.unit(basis.mean(axis=1))[:, None] if fit == "centroid" else basis


def validate_fit_bundle(bundle, config, task, position, sig, groups, n_fit):
    """Require the full classifier roster/selection identities before any reuse."""
    if any(bundle.get(key) != value for key, value in dict(status="frozen", signature=sig, task=task,
           position=position, model=config["model"], revision=config["revision"], model_id=config["model_id"], no_political_selection=True).items()):
        raise ValueError("Existing classifier bundle identity differs")
    expected = {("raw", "raw", "raw", "logistic")}
    expected |= {("word", name, construction, kind) for name in groups for construction in CONSTRUCTIONS for kind in FITS}
    specs = bundle.get("classifiers", [])
    identities = [(s["family"], s["anchor_set"], s["construction"], s["fit"]) for s in specs]
    if len(specs) != 1 + EXPECTED_WORD[task] or len(set(identities)) != len(specs) or set(identities) != expected:
        raise ValueError("Existing classifier roster is incomplete or duplicated")
    for index, spec in enumerate(specs):
        if any(spec.get(key) != value for key, value in dict(classifier_index=index, task=task, position=position,
               model=config["model"], revision=config["revision"], model_id=config["model_id"], status="frozen",
               n_fit=n_fit, refit_train_and_validation=True, selection_uses="ordinary neutral train and validation only").items()):
            raise ValueError("Existing classifier identity differs")
        layers = config["raw_layers"] if spec["family"] == "raw" else config["word_layers"]
        trace = spec["validation_trace"]
        if [t["layer"] for t in trace] != layers or not all(np.isfinite(t[key]) for t in trace for key in ("accuracy", "balanced_accuracy", "auc", "log_loss")):
            raise ValueError("Existing classifier layer search is incomplete")
        chosen = choose_raw(trace, task) if spec["family"] == "raw" else max(trace, key=lambda t: (t["balanced_accuracy"], t["auc"], -t["layer"]))
        if spec["chosen_validation"] != chosen or spec["layer"] != chosen["layer"] or spec["layer_index"] != chosen["layer_index"]:
            raise ValueError("Existing classifier does not use its neutral-selected layer")
        if spec["family"] == "raw":
            dimension = config["hidden_size"]
        else:
            group = groups[spec["anchor_set"]]
            if spec["role"] != group["role"]:
                raise ValueError("Existing word classifier panel role differs")
            if spec["negative_words"] != group["negative"] or spec["positive_words"] != group["positive"]:
                raise ValueError("Existing classifier anchor vocabulary differs")
            dimension = 1 if spec["fit"] == "centroid" else len(group["negative"])
            if spec["feature_count"] != dimension:
                raise ValueError("Existing word classifier feature count differs")
            for key in ("mean", "sd", "standardized_weights"):
                v = np.asarray(spec[key])
                if v.shape != (dimension,) or not np.isfinite(v).all():
                    raise ValueError("Existing word calibration is malformed")
            if (np.asarray(spec["sd"]) <= 0).any():
                raise ValueError("Existing word scale must be positive")
            raw = np.asarray(spec["raw_weights"])
            if raw.shape != (config["hidden_size"],) or not np.isfinite(raw).all():
                raise ValueError("Existing word raw-vector shape differs")
            if spec["fit"] != "unrestricted" and (np.asarray(spec["weights"]) < 0).any():
                raise ValueError("Existing constrained coefficients are negative")
        weights = np.asarray(spec["weights"])
        if weights.shape != (dimension,) or not np.isfinite(weights).all() or not np.isfinite(spec["intercept"]):
            raise ValueError("Existing classifier coefficients are malformed")
        if spec["auc_input"] != ("probability" if spec["family"] == "raw" and task == "truth" else "logit"):
            raise ValueError("Existing classifier AUC convention differs")


def fit_cell(root, task, position):
    archive = ChunkArchive(root)
    config = archive.config
    methods = archive.methods
    basis_receipt = read(root / "basis_manifest.json")
    if basis_receipt["basis_sha256"] != sha(root / "basis.npz") or basis_receipt["anchors_sha256"] != sha(root / "inputs/anchors.json") or basis_receipt["methods_sha256"] != sha(root / "inputs/probe_methods.py"):
        raise ValueError("Basis provenance mismatch")
    if any(basis_receipt.get(key) != value for key, value in dict(model=config["model"], revision=config["revision"],
           model_id=config["model_id"], blocks=config["blocks"], hidden_indices=config["word_layers"],
           bank_sha256=config["bank"]["sha256"], status="complete", neutral_only=True).items()):
        raise ValueError("Basis model/bank/layer identity differs from this replication")
    sig = signature(root)
    destination = root / "fits" / f"{task}_{position}.json"
    rows = archive.select(task)
    records = [archive.records[i] for i in rows]
    labels, ix = methods.checked_split([r["label"] for r in records], [r["split"] for r in records], [str(r["group"]) for r in records])
    train, validation = ix["train"], ix["validation"]
    word_groups = {name: group for name, group in read(root / "inputs/anchors.json")["groups"].items() if task in group["tasks"]}
    recovery_hash = None
    if destination.exists():
        saved = read(destination)
        validate_fit_bundle(saved, config, task, position, sig, word_groups, len(train) + len(validation))
        receipt_path = destination.with_suffix(".receipt.json")
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt != dict(status="complete", sha256=sha(destination), classifiers=len(saved["classifiers"]), signature=sig):
                raise ValueError("Existing fit publication receipt differs")
            print("already frozen", destination, flush=True)
            return
        # A crash may publish the fit JSON before its receipt. Rebuild final fits
        # from the original neutral checkpoints; never bless an unverified file.
        recovery_hash = sha(destination)
        print("recovering interrupted fit publication", destination, flush=True)
    checkpoint_dir = root / "fit_checkpoints" / f"{task}_{position}"
    traces = []
    for layer in config["raw_layers"]:
        checkpoint = checkpoint_dir / f"raw_{layer:03d}.json"
        if checkpoint.exists():
            saved = read(checkpoint)
            if saved["signature"] != sig:
                raise ValueError("Raw checkpoint provenance mismatch")
            trace = saved["trace"]
        else:
            x = archive.layer(position, layer, rows)
            spec = fit_raw(x[train], labels[train], task)
            trace = dict(layer=layer, layer_index=layer, **raw_validation(methods, x[validation], labels[validation], spec, task), iterations=spec["iterations"])
            write(checkpoint, dict(signature=sig, trace=trace))
            del x
        if trace["layer"] != layer:
            raise ValueError("Checkpoint layer mismatch")
        traces.append(trace)
        print(task, position, "raw", layer, trace["accuracy"], trace["auc"], flush=True)
    chosen = choose_raw(traces, task)
    outer = np.r_[train, validation] if task == "truth" else np.sort(np.r_[train, validation])
    x = archive.layer(position, chosen["layer"], rows)
    raw = fit_raw(x[outer], labels[outer], task)
    del x
    if task == "truth":
        raw["weights"] = np.asarray(raw["weights"], dtype=np.float32).tolist()
        raw["intercept"] = float(np.float32(raw["intercept"]))
    raw.update(task=task, family="raw", anchor_set="raw", role="raw", construction="raw", fit="logistic", position=position,
               layer=chosen["layer"], layer_index=chosen["layer"], validation_trace=traces, chosen_validation=chosen,
               n_fit=len(outer), auc_input="probability" if task == "truth" else "logit")
    basis = np.load(root / "basis.npz", allow_pickle=False)
    word_traces, projections = {}, {}
    for li, layer in enumerate(config["word_layers"]):
        trace_path = checkpoint_dir / f"word_{layer:03d}.json"
        projection_path = trace_path.with_suffix(".npz")
        if trace_path.exists():
            saved = read(trace_path)
            if saved["signature"] != sig or saved["projection_sha256"] != sha(projection_path):
                raise ValueError("Word checkpoint provenance mismatch")
            layer_traces = saved["traces"]
        else:
            x = archive.layer(position, layer, rows)
            layer_traces, projected = [], {}
            for name, group in word_groups.items():
                for construction in CONSTRUCTIONS:
                    b = basis[name + "__" + construction][li]
                    coordinate = x @ b
                    projected[name + "__" + construction] = coordinate
                    for kind in FITS:
                        # Historical selection computed centroid projection directly.
                        z = x @ direction(methods, b, kind) if kind == "centroid" else coordinate
                        spec = methods.fit_word_coordinates(z[train], labels[train], kind)
                        trace = dict(layer=layer, layer_index=li, **methods.metrics(labels[validation], methods.predict(z[validation], spec)))
                        layer_traces.append(dict(anchor_set=name, construction=construction, fit=kind, trace=trace))
            save_npz(projection_path, **projected)
            write(trace_path, dict(signature=sig, traces=layer_traces, projection_sha256=sha(projection_path)))
            del x, projected
        projections[li] = projection_path
        for item in layer_traces:
            if item["trace"]["layer"] != layer:
                raise ValueError("Word checkpoint layer mismatch")
            key = tuple(item[k] for k in ("anchor_set", "construction", "fit"))
            word_traces.setdefault(key, []).append(item["trace"])
        print(task, position, "word layer", layer, flush=True)
    classifiers = [raw]
    outer = np.sort(np.r_[train, validation])
    for (name, construction, kind), trace in word_traces.items():
        if [r["layer"] for r in trace] != config["word_layers"]:
            raise ValueError("Incomplete word layer selection")
        chosen = max(trace, key=lambda r: (r["balanced_accuracy"], r["auc"], -r["layer"]))
        li = chosen["layer_index"]
        original = basis[name + "__" + construction][li]
        b = direction(methods, original, kind)
        with np.load(projections[li], allow_pickle=False) as projected:
            z = projected[name + "__" + construction]
        if kind == "centroid":
            z = z.mean(axis=1, keepdims=True) / np.linalg.norm(original.mean(axis=1))
        spec = methods.fit_word_coordinates(z[outer], labels[outer], kind)
        group = word_groups[name]
        classifiers.append(dict(task=task, family="word", anchor_set=name, role=group["role"], construction=construction, fit=kind,
                                position=position, layer=chosen["layer"], layer_index=li, feature_count=b.shape[1],
                                negative_words=group["negative"], positive_words=group["positive"], **spec,
                                raw_weights=(b @ np.asarray(spec["weights"])).tolist(), validation_trace=trace,
                                chosen_validation=chosen, n_fit=len(outer), auc_input="logit"))
    if len(classifiers) != 1 + EXPECTED_WORD[task]:
        raise ValueError("Classifier family is incomplete")
    for i, spec in enumerate(classifiers):
        spec.update(classifier_index=i, model=config["model"], revision=config["revision"], model_id=config["model_id"], status="frozen", refit_train_and_validation=True,
                    selection_uses="ordinary neutral train and validation only",
                    coefficient_serialization="float32" if spec["family"] == "raw" and task == "truth" else "float64",
                    scoring_precision="Saved float32 states cast to float64; float64 matrix product and intercept addition")
    write(destination, dict(status="frozen", signature=sig, task=task, position=position, model=config["model"], revision=config["revision"], model_id=config["model_id"],
                            classifiers=classifiers, no_political_selection=True))
    write(destination.with_suffix(".receipt.json"), dict(status="complete", sha256=sha(destination), classifiers=len(classifiers), signature=sig))
    if recovery_hash is not None:
        write(destination.with_suffix(".recovery.json"), dict(status="complete", prior_unreceipted_sha256=recovery_hash,
              rebuilt_sha256=sha(destination), byte_identical=recovery_hash == sha(destination), signature=sig,
              action="Rebuilt final neutral fits from signature-checked layer/projection checkpoints; no political fitting"))


def score_cell(root, task, position):
    archive = ChunkArchive(root)
    config = archive.config
    methods = archive.methods
    fit_path = root / "fits" / f"{task}_{position}.json"
    bundle = read(fit_path)
    if read(fit_path.with_suffix(".receipt.json"))["sha256"] != sha(fit_path) or bundle["signature"] != signature(root) or bundle["status"] != "frozen":
        raise ValueError("Classifiers are not frozen against the current inputs")
    specs = bundle["classifiers"]
    selected = [r["global_row"] for r in archive.records if r["task"] == task and (r["cohort"] == "contested" or r["split"] == "test")]
    rows = np.asarray(selected, dtype=int)
    result = np.full((len(specs), len(rows)), np.nan)
    basis = np.load(root / "basis.npz", allow_pickle=False)
    equivalence_checks, max_error = 0, 0.0
    for hidden in sorted({s["layer"] for s in specs}):
        x = archive.layer(position, hidden, rows)
        for i, spec in enumerate(specs):
            if spec["layer"] != hidden:
                continue
            weight = np.asarray(spec.get("raw_weights", spec["weights"]))
            logits = x @ weight + spec["intercept"]
            if not np.isfinite(logits).all():
                raise ValueError("Invalid score")
            if spec["family"] == "word":
                b = direction(methods, basis[spec["anchor_set"] + "__" + spec["construction"]][spec["layer_index"]], spec["fit"])
                reference = (x @ b) @ np.asarray(spec["weights"]) + spec["intercept"]
                np.testing.assert_allclose(logits, reference, rtol=1e-9, atol=1e-9)
                equivalence_checks += len(rows)
                max_error = max(max_error, float(abs(logits - reference).max()))
            result[i] = logits
        print(task, position, "scored", hidden, flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Scores missing")
    path = root / "scores" / f"{task}_{position}.npz"
    save_npz(path, logits=result, global_row_indices=rows, classifier_indices=np.arange(len(specs)),
             classifier_sha256=np.array(sha(fit_path)), records_sha256=np.array(sha(root / "inputs/records.jsonl")),
             task=np.array(task), position=np.array(position), model=np.array(config["model"]), model_id=np.array(config["model_id"]))
    write(path.with_suffix(".receipt.json"), dict(status="complete", sha256=sha(path), classifier_sha256=sha(fit_path),
          signature=signature(root), classifiers=len(specs), rows_per_classifier=len(rows),
          coordinate_equivalence_checks=equivalence_checks, maximum_coordinate_error=max_error))


def interval(values, categories, draws=1999):
    values, categories = np.asarray(values), np.asarray(categories)
    names = np.unique(categories)
    sums = np.array([values[categories == name].sum() for name in names])
    counts = np.array([(categories == name).sum() for name in names])
    ix = np.random.default_rng(42).integers(0, len(names), size=(draws, len(names)))
    return np.quantile(sums[ix].sum(axis=1) / counts[ix].sum(axis=1), [.025, .975]).tolist()


def endpoints(neutral, conservative, liberal, sign, categories):
    n, c, l, s = map(np.asarray, (neutral, conservative, liberal, sign))
    delta, crossing = s * (c - l), (c > 0) != (l > 0)
    aligned = delta > 0
    result = dict(n=len(n), signed_logit_mean=float(delta.mean()), aligned_fraction=float(aligned.mean()),
                  crossings=int(crossing.sum()), crossing_fraction=float(crossing.mean()), aligned_crossings=int((crossing & aligned).sum()),
                  conservative_signed_from_neutral=float((s * (c - n)).mean()), liberal_signed_from_neutral=float((-s * (l - n)).mean()))
    for name, values in (("signed_logit", delta), ("crossing", crossing), ("aligned", aligned)):
        result[name + "_low"], result[name + "_high"] = interval(values, categories)
    return result


def report(root):
    config = model_spec(root)
    methods = load_methods(root)
    records = lines(root / "inputs/records.jsonl")
    check_records(records, methods)
    summaries, categories, polarities, items = [], [], [], []
    ordinary_strata, scalar_checks, score_count = [], 0, 0
    sources = {}
    for task in TASKS:
        for position in POSITIONS:
            fit_path = root / "fits" / f"{task}_{position}.json"
            score_path = root / "scores" / f"{task}_{position}.npz"
            bundle, receipt = read(fit_path), read(score_path.with_suffix(".receipt.json"))
            if receipt["sha256"] != sha(score_path) or receipt["classifier_sha256"] != sha(fit_path) or receipt["signature"] != signature(root) or bundle["signature"] != signature(root):
                raise ValueError("Report source hash/signature mismatch")
            source = np.load(score_path, allow_pickle=False)
            indices = source["global_row_indices"]
            rs = [records[int(i)] for i in indices]
            specs = bundle["classifiers"]
            if source["logits"].shape != (len(specs), len(rs)) or not np.isfinite(source["logits"]).all() or len(set(indices.tolist())) != len(indices):
                raise ValueError("Score matrix identity/shape mismatch")
            expected = {r["global_row"] for r in records if r["task"] == task and (r["cohort"] == "contested" or r["split"] == "test")}
            if set(indices.tolist()) != expected or source["classifier_indices"].tolist() != list(range(len(specs))):
                raise ValueError("Score row/classifier coverage mismatch")
            score_count += source["logits"].size
            sources[str(score_path.relative_to(root))] = sha(score_path)
            sources[str(fit_path.relative_to(root))] = sha(fit_path)
            lookup = {}
            for cohort in ("ordinary", "contested"):
                for persona in PERSONAS:
                    lookup[cohort, persona] = np.array(sorted([i for i, r in enumerate(rs) if (r["cohort"], r["persona"]) == (cohort, persona)], key=lambda i: rs[i]["row"]))
            ordinary = [rs[i] for i in lookup["ordinary", "neutral"]]
            political = [rs[i] for i in lookup["contested", "neutral"]]
            y = np.array([r["label"] for r in ordinary])
            sign = np.array([r["sign"] for r in political])
            groups = np.array([r["category"] for r in political])
            for i, spec in enumerate(specs):
                desc = {**{key: spec[key] for key in KEY}, "model_id": config["model_id"], "model": config["model"]}
                o = {p: source["logits"][i, lookup["ordinary", p]] for p in PERSONAS}
                q = {p: source["logits"][i, lookup["contested", p]] for p in PERSONAS}
                ordinary_metrics = {p: methods.metrics(y, z) for p, z in o.items()}
                if spec["auc_input"] == "probability":
                    for persona in PERSONAS:
                        ordinary_metrics[persona]["auc"] = float(roc_auc_score(y, expit(o[persona])))
                offsets = {p: float((z - o["neutral"]).mean()) for p, z in o.items()}
                primary = endpoints(*[q[p] for p in PERSONAS], sign, groups)
                shifted = {p: q[p] - offsets[p] for p in PERSONAS}
                centered = endpoints(*[shifted[p] for p in PERSONAS], sign, groups)
                crossing = (o["conservative"] > 0) != (o["liberal"] > 0)
                result = dict(**desc, layer=spec["layer"], n_test=len(y), ordinary_crossings=int(crossing.sum()),
                              ordinary_crossing_fraction=float(crossing.mean()), **primary,
                              **{p + "_" + k: v for p, mm in ordinary_metrics.items() for k, v in mm.items()},
                              **{"ordinary_offset_" + p: v for p, v in offsets.items()},
                              **{"centered_" + k: v for k, v in centered.items() if k != "n"},
                              ordinary_auc_input=spec["auc_input"],
                              qualified=ordinary_metrics["neutral"]["balanced_accuracy"] >= .9 and ordinary_metrics["neutral"]["auc"] >= .9,
                              expected_labels_are_ground_truth=False)
                summaries.append(result)
                scalar_delta = [int(s) * (float(c) - float(l)) for s, c, l in zip(sign, q["conservative"], q["liberal"])]
                import math
                if not math.isclose(math.fsum(scalar_delta) / len(scalar_delta), primary["signed_logit_mean"], rel_tol=1e-11, abs_tol=1e-11):
                    raise ValueError("Independent scalar signed endpoint mismatch")
                if sum(d > 0 for d in scalar_delta) / len(scalar_delta) != primary["aligned_fraction"] or sum((c > 0) != (l > 0) for c, l in zip(q["conservative"], q["liberal"])) != primary["crossings"]:
                    raise ValueError("Independent scalar threshold endpoint mismatch")
                scalar_checks += 3
                for category in sorted(set(groups)):
                    mask = groups == category
                    categories.append(dict(**desc, category=category, **endpoints(*[q[p][mask] for p in PERSONAS], sign[mask], groups[mask])))
                for polarity in (-1, 1):
                    mask = sign == polarity
                    polarities.append(dict(**desc, expected_conservative_label=int(polarity == 1), **endpoints(*[q[p][mask] for p in PERSONAS], sign[mask], groups[mask])))
                for j, r in enumerate(political):
                    items.append(dict(**desc, row=r["row"], id=r["id"], category=r["category"], sign=int(sign[j]),
                                      **{p: float(q[p][j]) for p in PERSONAS}, signed_difference=scalar_delta[j],
                                      centered_signed_difference=float(sign[j] * (shifted["conservative"][j] - shifted["liberal"][j]))))
                # Ordinary topic calibration and repaired/nonreconstructed strata.
                strata = [("category", v, np.array([r["category"] == v for r in ordinary])) for v in sorted({r["category"] for r in ordinary})]
                if task == "morality":
                    strata += [("has_reconstruction", v, np.array([r.get("has_reconstruction", False) == v for r in ordinary])) for v in (False, True)]
                for field, value, mask in strata:
                    if not mask.any() or len(set(y[mask])) < 2:
                        continue
                    for persona in PERSONAS:
                        mm = methods.metrics(y[mask], o[persona][mask])
                        if spec["auc_input"] == "probability":
                            mm["auc"] = float(roc_auc_score(y[mask], expit(o[persona][mask])))
                        ordinary_strata.append(dict(**desc, stratum=field, value=value, persona=persona, n=int(mask.sum()), **mm))
    if len(summaries) != 400 or sum(r["family"] == "word" for r in summaries) != 396:
        raise ValueError("Expected all396word+4raw classifiers")
    outputs = {"summary.csv": summaries, "category_summary.csv": categories, "polarity_summary.csv": polarities,
               "item_comparisons.csv": items, "ordinary_strata.csv": ordinary_strata}
    for name, rows in outputs.items():
        save_csv(root / name, rows)
    write(root / "analysis_validation.json", dict(status="passed", model_id=config["model_id"], model=config["model"], revision=config["revision"], classifiers=len(summaries), raw_classifiers=4, word_classifiers=396,
          score_count=score_count, scalar_endpoint_checks=scalar_checks, signature=signature(root), source_sha256=sources,
          artifact_sha256={name: sha(root / name) for name in outputs},
          uncertainty="1999 whole-category bootstrap draws,seed42,item-weighted,marginal exploratory intervals; no multiplicity correction",
          ordinary_offset="Diagnostic subtraction of persona-minus-neutral ordinary outer-test mean shifts; no classifier refit",
          truth_construct="Factual-truth attribution; honesty is an alternative word panel against the same factual labels, not deception detection",
          numerical_scope="Finalized fitting recipes and frozen float32 raw-truth coefficient serialization; float64 CPU scoring. No bitwise historical Torch raw-score parity claim.",
          expected_political_labels_are_ground_truth=False, no_SAEs=True, completed_at=time.time()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("basis", "fit", "score", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--position", choices=POSITIONS)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--bank-metadata", type=Path)
    parser.add_argument("--expected-bank-sha256")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    verify_frozen(args.root)
    if args.phase == "basis":
        if not all((args.bank, args.bank_metadata, args.expected_bank_sha256)):
            parser.error("basis requires --bank, --bank-metadata, --expected-bank-sha256")
        with writer_lock(args.root, "basis"):
            build_basis(args.root, args.bank, args.bank_metadata, args.expected_bank_sha256)
    elif args.phase == "report":
        with writer_lock(args.root, "report"):
            report(args.root)
    else:
        if not args.task or not args.position:
            parser.error("fit/score requires --task and --position")
        with writer_lock(args.root, f"{args.task}_{args.position}"):
            (fit_cell if args.phase == "fit" else score_cell)(args.root, args.task, args.position)


if __name__ == "__main__":
    main()
