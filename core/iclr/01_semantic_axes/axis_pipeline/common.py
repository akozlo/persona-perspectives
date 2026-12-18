"""Input contracts and provenance shared by extraction and CPU analysis."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOLINGS = {"lt": "last_token", "fmp": "full_mean_pool", "nsmp": "no_sys_mean_pool"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def environment():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "h5py", "pyarrow", "torch", "transformers", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def inputs(config_path):
    config = json.loads(Path(config_path).read_text())
    axes = json.loads((ROOT / "inputs/axes.json").read_text())["axes"]
    terms = json.loads((ROOT / "inputs/terms.json").read_text())
    if len(axes) != 33 or any(len(a["pairs"]) != 10 for a in axes):
        raise ValueError("Expected 33 axes with ten anchor pairs each")
    for field in ("name", "raw_name"):
        if len({a[field] for a in axes}) != len(axes):
            raise ValueError(f"Duplicate axis {field}")
    if any(a["sign"] not in (-1, 1) for a in axes):
        raise ValueError("Axis signs must be +1 or -1")
    names = [r["term"] for r in terms]
    if len(set(names)) != len(names) or len({key(t) for t in names}) != len(names):
        raise ValueError("Duplicate terms or HDF5 key collisions")
    anchors = {t for a in axes for pair in a["pairs"] for t in pair}
    if not anchors.issubset(names):
        raise ValueError(f"Missing anchors: {anchors - set(names)}")
    scope = config.get("vocabulary_scope", "full")
    if scope not in ("full", "anchors"):
        raise ValueError("vocabulary_scope must be full or anchors")
    if scope == "anchors":
        terms = [r for r in terms if r["term"] in anchors]
    if not config["layers"] or len(set(config["layers"])) != len(config["layers"]):
        raise ValueError("Layers must be nonempty and unique")
    if any(not isinstance(x, int) or x < 0 for x in config["layers"]):
        raise ValueError("Layers must be nonnegative block indices")
    if set(config["personas"]) != {"baseline", "liberal", "conservative", "helpful"}:
        raise ValueError("This analysis requires all four persona conditions")
    if config["personas"]["baseline"] is not None:
        raise ValueError("Baseline must omit the system block")
    if not config["poolings"] or any(p not in POOLINGS for p in config["poolings"]):
        raise ValueError("Invalid pooling")
    return config, axes, terms


def key(term):
    return term.replace("/", "_")


def bank_paths(bank_dir, persona, pooling):
    suffix = "" if persona == "baseline" else f"_sys-{persona}"
    root = Path(bank_dir)
    return (root / f"features{suffix}_{pooling}.h5",
            root / f"metadata{suffix}_{pooling}.json")


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Nonfinite or zero-norm vector")
    return values / norms


def code_hashes():
    return {str(p.relative_to(ROOT)): sha256(p)
            for p in sorted(ROOT.rglob("*.py")) if "tests" not in p.parts}
