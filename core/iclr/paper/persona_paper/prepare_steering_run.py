"""Create a fresh run from a validated, portable frozen steering design.

Usage: python -m persona_paper.prepare_steering_run --source SOURCE --run NEW
This copies design inputs only: collection outputs are never copied or resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source: Path, run: Path) -> Path:
    """Validate before creating a new destination; preserve the frozen design."""
    source, run = Path(source).resolve(), Path(run).resolve()
    if run.exists():
        raise FileExistsError(f"Fresh steering destination already exists: {run}")
    design_path = source / "design.json"
    design = json.loads(design_path.read_text())
    recipe_manifest = source.parent / "manifest.json"
    if recipe_manifest.exists():
        recorded = json.loads(recipe_manifest.read_text()).get("recipes", {}).get(source.name)
        if recorded is not None and sha(design_path) != recorded["design_sha256"]:
            raise ValueError("Frozen design differs from the exported historical validation receipt")
    names = design["inputs_sha256"]
    for name, expected in names.items():
        path = (source / name).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Frozen input path escapes source directory: {name}")
        if sha(path) != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    # Runtime aliases are embedded in each all-33 design. Top-ten source uses
    # the separate original collector and also remains a valid clone source.
    run.mkdir(parents=True)
    for name in names:
        destination = run / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination)
    shutil.copy2(design_path, run / "design.json")
    (run / "replication_origin.json").write_text(json.dumps({
        "source_design_sha256": sha(design_path),
        "source_run": str(source),
        "status": "prepared_only",
        "original_design_preserved": True,
        "fresh_collection_required": True,
        "collector": "03_multimodel_steering" if "model_tag" in design else "02_semantic_steering",
        "inputs_sha256": names,
    }, indent=2) + "\n")
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    print(prepare(args.source, args.run))


if __name__ == "__main__":
    main()
