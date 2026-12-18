"""Export a small, inspectable release without banks, checkpoints, or credentials."""
import json
from pathlib import Path
import shutil

from .io import paper_root, sha256, write_json

MODULES = ("01_semantic_axes", "02_semantic_steering", "03_multimodel_steering")
OMIT_DIRS = {"__pycache__", ".pytest_cache", ".git", ".venv", "runs", "vendor", "build", "dist"}
SOURCE_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".sbatch", ".sh"}


def export(destination):
    """Copy code and declared figure data, never recursively copy research outputs."""
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"Bundle destination already exists: {target}")
    source = paper_root()
    if target == source or source in target.parents:
        raise ValueError("Place the bundle outside the source paper directory")
    target.mkdir(parents=True)
    copied = []
    roots = [(source, target / "paper", True)]
    for name in MODULES:
        module = source.parent / name
        if module.is_dir():
            roots.append((module, target / name, False))
    for origin, dest, paper in roots:
        for path in sorted(origin.rglob("*")):
            rel = path.relative_to(origin)
            if any(part in OMIT_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if not path.is_file() or path.is_symlink():
                continue
            if paper:
                include = (path.suffix in SOURCE_SUFFIXES or path.name == ".gitignore" or rel.parts[0] == "data" or "assets" in rel.parts
                           or ("fixtures" in rel.parts and path.suffix in {".npz", ".npy"}))
            else:
                include = path.suffix in SOURCE_SUFFIXES or path.name == ".gitignore"
            if not include:
                continue
            output = dest / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
            copied.append(output)
    readme = target / "README.md"
    readme.write_text("# Persona Perspectives reproducibility bundle\n\n"
        "Start in `paper/README.md`. CPU figure replay uses bundled compact data and Jost fonts.\n\n"
        "```bash\npython -m pip install -r paper/requirements.txt\n"
        "python paper/run.py verify\npython paper/run.py figures\n"
        "python paper/run.py figures --mode supplement\n```\n\n"
        "GPU workflows are separate, explicit commands; figure rendering never starts inference.\n"
        "The manifest covers every included source and data file. Large banks/model weights and private credentials are excluded.\n")
    copied.append(readme)
    manifest = {str(path.relative_to(target)): sha256(path) for path in copied}
    write_json(target / "bundle_manifest.json", {"schema_version": 1, "files": manifest})
    # Check the copy, not just its source.
    for relative, expected in manifest.items():
        if sha256(target / relative) != expected:
            raise ValueError(f"Bundle hash mismatch: {relative}")
    return {"path": str(target), "files": len(manifest),
            "bytes": sum(path.stat().st_size for path in copied)}


def verify(root=None):
    base = Path(root) if root else paper_root().parent
    manifest_path = base / "bundle_manifest.json"
    if not manifest_path.exists():
        base = Path(root) if root is not None else paper_root()
        manifest_path = base / "data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("No bundle or data manifest; finish data export before verification")
    manifest = json.loads(manifest_path.read_text())
    failures = []
    for relative, expected in manifest["files"].items():
        path = base / relative
        if not path.is_file() or sha256(path) != expected:
            failures.append(relative)
    if failures:
        raise ValueError("Missing or altered bundle files: " + ", ".join(failures))
    return {"status": "passed", "files_checked": len(manifest["files"]), "manifest": str(manifest_path)}
