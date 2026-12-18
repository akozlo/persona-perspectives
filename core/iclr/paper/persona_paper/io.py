"""Small explicit provenance helpers shared by paper commands."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def paper_root():
    return Path(__file__).resolve().parent.parent


def default_root():
    """A source checkout uses the research root; a standalone copy uses itself."""
    here = paper_root()
    if (here.parent / "bundle_manifest.json").exists():
        return here
    candidate = here.parent.parent
    return candidate if (candidate / "AGENTS.md").exists() else here
