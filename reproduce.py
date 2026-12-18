"""Offline reproduction of the figures and numerical checks in Persona Perspectives."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ENV = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MPLBACKEND="Agg",
    PYTHONDONTWRITEBYTECODE="1",
)


def run(*args, cwd=ROOT):
    print("+ python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=cwd, env=ENV)


def check():
    import csv
    import re
    import hashlib
    import fitz

    for line in (ROOT / "checksums.txt").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    run("run.py", "verify", cwd=ROOT / "core")
    run("scientific/tests.py", cwd=ROOT / "core")
    words = ROOT / "data/words"

    def records(name):
        with (words / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    catalogue = records("catalogue.csv")
    assert len(catalogue) == 19222 and sum(r["eligible"] == "True" for r in catalogue) == 9493
    assert len(records("llm_pairs.csv")) == 330 and len(records("word2vec_pairs.csv")) == 1153
    for cohort in ["main", "appendix"]:
        assert len(json.loads((words / f"steering_{cohort}.json").read_text())) == 1000
    with (ROOT / "data/neutral_answers.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = re.match(r"""^\s*[*"'_`]*(yes|no)\b""", row["answer"], re.I)
            assert int(row["reference_label"]) == (-1 if m is None else int(m[1].lower() == "yes"))
    paper = fitz.open(ROOT / "paper/persona-perspectives.pdf")
    assert len(paper) == 32 and "Austin C. Kozlowski conceived" in paper[10].get_text()
    run("analysis/probes.py")
    run("analysis/big5.py")
    run("analysis/exclusion.py")


def figures():
    import fitz
    import numpy as np

    # Isolate generated files from the hash-checked core inputs.
    core = BUILD / "core"
    manifest = json.loads((ROOT / "core/release_manifest.json").read_text())
    for name in [*manifest["files"], "release_manifest.json"]:
        (core / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "core" / name, core / name)
    run("run.py", "figures", cwd=core)
    for n in ("7", "A5", "A7", "A10"):
        run("analysis/figure" + n + ".py")
    dest = BUILD / "figures"
    dest.mkdir(exist_ok=True)
    pages = 0
    for ref in sorted((ROOT / "paper/figures").glob("*.pdf")):
        src = next((core / "final_figures").rglob(ref.name), None)
        for prefix, name in [
            ("probe_training", "figure7"),
            ("big5", ref.stem),
            ("axis_exclusion", "figureA7"),
            ("probe_depth", "figureA10"),
        ]:
            if ref.stem.startswith(prefix):
                src = BUILD / (name + ".pdf")
        if not src:
            raise FileNotFoundError(ref.name)
        with fitz.open(ref) as expected, fitz.open(src) as actual:
            assert len(expected) == len(actual)
            for p, q in zip(expected, actual):
                assert p.get_text() == q.get_text(), ref.name
                x, y = [np.frombuffer(page.get_pixmap().samples, dtype=np.uint8) for page in (p, q)]
                assert np.abs(x.astype(float) - y).mean() <= 2, ref.name
                pages += 1
        shutil.copyfile(src, dest / ref.name)
    assert pages == 19
    print("All 19 figure pages checked against paper/figures. See build/figures.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "figures", "refit", "qap", "all"])
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    if args.command in ("check", "all"):
        check()
    if args.command in ("figures", "all"):
        figures()
    if args.command in ("refit", "all"):
        for family in ("word", "sae"):
            run("analysis/probes.py", "--refit", family)
    if args.command in ("qap", "all"):
        run("analysis/exclusion.py", "--full")
