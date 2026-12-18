#!/usr/bin/env python3
"""Portable entry point for the core figures."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify():
    records = read("release_manifest.json")["files"]
    errors = [name for name, digest in records.items()
              if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
    if errors:
        raise SystemExit("Missing or altered release inputs:\n" + "\n".join(errors))
    print(f"Verified {len(records)} source, data, font and reference files.", flush=True)


def compare(paths, strict=False):
    import fitz
    import numpy as np
    records = []
    for name in paths:
        target, reference = ROOT / name, ROOT / "reference_figures" / Path(name).relative_to("final_figures")
        if not target.is_file():
            raise RuntimeError(f"The build did not produce {name}")
        with fitz.open(target) as actual, fitz.open(reference) as expected:
            if len(actual) != len(expected):
                raise RuntimeError(f"Page count differs: {name}")
            checks = []
            for index, (a, b) in enumerate(zip(actual, expected)):
                if a.rect != b.rect:
                    raise RuntimeError(f"Page dimensions differ: {name}, page {index + 1}")
                pa, pb = a.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False), b.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                exact = (pa.width, pa.height, pa.samples) == (pb.width, pb.height, pb.samples)
                if a.get_text() != b.get_text():
                    raise RuntimeError(f"PDF text differs: {name}, page {index + 1}")
                fonts_a = sorted((f[1], f[2], f[3]) for f in a.get_fonts())
                fonts_b = sorted((f[1], f[2], f[3]) for f in b.get_fonts())
                if fonts_a != fonts_b:
                    raise RuntimeError(f"Embedded PDF fonts differ: {name}, page {index + 1}")
                spans = lambda page: [s for block in page.get_text('dict')['blocks'] for line in block.get('lines', []) for s in line['spans']]
                sa, sb = spans(a), spans(b)
                if len(sa) != len(sb) or any(x['text'] != y['text'] or abs(x['size'] - y['size']) > .001 for x, y in zip(sa, sb)):
                    raise RuntimeError(f"PDF text sizes/content differ: {name}, page {index + 1}")
                displacement = max((abs(u-v) for x,y in zip(sa,sb) for u,v in zip(x['bbox'],y['bbox'])), default=0)
                pixels_a, pixels_b = [np.frombuffer(p.samples, np.uint8).astype(float) for p in [pa, pb]]
                mae = float(np.mean(abs(pixels_a - pixels_b)))
                # PyPI/Conda FreeType builds can move tick labels fractionally even
                # at the same Matplotlib version. Require the same text/fonts and
                # tightly bounded visual/layout differences, not silent acceptance.
                if (strict and not exact) or displacement > 1.25 or mae > 2.0:
                    raise RuntimeError(f"Reference comparison failed: {name}, page {index + 1}; max text displacement={displacement:.3g}pt, raster MAE={mae:.3g}/255, exact={exact}")
                checks.append({"page": index + 1, "raster_exact": exact,
                               "max_text_displacement_pt": displacement, "mean_absolute_pixel_error_255": mae})
            records.append({"file": name, "pages": len(actual), "sha256": sha(target), "checks": checks})
    return records


def figures(selected, check, strict=False):
    verify()
    config = read("figure_tasks.json")
    tasks = config["tasks"]
    if selected:
        unknown = set(selected) - {task["id"] for task in tasks}
        if unknown:
            raise SystemExit("Unknown figure group: " + ", ".join(sorted(unknown)))
        tasks = [task for task in tasks if task["id"] in selected]
    for name in ["final_figures/final_appendix", "working_figures/supplementary_files", "validation"]:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    environment.pop("PYTHONPATH", None)
    results = []
    for task in tasks:
        print("Building " + task["id"], flush=True)
        if task.get("kind") == "authored_asset":
            for source, target in task["copies"]:
                (ROOT / target).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / source, ROOT / target)
        else:
            subprocess.run([sys.executable, *task["command"]], cwd=ROOT, env=environment, check=True)
        if check:
            results.extend(compare(task["outputs"], strict))
    (ROOT / "validation" / "figure_build.json").write_text(json.dumps({
        "status": "passed", "comparison": ("exact page rasters at 108 dpi" if strict else "exact text/fonts/sizes; text displacement <=1.25pt; raster MAE <=2.0/255 at 108 dpi") if check else "not requested",
        "tasks": [task["id"] for task in tasks], "pdfs": results,
        "boundary": "Rebuilt from bundled scientific intermediates; no model inference or training. The conceptual schematic is an authored asset."
    }, indent=2) + "\n", encoding="utf-8")
    verify()
    print("Figure build finished. Open final_figures/ and validation/figure_build.json.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("verify", help="Check every immutable source and input against SHA-256")
    commands.add_parser("inventory", help="List exact current figure targets and computation boundaries")
    render = commands.add_parser("figures", help="Rebuild current figures on CPU from bundled results")
    render.add_argument("--only", nargs="+", help="Figure group identifiers from inventory")
    render.add_argument("--no-compare", action="store_true", help="Allow other library versions; skip exact reference-raster comparison")
    render.add_argument("--strict-raster", action="store_true", help="Require pixel-identical pages (also requires the original FreeType build)")
    commands.add_parser("compute", help="Full scientific computation workflow (see compute.py --help)")
    args, rest = parser.parse_known_args()
    if args.command == "compute":
        subprocess.run([sys.executable, str(ROOT / "compute.py"), *rest], cwd=ROOT, check=True)
    elif rest:
        parser.error("unrecognized arguments: " + " ".join(rest))
    elif args.command == "verify":
        verify()
    elif args.command == "inventory":
        print(json.dumps(read("figure_tasks.json"), indent=2))
    else:
        figures(getattr(args, "only", None), not getattr(args, "no_compare", False), getattr(args, "strict_raster", False))


if __name__ == "__main__":
    main()
