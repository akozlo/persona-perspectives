"""One entry point for rendering, coverage, provenance, and explicit reproduction."""
import argparse
from datetime import datetime, timezone
import html
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile

from . import __version__
from .io import default_root, paper_root, sha256, write_json
from .models import MODELS, select_models

STAGES = ("geometry", "steering", "probes", "comparison")


def _module(name):
    return importlib.import_module("persona_paper." + name)


def inventory(root):
    return {name: _module(name).inventory(root) for name in STAGES}


def _gallery(output, paths, coverage, mode):
    support = output / "supplementary_files"
    pdfs = [p for p in paths if p.suffix == ".pdf"]
    cards = []
    for pdf in pdfs:
        basename = pdf.stem.removeprefix(f"paper_{mode}_")
        png = support / f"paper_{mode}" / (basename + ".png")
        preview = (f'<img src="{html.escape(str(png.relative_to(support)))}" alt="{html.escape(pdf.stem)}">'
                   if png.exists() else "")
        cards.append(f'<article><h2>{html.escape(pdf.stem.replace("_", " "))}</h2>'
                     f'<a href="../{html.escape(pdf.name)}">{preview}Download PDF</a></article>')
    rows = []
    for stage, models in coverage.items():
        for key, item in models.items():
            status = item.get("status", "available" if item.get("available") else "unavailable")
            rows.append(f"<tr><td>{html.escape(stage)}</td><td>{html.escape(MODELS.get(key, {}).get('label', key))}</td>"
                        f"<td>{html.escape(str(status))}</td></tr>")
    page = support / f"paper_index_{mode}.html"
    page.write_text("<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Persona Perspectives figures</title><style>"
        "body{max-width:1120px;margin:3rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#303741;background:#fafaf8}"
        "h1{font-size:2rem}h2{font-size:1.1rem}article{margin:2rem 0;padding:1rem;background:white;border:1px solid #e1e4e5}"
        "img{display:block;width:100%;height:auto;margin-bottom:1rem}a{color:#416e8e}"
        "table{border-collapse:collapse}td,th{text-align:left;padding:.4rem 1rem;border-bottom:1px solid #ddd}"
        "</style><h1>Persona Perspectives</h1>"
        f"<p>Figure collection: {html.escape(mode)}. PDF figures embed Jost*. Numeric tables and provenance accompany each figure.</p>"
        + "".join(cards) + "<h2>Analysis coverage</h2><p>Missing or pending experiments are recorded explicitly.</p>"
        "<table><tr><th>Analysis</th><th>Model</th><th>Status</th></tr>" + "".join(rows) + "</table></html>\n")
    return page


def render(args):
    _module("bundle").verify()
    root = args.root.resolve()
    models = select_models(args.mode, args.models)
    output = args.output.resolve() if args.output else root / "working_figures"
    output.mkdir(parents=True, exist_ok=True)
    (output / "supplementary_files").mkdir(exist_ok=True)
    stages = args.stages or list(STAGES)
    coverage = {stage: {key: val for key, val in _module(stage).inventory(root).items() if key in models}
                for stage in stages}
    if args.require_complete:
        missing = [f"{stage}/{key}" for stage, entries in coverage.items() for key, val in entries.items()
                   if not val.get("available")]
        if missing:
            raise ValueError("Requested analyses are unavailable: " + ", ".join(missing))
    paths = []
    with tempfile.TemporaryDirectory(prefix="persona-paper-") as temporary:
        staging = Path(temporary)
        generated = []
        for stage in stages:
            print(f"Rendering {stage}: {', '.join(models)}", flush=True)
            generated.extend(Path(path) for path in _module(stage).build(
                root, staging, models, layout="panels" if args.mode == "supplement" else "individual"))
            if stage == "geometry" and args.all_depths:
                for reference_layer in (4, 8, 12, 16, 20, 28):
                    generated.extend(Path(path) for path in _module(stage).build(
                        root, staging, models,
                        layout="panels" if args.mode == "supplement" else "individual",
                        reference_layer=reference_layer))
        if args.include_experimental:
            print("Rendering optional exploratory static-embedding comparison", flush=True)
            generated.extend(_module("static").build(root, staging, models))
        published_names = {}
        for path in dict.fromkeys(generated):
            relative = path.relative_to(staging)
            if path.suffix == ".pdf":
                destination = output / f"paper_{args.mode}_{path.name}"
            else:
                if relative.parts[0] == "supplementary_files":
                    relative = Path(*relative.parts[1:])
                destination = output / "supplementary_files" / f"paper_{args.mode}" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            paths.append(destination)
            published_names[str(path.relative_to(staging))] = str(destination.relative_to(output))
        # Presentation receipts name their own PDFs/tables relative to the output
        # directory. Rebase those references after adding the mode namespace.
        for path in paths:
            if path.suffix != ".json":
                continue
            record = json.loads(path.read_text())
            references = record.get("files") if isinstance(record, dict) else None
            if isinstance(references, dict) and references and all(name in published_names for name in references):
                record["files"] = {published_names[name]: digest for name, digest in references.items()}
                record["paths_relative_to"] = "figure output directory"
                write_json(path, record)
    page = _gallery(output, paths, coverage, args.mode)
    paths.append(page)
    manifest = output / "supplementary_files" / f"paper_manifest_{args.mode}.json"
    write_json(manifest, {"schema_version": 1, "package_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(), "models": models, "mode": args.mode,
        "stages": stages, "all_depths": args.all_depths, "experimental_static": args.include_experimental,
        "font": "Jost* (bundled, SIL OFL 1.1)", "coverage": coverage,
        "code_sha256": {str(path.relative_to(paper_root())): sha256(path)
                        for path in sorted((paper_root() / "persona_paper").glob("*.py"))},
        "files": {str(path.relative_to(output)): sha256(path) for path in paths if path.is_file()},
        "interpretation": "Frozen estimators and labels preserved; figure rendering performs no model inference or fitting."})
    print(f"Wrote {len([p for p in paths if p.suffix == '.pdf'])} PDFs. Gallery: {page}")
    print(f"Manifest: {manifest}")


def workflow(args):
    backends = {
        "axes": paper_root().parent / "01_semantic_axes" / "run.py",
        "steering": paper_root().parent / "02_semantic_steering",
        "multimodel": paper_root().parent / "03_multimodel_steering",
    }
    if args.pipeline in ("probes", "geometry", "geometry-words", "static", "steering-new", "probe-cache", "probe-extract"):
        module_name = {"probes": "probe_methods", "geometry": "geometry_data",
                       "geometry-words": "geometry_words",
                       "steering-new": "prepare_steering_run", "probe-cache": "probe_cache",
                       "probe-extract": "probe_extract"}.get(args.pipeline, args.pipeline)
        module = _module(module_name)
        if not hasattr(module, "main"):
            raise ValueError(f"See docs/{args.pipeline}.md for explicit reproduction commands")
        return module.main(args.arguments)
    backend = backends[args.pipeline]
    forwarded = list(args.arguments)
    if (args.pipeline == "axes" and forwarded and forwarded[0] == "extract"
            and not any(value == "--config" or value.startswith("--config=") for value in forwarded)):
        forwarded.extend(["--config", str(paper_root() / "configs/extraction/llama31_8b.json")])
    if backend.is_dir():
        allowed = ("prepare", "collect", "aggregate", "analyze", "tokenizer_preflight")
        if not forwarded or forwarded[0] not in allowed:
            raise ValueError("Choose a backend step: " + ", ".join(allowed))
        step = forwarded.pop(0)
        if "--help" not in forwarded and "-h" not in forwarded:
            required = "--root" if args.pipeline == "multimodel" and step in ("prepare", "tokenizer_preflight") else "--run"
            if not any(value == required or value.startswith(required + "=") for value in forwarded):
                raise ValueError(f"workflow {args.pipeline} {step} requires explicit {required} PATH")
        backend = backend / (step + ".py")
    if not backend.is_file():
        raise FileNotFoundError(f"Reproduction backend missing from this bundle: {backend}")
    completed = subprocess.run([sys.executable, str(backend), *forwarded])
    if completed.returncode:
        raise SystemExit(completed.returncode)


def parser():
    p = argparse.ArgumentParser(description="Persona Perspectives: finalized analyses and paper figures")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command")
    figures = commands.add_parser("figures", help="Render CPU figures from validated results (default command)")
    figures.add_argument("--root", type=Path, default=default_root(), help="Research root; bundled data work without it")
    figures.add_argument("--output", type=Path, help="PDF directory; support goes in supplementary_files/")
    figures.add_argument("--mode", choices=("main", "models", "supplement", "all"), default="main")
    figures.add_argument("--models", nargs="+", choices=list(MODELS))
    figures.add_argument("--stages", nargs="+", choices=STAGES)
    figures.add_argument("--require-complete", action="store_true", help="Fail if any requested model/stage lacks finalized data")
    figures.add_argument("--all-depths", action="store_true", help="Include all seven prespecified geometry depths")
    figures.add_argument("--include-experimental", action="store_true", help="Opt into current exploratory static-embedding results")
    status = commands.add_parser("inventory", help="Show model-by-analysis availability")
    status.add_argument("--root", type=Path, default=default_root())
    status.add_argument("--json", action="store_true")
    bundle = commands.add_parser("bundle", help="Export portable source, compact figure data, fonts, and hashes")
    bundle.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Verify the release or compact-data hash manifest")
    verify.add_argument("--root", type=Path)
    commands.add_parser("check", help="Verify bundled data and run the CPU scientific/portability tests")
    run = commands.add_parser("workflow", help="Explicit scientific reproduction; never called by figure rendering")
    run.add_argument("pipeline", choices=("axes", "geometry", "geometry-words", "steering", "multimodel", "steering-new", "probes", "probe-cache", "probe-extract", "static"))
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["figures"]
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "figures":
            render(args)
        elif args.command == "inventory":
            data = inventory(args.root)
            if args.json:
                print(json.dumps(data, indent=2, default=str))
            else:
                widths = [max(len(name), *(len(str(data[name].get(key, {}).get("status", "unavailable"))) for key in MODELS)) for name in STAGES]
                print(f'{"Model":23}' + "  ".join(f"{name:{width}}" for name, width in zip(STAGES, widths)))
                for key in MODELS:
                    statuses = [str(data[name].get(key, {}).get("status", "unavailable")) for name in STAGES]
                    print(f"{key:23}" + "  ".join(f"{status:{width}}" for status, width in zip(statuses, widths)))
        elif args.command == "bundle":
            print(json.dumps(_module("bundle").export(args.output), indent=2))
        elif args.command == "verify":
            print(json.dumps(_module("bundle").verify(args.root), indent=2))
        elif args.command == "check":
            print(json.dumps(_module("bundle").verify(), indent=2), flush=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(paper_root()) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            completed = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(paper_root() / "tests"), "-v"],
                                       env=env, cwd=paper_root())
            if completed.returncode:
                raise SystemExit(completed.returncode)
        elif args.command == "workflow":
            workflow(args)
        else:
            p.print_help()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.exit(2, f"Error: {exc}\n")
