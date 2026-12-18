#!/usr/bin/env python3
"""Standalone entry point; run with --help for extraction and CPU analysis."""
import argparse
from pathlib import Path

from axis_pipeline.common import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Build axes, cosines and projections from saved banks")
    extract = commands.add_parser("extract", help="Extract new banks from a pinned model revision")
    for command in (analyze, extract):
        command.add_argument("--config", type=Path, default=ROOT / "configs/llama31_8b.json")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--poolings", nargs="+", choices=["lt", "fmp", "nsmp"])
    analyze.add_argument("--bank-dir", type=Path, required=True)
    analyze.add_argument("--layers", nargs="+", type=int)
    analyze.add_argument("--chunk-size", type=int, default=256)
    analyze.add_argument("--include-stops", action="store_true")
    analyze.add_argument("--include-bigrams", action="store_true", help="Historical mixed-vocabulary projections; anchors always remain complete")
    subset = commands.add_parser("unigram-subset", help="Filter a verified saved run and recompute projection correlations, retaining all axes")
    subset.add_argument("--source", type=Path, required=True)
    subset.add_argument("--output", type=Path, required=True)
    extract.add_argument("--revision", help="Exact model/tokenizer commit SHA; overrides config")
    extract.add_argument("--personas", nargs="+", choices=["baseline", "liberal", "conservative", "helpful"])
    extract.add_argument("--device", default="auto")
    extract.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "unigram-subset":
        from axis_pipeline.subset import unigram_subset
        unigram_subset(**args)
        return
    args["config_path"] = args.pop("config")
    if command == "analyze":
        from axis_pipeline.analysis import analyze as run
    else:
        from axis_pipeline.extraction import extract as run
    run(**args)


if __name__ == "__main__":
    main()
