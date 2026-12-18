#!/usr/bin/env python3
"""Train the adopted CBOW comparison and export fresh combined-depth inputs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scientific":
    ROOT = ROOT.parent
INPUTS = ROOT / "scientific/inputs/static"
MODELS = ["llama31_8b", "llama31_70b", "ministral3_8b", "ministral3_14b",
          "qwen3_8b", "qwen3_32b", "gemma3_4b", "gemma3_27b"]
LABELS = ["Llama 3.1 8B", "Llama 3.1 70B", "Ministral 3 8B", "Ministral 3 14B",
          "Qwen 3 8B", "Qwen 3 32B", "Gemma 3 4B", "Gemma 3 27B"]
DEPTHS = [32, 80, 34, 40, 36, 64, 34, 62]
SIDES = ["liberal", "conservative"]
SEEDS = [20260918, 20260919, 20260920]


def read(p):
    return json.loads(Path(p).read_text())


def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


class Sequences:
    """Keep the prepared corpus unit boundaries; split only at 10,000 tokens."""
    def __init__(self, path):
        self.path = Path(path)

    def __iter__(self):
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                words = line.split()
                if not words:
                    raise ValueError("Empty training unit")
                for start in range(0, len(words), 10000):
                    yield words[start:start + 10000]


def axes_from_vectors(vectors, terms, definitions):
    lookup = {term: i for i, term in enumerate(terms)}
    axes = []
    for axis in definitions:
        positive = np.asarray([vectors[lookup[p]] for p, _ in axis["pairs"]], dtype=float)
        negative = np.asarray([vectors[lookup[n]] for _, n in axis["pairs"]], dtype=float)
        value = (positive - negative).mean(axis=0) * axis["sign"]
        norm = np.linalg.norm(value, axis=-1, keepdims=True)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Degenerate CBOW axis: " + axis["name"])
        axes.append(value / norm)
    axes = np.array(axes)
    return axes, axes @ axes.T


def train(args):
    # Gensim 4.3.3 is isolated from the NumPy 2 figure environment.
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec
    import gensim
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Run with PYTHONHASHSEED=0, as in the documented command.")
    expected = read(INPUTS / "corpora.json")
    definitions = read(INPUTS / "definitions.json")
    if len(definitions) != 33 or sum(len(a["pairs"]) for a in definitions) != 1153:
        raise ValueError("Unexpected frozen CBOW definitions")
    terms = sorted({t for axis in definitions for pair in axis["pairs"] for t in pair})
    tasks = [(seed, side) for seed in SEEDS for side in SIDES]
    chosen = range(6) if args.task is None else [args.task]
    for task in chosen:
        seed, side = tasks[task]
        corpus = args.corpus_dir / (side + "_combined.txt")
        if not corpus.is_file():
            raise FileNotFoundError(f"Provide the documented external input: {corpus}")
        digest = sha(corpus)
        if digest != expected[side]["sha256"]:
            raise ValueError("Corpus differs from the adopted experiment: " + side)
        config = {"corpus_sha256": digest, "definitions_sha256": sha(INPUTS / "definitions.json"),
                  "side": side, "seed": seed, "workers": args.workers,
                  "gensim": gensim.__version__, "numpy": np.__version__,
                  "implementation_sha256": sha(Path(__file__)),
                  "checkpoint_epoch": 5, "schedule_epochs": 10}
        out = args.work / "static" / f"{side}_{seed}"
        if (out / "complete.json").exists():
            receipt = read(out / "complete.json")
            if receipt["configuration"] != config or receipt["matrix_sha256"] != sha(out / "checkpoint5.npz"):
                raise ValueError("Existing static run has different inputs/settings; use a new work directory")
            print(f"Already complete: {side}, seed {seed}", flush=True)
            continue
        if out.exists():
            prior = out / "configuration.json"
            if prior.exists() and read(prior) != config:
                raise ValueError("Incomplete static run has different settings; use a new work directory")
            if not prior.exists() and any(out.iterdir()):
                raise ValueError("Unidentified partial static run; preserve it and use a new work directory")
            attempts = args.work / "static/attempts"
            attempts.mkdir(parents=True, exist_ok=True)
            out.rename(attempts / f"{out.name}-{time.time_ns()}")
            print(f"Preserved incomplete {side}, seed {seed}; restarting that fit.", flush=True)
        out.mkdir(parents=True, exist_ok=False)
        dump(out / "configuration.json", config)
        model = Word2Vec(vector_size=300, window=4, sg=0, hs=0, negative=10, ns_exponent=.75,
                         min_count=5, sample=1e-4, cbow_mean=1, shrink_windows=True,
                         batch_words=10000, workers=args.workers, epochs=10,
                         alpha=.025, min_alpha=.0001, seed=seed)
        model.build_vocab(corpus_iterable=Sequences(corpus))
        if model.corpus_total_words != expected[side]["tokens"] or len(model.wv) != expected[side]["vocabulary_min5"]:
            raise ValueError("Prepared corpus vocabulary/token counts differ")
        if not all(term in model.wv for term in terms):
            raise ValueError("A frozen CBOW anchor is absent from this vocabulary")

        class Checkpoint(CallbackAny2Vec):
            epoch = 0

            def on_epoch_end(self, fitted):
                self.epoch += 1
                print(f"{side}, seed {seed}: epoch {self.epoch}/10", flush=True)
                if self.epoch == 5:
                    indices = [fitted.wv.key_to_index[t] for t in terms]
                    vectors = fitted.wv.vectors[indices] + fitted.syn1neg[indices]
                    axes, matrix = axes_from_vectors(vectors, terms, definitions)
                    np.savez_compressed(out / "checkpoint5.npz", axes=axes, axis_cosine=matrix,
                                        names=[a["name"] for a in definitions], seed=seed, side=side)
                    if args.save_model:
                        fitted.save(str(out / "checkpoint5.model"))

        callback = Checkpoint()
        trained = model.train(corpus_iterable=Sequences(corpus), total_words=model.corpus_total_words,
                              epochs=10, start_alpha=.025, end_alpha=.0001, callbacks=[callback])
        if callback.epoch != 10 or trained[1] != expected[side]["tokens"] * 10:
            raise ValueError("Training did not complete the ten-epoch schedule")
        dump(out / "complete.json", {"status": "complete", "configuration": config,
             "matrix_sha256": sha(out / "checkpoint5.npz"), "raw_tokens": int(trained[1]),
             "selected_state": "epoch 5 within the ten-epoch learning-rate schedule"})


def csvout(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def export(args):
    cbow = []
    names = None
    for seed in SEEDS:
        sides = []
        for side in SIDES:
            folder = args.work / "static" / f"{side}_{seed}"
            receipt = read(folder / "complete.json")
            if sha(folder / "checkpoint5.npz") != receipt["matrix_sha256"]:
                raise ValueError("Altered CBOW result")
            with np.load(folder / "checkpoint5.npz") as data:
                names = data["names"].tolist() if names is None else names
                if data["names"].tolist() != names:
                    raise ValueError("Axis order mismatch")
                sides.append(data["axis_cosine"])
        cbow.append(sides[0] - sides[1])
    cbow_difference = np.mean(cbow, axis=0)
    triangular = np.tril_indices(33, -1)
    differences, layers = [], []
    refs = np.array([4, 8, 12, 16, 20, 24, 28])
    for tag in MODELS:
        # The adopted depth figure uses the earlier anchor-only extraction for
        # six models. Full-bank extraction changes BF16 batch numerics; it is
        # not interchangeable with that historical input cohort.
        with np.load(args.work / "depth_geometry" / (tag + ".npz")) as data:
            if data["names"].tolist() != names:
                raise ValueError("LLM and CBOW axis names differ")
            np.testing.assert_array_equal(data["reference_layers"], refs)
            personas = data["personas"].tolist()
            differences.append(data["axis_cosine"][personas.index("liberal")] - data["axis_cosine"][personas.index("conservative")])
            layers.append(data["layers"].tolist())
    differences = np.asarray(differences)
    pair_i, pair_j = np.tril_indices(8, -1)
    pairs, values = [], []
    for index in range(7):
        vectors = np.array([d[index][triangular] for d in differences] + [cbow_difference[triangular]])
        matrix = np.corrcoef(vectors)
        if not np.isfinite(matrix).all():
            raise ValueError("Undefined model correlation")
        pairs.append(matrix[pair_i, pair_j])
        values.append(matrix[-1, :-1])
    pairs, values = np.array(pairs), np.array(values)
    percentages = refs / 32 * 100
    out = args.work / "main_figures/outputs/model_alignment_depth_20260925"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "plot_data.npz", depth_percent=percentages, cbow=values,
                        llm_pairs=pairs, pair_i=pair_i, pair_j=pair_j,
                        arithmetic_mean=pairs.mean(axis=1), model_tags=MODELS)
    csvout(out / "cbow_by_depth.csv", [dict(model=tag, label=LABELS[i], matched_depth_percent=float(depth),
           actual_block=layers[i][d], total_blocks=DEPTHS[i], actual_block_depth_percent=100 * layers[i][d] / DEPTHS[i],
           pearson_r=float(values[d, i])) for d, depth in enumerate(percentages) for i, tag in enumerate(MODELS)])
    csvout(out / "llm_pairs_by_depth.csv", [dict(model_a=MODELS[i], model_b=MODELS[j], matched_depth_percent=float(depth),
           block_a=layers[i][d], block_b=layers[j][d], pearson_r=float(pairs[d, k]))
           for d, depth in enumerate(percentages) for k, (i, j) in enumerate(zip(pair_i, pair_j))])
    csvout(out / "llm_mean_by_depth.csv", [dict(matched_depth_percent=float(depth), llm_pairs=28,
           arithmetic_mean_r=float(pairs[d].mean()), minimum_r=float(pairs[d].min()), maximum_r=float(pairs[d].max()))
           for d, depth in enumerate(percentages)])
    root = args.work / "main_figures"
    dump(out / "completion_review.json", {"status": "fresh_computation_numeric_complete",
         "artifacts": {p.relative_to(root).as_posix(): sha(p) for p in out.iterdir() if p.suffix in {".csv", ".npz"}},
         "method": "528 unique edges; within-seed CBOW cosines, then mean liberal-conservative differences"})
    print("Exported fresh combined-depth inputs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--corpus-dir", type=Path, required=True)
    training.add_argument("--work", type=Path, required=True)
    training.add_argument("--task", type=int, choices=range(6))
    training.add_argument("--workers", type=int, default=8)
    training.add_argument("--save-model", action="store_true")
    exporting = sub.add_parser("export")
    exporting.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work = args.work.resolve()
    train(args) if args.command == "train" else export(args)


if __name__ == "__main__":
    main()
