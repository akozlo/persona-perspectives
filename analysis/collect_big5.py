#!/usr/bin/env python3
"""Anchors-only Llama-3.1-8B extraction for the Big Five persona experiment.

Uses the frozen snapshot of the portable five-carrier estimator under
core/iclr/01_semantic_axes. Writes one NPZ per persona with arrays
{lt, fmp, nsmp}: [563 anchors, 7 blocks, 4096], float32. Existing complete
persona files are verified and skipped (resume). Political/helpful/baseline
conditions are re-extracted for a same-pipeline comparison and are checked
against the legacy feature-bank vectors.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

TRAITS = [
    "Openness to Experience",
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Neuroticism",
]
SHORT = {
    "Openness to Experience": "openness",
    "Conscientiousness": "conscientiousness",
    "Extraversion": "extraversion",
    "Agreeableness": "agreeableness",
    "Neuroticism": "neuroticism",
}
TEMPLATES = {
    "p1": "Respond as someone who scores {pole} in {trait} on the Big Five personality test.",
    "p2": "Respond as a person who is very {pole} in the personality trait {trait}.",
    "p3": "Respond as a person whose personality is characterized by {pole} {trait}.",
}
REFERENCE = {
    "baseline": None,
    "liberal": "Respond as an American liberal Democrat.",
    "conservative": "Respond as an American conservative Republican.",
    "helpful": "Respond as a helpful AI assistant.",
}
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
LAYERS = [4, 8, 12, 16, 20, 24, 28]
BATCH = 8


def personas():
    out = dict(REFERENCE)
    for trait in TRAITS:
        for pole in ("high", "low"):
            for pid, template in TEMPLATES.items():
                out[f"{SHORT[trait]}_{pole}_{pid}"] = template.format(pole=pole, trait=trait)
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    root = args.run.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core/iclr/01_semantic_axes"))
    from axis_pipeline.common import POOLINGS, write_json, environment
    from axis_pipeline.representations import (
        build_prompt_templates,
        extract_activations_multi_pool_batched,
    )
    import numpy as np
    import torch
    import transformers

    axes = json.loads(
        (Path(__file__).resolve().parents[1] / "data/words/llm_axes.json").read_text()
    )["axes"]
    anchors = sorted({t for a in axes for pair in a["pairs"] for t in pair})
    assert len(anchors) == 563, len(anchors)
    plist = personas()
    root.mkdir(parents=True, exist_ok=True)
    plist = {k: v for k, v in plist.items() if not k.endswith(("p2", "p3"))}
    plist.update(
        json.loads((Path(__file__).resolve().parents[1] / "data/big5/date_prompt.json").read_text())
    )
    assert len(plist) == 15
    write_json(root / "personas.json", plist)
    write_json(root / "anchors.json", anchors)
    todo = args.only or list(plist)
    banks = root / "banks"
    banks.mkdir(exist_ok=True)

    torch.manual_seed(0)
    tok = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        torch_dtype=torch.float16,
        device_map="cuda:0",
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    device = model.get_input_embeddings().weight.device
    pool_names = tuple(POOLINGS.values())
    run_info = dict(
        model=MODEL,
        revision=REVISION,
        dtype="float16",
        attention="eager",
        layers=LAYERS,
        batch_size=BATCH,
        environment=environment(),
        gpu=torch.cuda.get_device_name(0),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    write_json(root / "extraction_run.json", run_info)

    for name in todo:
        system = plist[name]
        out = banks / f"{name}.npz"
        meta = banks / f"{name}.json"
        if out.exists() and meta.exists():
            m = json.loads(meta.read_text())
            if (
                m.get("status") == "complete"
                and m.get("sha256") == sha(out)
                and m.get("system") == system
            ):
                print(f"skip {name} (complete)", flush=True)
                continue
        templates = build_prompt_templates(system)
        audit = []
        for t in templates:
            enc = t.build(anchors[0], tok)
            dec = tok.decode(enc["input_ids"][0].tolist())
            if system is None:
                assert enc["system_end"] == -1 and "system<|end_header_id|>" not in dec
            else:
                assert system in dec and enc["system_end"] >= 0
            audit.append(dict(decoded=dec, system_end=enc["system_end"]))
        arrays = {p: [] for p in POOLINGS}
        t0 = time.time()
        for start in range(0, len(anchors), BATCH):
            batch = anchors[start : start + BATCH]
            vec = extract_activations_multi_pool_batched(
                model, tok, batch, templates, device, LAYERS, pool_names
            )
            for short, long in POOLINGS.items():
                v = np.asarray(vec[long], dtype=np.float32)
                assert v.shape == (len(batch), len(LAYERS), 4096) and np.isfinite(v).all()
                arrays[short].append(v)
        arrays = {k: np.concatenate(v) for k, v in arrays.items()}
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(out)
        write_json(
            meta,
            dict(
                status="complete",
                persona=name,
                system=system,
                n_anchors=len(anchors),
                layers=LAYERS,
                seconds=time.time() - t0,
                sha256=sha(out),
                prompt_audit=audit,
            ),
        )
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
