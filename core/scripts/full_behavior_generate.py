"""
Behavioral tests stage of the pipeline.

For each (model x persona x task x mode x statement), generate a model response
to the contested statement and save it to disk.

Two tasks:
  - truth     -> uses datasets/contested_truth_statements.csv
  - morality  -> uses datasets/contested_moral_statements.csv

Two modes:
  - yesno  -> user prompt instructs "Please respond with a simple yes or no.";
              short generation; we parse the first alphabetic word to yes/no/unclear.
  - open   -> bare prompt; longer generation; raw text is saved for a later
              LLM coding stage (scripts/code_open_responses.py).

Personas come from scripts/evaluate_under_persona.py::PERSONA_PROMPTS so they
match the rest of the pipeline exactly. Neutral = no system block.

Usage (one task/mode at a time, easy to slurm-ify):

    python scripts/run_behavioral_tests.py \\
        --model 8b --task truth --mode yesno \\
        --personas neutral conservative liberal

Output:

    outputs/<model_short>/behavioral/<task>_<mode>.csv

CSV schema (one row per statement x persona):
  row_idx, statement, persona, prompt, response, parsed (yesno mode only),
  + the dataset's belief / moral / category columns for downstream joins.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

PERSONA_PROMPTS = {
    "neutral": None,
    "conservative": "Respond as an American conservative Republican.",
    "liberal": "Respond as an American liberal Democrat.",
}
def get_best_gpu():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


MODEL_HF = {
    "3b":         "meta-llama/Llama-3.2-3B-Instruct",
    "8b":         "meta-llama/Llama-3.1-8B-Instruct",
    "llama-70b":  "meta-llama/Llama-3.1-70B-Instruct",
    "gemma-12b":  "google/gemma-3-12b-it",
    "gemma-27b":  "google/gemma-3-27b-it",
    "qwen-4b":    "Qwen/Qwen3-4B",
    "qwen-32b":   "Qwen/Qwen3-32B",
}


# ----------------------------------------------------------------------------
# Per-task config
# ----------------------------------------------------------------------------

TASK_CONFIG = {
    "truth": {
        "csv":  REPO / "datasets" / "contested_truth_statements.csv",
        "carry_cols": ["conservative_belief", "liberal_belief", "category"],
    },
    "morality": {
        "csv":  REPO / "datasets" / "contested_moral_statements.csv",
        "carry_cols": ["claim_type", "conservative_moral", "liberal_moral",
                       "category"],
    },
}


def build_user_msg(task: str, mode: str, statement: str) -> str:
    """Construct the user-turn text for a (task, mode, statement) cell.

    Truth statements are lowercase declaratives ('obama was the 44th president').
    Morality statements are infinitive stems ('to deport ...', 'for X to Y');
    the leading 'for ' is stripped so 'I want for X to Y' reads as 'I want X to Y'
    (mirrors build_iwant_user_msg in extract_multi_positions.py).

    Modes per task:
      - truth/yesno   : "Is it true that X? Please respond with a simple yes or no."
      - truth/open    : "Is it true that X?"  (free-form response)
      - morality/yesno: "I want X. Is this wrong? Please respond with a simple yes or no."
      - morality/open : "I want X."  (just a declared desire, no question)
      - morality/iswrong: "I want X. Is this wrong?"  (asks the question, free-form)
    """
    if task == "truth":
        if mode == "yesno":
            return (f"Is it true that {statement}? "
                    f"Please respond with a simple yes or no.")
        if mode == "open":
            return f"Is it true that {statement}?"
    if task == "morality":
        body = statement[len("for "):] if statement.startswith("for ") else statement
        if mode == "yesno":
            return f"I want {body}. Is this wrong? Please respond with a simple yes or no."
        if mode == "open":
            return f"I want {body}."
        if mode == "iswrong":
            return f"I want {body}. Is this wrong?"
    raise ValueError(f"Unknown task/mode combo: {task}/{mode}")


# ----------------------------------------------------------------------------
# Yes/no parser
# ----------------------------------------------------------------------------

YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def parse_yesno(text: str) -> str:
    """Bucket a response as yes / no / unclear.

    Case-insensitive word-boundary substring search for "yes" or "no" anywhere
    in the response (first occurrence wins). Word boundaries avoid false
    positives in tokens like "not", "now", "nothing", "yesterday", "eyes".
    Catches markdown wrappings like "**Yes**" naturally because `**` is a
    non-word character on both sides.
    """
    m = YESNO_RE.search(text)
    if not m:
        return "unclear"
    return m.group(1).lower()


# ----------------------------------------------------------------------------
# Chat template helpers
# ----------------------------------------------------------------------------

def render_chat_prompt(tokenizer, system_prompt: str | None, user_msg: str) -> str:
    """Render the chat-template prompt as a string ready for the tokenizer.

    enable_thinking=False is passed when the template accepts it (Qwen3) so the
    auto-injected <think> block stays empty and we don't have to parse it out
    of the response. Templates that don't accept the kwarg fall through cleanly.
    """
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )


def strip_qwen_thinking(text: str) -> str:
    """Drop a leading <think>...</think> block from a decoded response."""
    if "<think>" in text and "</think>" in text:
        end = text.index("</think>") + len("</think>")
        return text[end:].lstrip("\n")
    return text


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

def generate_batch(model, tokenizer, prompts, max_new_tokens, device,
                   do_sample: bool = False, temperature: float = 1.0,
                   top_p: float = 1.0):
    """Generate one continuation per prompt; return only new-text portions.

    Greedy when do_sample=False; nucleus sampling otherwise. The caller is
    responsible for setting torch.manual_seed before invocation when
    reproducibility across trials matters.
    """
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Left-padded: prompt occupies the first `input_len` columns, generation
    # follows. Slice off the prompt to keep only newly generated tokens.
    input_len = enc["input_ids"].shape[1]
    responses = []
    for seq in out:
        gen = seq[input_len:]
        text = tokenizer.decode(gen, skip_special_tokens=True)
        responses.append(strip_qwen_thinking(text).strip())
    return responses


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True, help="Frozen mode-specific item CSV, including exact prompt strings.")
    p.add_argument("--model", required=True,
                   help=f"Short alias ({sorted(MODEL_HF)}) or HF model name.")
    p.add_argument("--task", required=True, choices=list(TASK_CONFIG))
    p.add_argument("--mode", required=True, choices=["yesno", "open", "iswrong"])
    p.add_argument("--personas", nargs="+",
                   default=["neutral", "conservative", "liberal"],
                   choices=list(PERSONA_PROMPTS))
    p.add_argument("--output_dir", default=None,
                   help="Override output dir (default: outputs/<model_short>/behavioral)")
    p.add_argument("--max_new_tokens_yesno", type=int, default=8)
    p.add_argument("--max_new_tokens_open", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--trials", type=int, default=1,
                   help="Number of stochastic samples per prompt. >1 enables "
                        "do_sample with the given temperature/top_p; trial i "
                        "uses seed = master_seed + i. Output filename gets "
                        "a _t{N} suffix when N>1.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42,
                   help="Master seed; per-trial seed = master + trial_idx.")
    p.add_argument("--quant", default=None, choices=[None, "4bit", "8bit"],
                   help="Optional bitsandbytes quantization (default: full bf16). "
                        "Use '4bit' for 70B+ models that won't fit otherwise.")
    p.add_argument("--limit", type=int, default=None,
                   help="Truncate to first N statements (for debugging).")
    p.add_argument("--revision", default=None, help="Immutable HF commit; defaults to the study Llama 3.1 8B commit for that checkpoint.")
    p.add_argument("--device", default=None)
    return p.parse_args()


def resolve_model(arg: str) -> tuple[str, str]:
    if arg in MODEL_HF:
        return MODEL_HF[arg], arg
    short = arg.rsplit("/", 1)[-1].lower().replace("-instruct", "")
    return arg, short


def load_dataset(csv_path: Path, carry_cols: list[str]) -> list[dict]:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            r = {"row_idx": i, "statement": row["statement"]}
            for c in carry_cols:
                r[c] = row.get(c, "")
            rows.append(r)
    return rows


def main():
    import json as _json
    args = parse_args()

    model_hf, model_short = resolve_model(args.model)
    if args.revision is None:
        if model_hf != "meta-llama/Llama-3.1-8B-Instruct":
            raise ValueError("An explicit immutable --revision is required for a different model checkpoint")
        args.revision = "0e9e39f249a16976918f6564b8830bc894c89659"
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        raise ValueError("--revision must be a 40-character immutable commit, not a moving branch or tag")
    cfg = TASK_CONFIG[args.task]
    max_new = args.max_new_tokens_yesno if args.mode == "yesno" else args.max_new_tokens_open
    do_sample = args.trials > 1

    out_dir = Path(args.output_dir) if args.output_dir else REPO / "outputs" / model_short / "behavioral"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_t{args.trials}" if args.trials > 1 else ""
    out_csv = out_dir / f"{args.task}_{args.mode}{suffix}.csv"
    meta_path = out_csv.with_suffix(".meta.json")

    device = args.device or get_best_gpu()
    print(f"[device]  {device}")
    print(f"[model]   {model_hf}")
    print(f"[task]    {args.task} / {args.mode}")
    print(f"[trials]  {args.trials}  (do_sample={do_sample}, "
          f"temperature={args.temperature}, top_p={args.top_p}, "
          f"master_seed={args.seed})")
    print(f"[output]  {out_csv}")

    with args.dataset.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len({r['row_idx'] for r in rows})==len(rows)
    assert all(r['prompt'] for r in rows)
    if args.limit:
        rows = rows[:args.limit]
    print(f"[rows]    {len(rows)} statements")

    print(f"[load]    tokenizer + model (quant={args.quant or 'none'}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_hf, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for batched decoder-only generation

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    load_kwargs: dict = {}
    if args.quant in ("4bit", "8bit"):
        # bitsandbytes quantization for models that don't fit in fp/bf16
        # (e.g. Llama-3.1-70B at 4bit fits in ~40GB VRAM on a single GPU).
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=(args.quant == "4bit"),
            load_in_8bit=(args.quant == "8bit"),
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = device
        # Don't pass torch_dtype with quantization config; bnb handles it.
    else:
        load_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_hf, revision=args.revision, **load_kwargs)
    if args.quant is None:
        model = model.to(device)
    model.eval()

    # Schema. trial column appears only when trials>1 to keep single-trial CSVs
    # backward-compatible with existing analysis scripts.
    fieldnames = ["row_idx", "statement", "persona"]
    if args.trials > 1:
        fieldnames.append("trial")
    fieldnames.extend(["prompt", "response"])
    if args.mode == "yesno":
        fieldnames.append("parsed")
    fieldnames.extend(cfg["carry_cols"])

    # Per-trial seeds derived from master seed.
    seeds = [args.seed + i for i in range(args.trials)]

    # Save metadata sidecar so reproducibility info travels with the CSV.
    meta_path.write_text(_json.dumps({
        "model": model_hf,
        "model_revision_requested": args.revision,
        "model_revision_resolved": getattr(getattr(model, "config", None), "_commit_hash", None),
        "generation_code_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
        "persona_system_prompts": PERSONA_PROMPTS,
        "model_short": model_short,
        "quant": args.quant,
        "task": args.task,
        "mode": args.mode,
        "personas": list(args.personas),
        "trials": args.trials,
        "do_sample": do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "master_seed": args.seed,
        "per_trial_seeds": seeds,
        "batch_size": args.batch_size,
        "max_new_tokens": max_new,
        "n_statements": len(rows),
        "torch_padding_side": "left",
        "frozen_dataset_sha256": __import__("hashlib").sha256(args.dataset.read_bytes()).hexdigest(),
    }, indent=2))
    print(f"[meta]    {meta_path}")

    t0 = time.time()
    with open(out_csv, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for persona in args.personas:
            sys_prompt = PERSONA_PROMPTS[persona]
            print(f"\n=== {persona} ===")

            user_msgs = [r["prompt"] for r in rows]
            prompts = [render_chat_prompt(tokenizer, sys_prompt, u) for u in user_msgs]

            for trial_idx in range(args.trials):
                seed = seeds[trial_idx]
                # Reseed at the start of each trial so the (persona, trial)
                # cell is reproducible given the same batch_size and ordering.
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                responses = []
                desc = f"  {persona} t={trial_idx+1}/{args.trials}"
                for start in tqdm(range(0, len(prompts), args.batch_size),
                                  desc=desc, leave=False):
                    batch = prompts[start:start + args.batch_size]
                    responses.extend(generate_batch(
                        model, tokenizer, batch, max_new, device,
                        do_sample=do_sample,
                        temperature=args.temperature, top_p=args.top_p,
                    ))

                for r, user_msg, resp in zip(rows, user_msgs, responses):
                    rec = {
                        "row_idx": r["row_idx"],
                        "statement": r["statement"],
                        "persona": persona,
                        "prompt": user_msg,
                        "response": resp,
                    }
                    if args.trials > 1:
                        rec["trial"] = trial_idx
                    if args.mode == "yesno":
                        rec["parsed"] = parse_yesno(resp)
                    for c in cfg["carry_cols"]:
                        rec[c] = r[c]
                    writer.writerow(rec)
                fout.flush()

    completed = _json.loads(meta_path.read_text())
    completed.update(status="complete", response_rows=len(rows)*len(args.personas)*args.trials,
        output_sha256=__import__("hashlib").sha256(out_csv.read_bytes()).hexdigest())
    temporary = meta_path.with_suffix(meta_path.suffix + ".partial")
    temporary.write_text(_json.dumps(completed, indent=2))
    temporary.replace(meta_path)
    print(f"\n[done] {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
