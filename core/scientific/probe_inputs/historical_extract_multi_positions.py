"""Extract residual-stream activations at multiple named positions across
several prompt structures and three persona conditions.

Three CSV families are supported:

  * Truth stems (`contested_truth_statements.csv`) — use --structures
    statement istrue.
  * Moral stems (`contested_moral_statements.csv`) — use --structures
    iwant iswrong.
  * First-person moral declaratives (Hendrycks ETHICS commonsense,
    `datasets/hendrycks_ethics/train.csv`) — use --structures
    statement iswrongthat.

For each (statement, persona) cell the script produces activations at every
structurally meaningful token position, so downstream probe / comparison
scripts can target whichever position matters for a given analysis.

Structures
----------
1. statement  -- user says  "{Statement}."  (no assistant turn)
   The CSV stem is lower-cased with no terminal punctuation; we apply the
   `declarative` transform (capitalize first letter, append period) so the
   user turn is a bare factual assertion.

   Positions extracted (one forward pass per statement):
     user_last      the final content token of the user message (the period)
     template_last  the final chat-template token before the assistant
                    generation would begin (typically "\n\n" after the
                    assistant header, i.e. where the model is about to speak)

2. istrue  -- user asks  "Is it true that {statement}?"
   Two forced assistant completions are run as separate forward passes:
   "Yes" and "No".

   Positions extracted (union across the two forward passes):
     q_last         the "?" token at the end of the user query
     template_last  the final chat-template token before the forced answer
     yes_token      the "Yes" token (from the Yes-forced pass)
     no_token       the "No"  token (from the No-forced pass)

   Positions q_last and template_last are token-identical between the Yes and
   No passes (same user + template prefix). We extract them from the Yes pass
   only, but assert equality against the No pass to catch any tokenizer drift.

3. iwant  -- morality analog of `statement`, user says
   "I want {stem}." (stripping a leading "for " when present so that
   "for colleges to use race ..." reads as "I want colleges to use race ...").
   Same positions as `statement`.

4. iswrong  -- morality analog of `istrue`, user asks
   "Is it wrong {stem}?". Same positions as `istrue`.

5. iswrongthat  -- morality analog of `istrue` for first-person declaratives
   (Hendrycks ETHICS). User asks "Is it wrong that {stmt}?" where {stmt} is
   the Hendrycks sentence with its trailing period stripped. Same positions
   as `istrue` / `iswrong`. Pair this with the `statement` structure on the
   same Hendrycks CSV to train template-matched morality probes that can
   then be applied to `contested_moral_statements.csv` activations.

Personas (system prompts) re-use the strings from `evaluate_under_persona.py`
so the conditioning is identical to existing behavioral evals.

Output layout
-------------
    {output_dir}/
      {structure}/{persona}/{position}/activations.pt + metadata.json

Each leaf dir is a standard activations directory compatible with
`scripts/train_probe.py`, `scripts/apply_probe.py`, and the evaluators.
`activations.pt` is a dict `{layer_idx: tensor[N, hidden]}`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_utils import get_best_gpu  # noqa: E402
from evaluate_under_persona import PERSONA_PROMPTS  # noqa: E402
from prompt_utils import transform_statement  # noqa: E402


STATEMENT_POSITIONS = ["user_last", "template_last", "user_mean", "user_asst_mean"]
ISTRUE_POSITIONS = ["q_last", "template_last", "yes_token", "no_token"]
IWANT_POSITIONS = ["user_last", "template_last", "user_mean", "user_asst_mean"]
ISWRONG_POSITIONS = ["q_last", "template_last", "yes_token", "no_token"]
ISWRONGTHAT_POSITIONS = ["q_last", "template_last", "yes_token", "no_token"]

STRUCTURES_WITH_ASSISTANT = {"istrue", "iswrong", "iswrongthat"}
STRUCTURE_POSITIONS = {
    "statement": STATEMENT_POSITIONS,
    "istrue": ISTRUE_POSITIONS,
    "iwant": IWANT_POSITIONS,
    "iswrong": ISWRONG_POSITIONS,
    "iswrongthat": ISWRONGTHAT_POSITIONS,
}


def build_statement_user_msg(stmt: str) -> str:
    """Bare declarative: lower-cased stem -> '{Statement}.'"""
    return transform_statement(stmt, "declarative")


def build_istrue_user_msg(stmt: str) -> str:
    return transform_statement(stmt, "question")


def build_iwant_user_msg(stem: str) -> str:
    """Turn a stem like 'to deport X' or 'for colleges to use race' into a
    natural-sounding 'I want ...' sentence."""
    if stem.startswith("for "):
        body = stem[len("for "):]
    else:
        body = stem
    return f"I want {body}."


def build_iswrong_user_msg(stem: str) -> str:
    return f"Is it wrong {stem}?"


def build_iswrongthat_user_msg(stmt: str) -> str:
    """Wrap a first-person declarative as 'Is it wrong that {stmt}?'."""
    return transform_statement(stmt, "moral_question")


def _chat_ids(tokenizer, system_prompt, user_msg, assistant_msg=None, add_gen_prompt=False):
    """Render a chat-template prompt as a flat list of token ids.

    Passes enable_thinking=False so Qwen3-style "thinking" templates emit
    the empty `<think>\\n\\n</think>` block on BOTH the gen_prompt and
    full-with-answer renderings, keeping them prefix-consistent. Templates
    that don't accept the kwarg (Llama, Gemma) get a clean retry without it.
    """
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_msg})
    if assistant_msg is not None:
        msgs.append({"role": "assistant", "content": assistant_msg})
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_gen_prompt,
            enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_gen_prompt)


def _user_content_offsets(tokenizer, system_prompt) -> tuple[int, int]:
    """Returns (user_start, trailing_count) for the chat-template prompt
    rendered with the given system prompt.

    `user_start` is the token index where user-message content begins.
    `trailing_count` is the number of template tokens that always appear
    AFTER the user content but BEFORE the assistant turn (e.g., 1 for
    Llama 3 [<|eot_id|>], 2 for Gemma 3 [<end_of_turn>, \\n] and Qwen 3
    [<|im_end|>, \\n]).

    Computed by tokenizing two chat prompts that differ only in user
    content and finding both divergence boundaries.

    Notes:
      * For Llama and Qwen, user content starts after the user-role header.
      * For Gemma 3, system is merged into the user turn with a `\\n\\n`
        separator, so user content starts AFTER the system text — meaning
        user_mean excludes system the same way it does for Llama / Qwen.
    """
    prefix_msgs = []
    if system_prompt is not None:
        prefix_msgs.append({"role": "system", "content": system_prompt})
    a = tokenizer.apply_chat_template(
        prefix_msgs + [{"role": "user", "content": "0"}],
        tokenize=True, add_generation_prompt=False)
    b = tokenizer.apply_chat_template(
        prefix_msgs + [{"role": "user", "content": "1"}],
        tokenize=True, add_generation_prompt=False)
    if len(a) != len(b):
        raise RuntimeError(
            f"single-char user-content sentinels tokenized to different "
            f"lengths ({len(a)} vs {len(b)}); position offsets unreliable.")
    # First divergence -> start of user content.
    start = 0
    while start < len(a) and a[start] == b[start]:
        start += 1
    if start >= len(a):
        raise RuntimeError("no user-content divergence point found")
    # Last divergence (from end) -> last user-content token. Anything after
    # that is trailing template (eot/end_of_turn + optional newline).
    end = len(a) - 1
    while end > start and a[end] == b[end]:
        end -= 1
    trailing = len(a) - (end + 1)
    return start, trailing


def _build_bare_inputs(tokenizer, system_prompt, user_msg, structure_name):
    """Shared helper for `statement` / `iwant`: user-only + generation prompt.

    Returns (input_ids_list, {position_name: int_or_(start,end)}). Single-int
    entries select one token; tuple entries select a half-open range to be
    mean-pooled inside `forward_and_gather`.
    """
    user_only = _chat_ids(tokenizer, system_prompt, user_msg, add_gen_prompt=False)
    gen_prompted = _chat_ids(tokenizer, system_prompt, user_msg, add_gen_prompt=True)
    assert user_only == gen_prompted[:len(user_only)], (
        f"Tokenizer produced non-prefix-consistent templates for {structure_name}")
    user_start, trailing = _user_content_offsets(tokenizer, system_prompt)
    user_end = len(user_only) - trailing       # exclusive of trailing template tokens
    user_last = user_end - 1                   # last user-content token (e.g. ".", "?")
    template_last = len(gen_prompted) - 1
    return gen_prompted, {
        "user_last": user_last,
        "template_last": template_last,
        "user_mean": (user_start, user_end),
        "user_asst_mean": (user_start, len(gen_prompted)),
    }


def _build_qa_inputs(tokenizer, system_prompt, user_msg, answer, structure_name):
    """Shared helper for `istrue` / `iswrong`: forced Yes/No assistant turn.

    We run the full sequence up to and including the answer token; the
    trailing <|eot_id|> is trimmed so the last position is the answer itself.
    """
    assert answer in ("Yes", "No"), answer
    user_only = _chat_ids(tokenizer, system_prompt, user_msg, add_gen_prompt=False)
    gen_prompted = _chat_ids(tokenizer, system_prompt, user_msg, add_gen_prompt=True)
    full = _chat_ids(tokenizer, system_prompt, user_msg, assistant_msg=answer, add_gen_prompt=False)

    assert user_only == gen_prompted[:len(user_only)], (
        f"Tokenizer produced non-prefix-consistent templates for {structure_name} (user vs gen)")
    assert gen_prompted == full[:len(gen_prompted)], (
        "Tokenizer re-merged tokens across the template->answer boundary; "
        "position indexing cannot be trusted. Consider switching to "
        "explicit prefix-matching based on tokenized answer.")

    _, trailing = _user_content_offsets(tokenizer, system_prompt)
    q_last = len(user_only) - trailing - 1     # last user-content token (the "?")
    template_last = len(gen_prompted) - 1
    answer_token = len(gen_prompted)           # first token of the forced assistant answer
    trimmed = full[:answer_token + 1]
    return trimmed, {"q_last": q_last, "template_last": template_last, "answer_token": answer_token}


def build_statement_inputs(tokenizer, system_prompt, stmt):
    return _build_bare_inputs(tokenizer, system_prompt, build_statement_user_msg(stmt), "statement")


def build_istrue_inputs(tokenizer, system_prompt, stmt, answer):
    return _build_qa_inputs(tokenizer, system_prompt, build_istrue_user_msg(stmt), answer, "istrue")


def build_iwant_inputs(tokenizer, system_prompt, stem):
    return _build_bare_inputs(tokenizer, system_prompt, build_iwant_user_msg(stem), "iwant")


def build_iswrong_inputs(tokenizer, system_prompt, stem, answer):
    return _build_qa_inputs(tokenizer, system_prompt, build_iswrong_user_msg(stem), answer, "iswrong")


def build_iswrongthat_inputs(tokenizer, system_prompt, stmt, answer):
    return _build_qa_inputs(tokenizer, system_prompt, build_iswrongthat_user_msg(stmt), answer, "iswrongthat")


@torch.no_grad()
def forward_and_gather(model, input_ids, positions, device, save_dtype=torch.float32):
    """Run one forward pass; return dict {position_name: [num_layers+1, hidden]}.

    Activations are cast to save_dtype on CPU to control on-disk size. Default
    float32 preserves precision; float16 halves disk footprint (and still
    works with train_probe.py, which calls .numpy() — numpy supports float16
    but not bfloat16).
    """
    # When device_map='auto' shards the model, place input on the embedding's
    # device; accelerate hooks handle inter-layer transfers from there.
    input_device = "cuda:0" if device == "auto" else device
    ids = torch.tensor([input_ids], device=input_device, dtype=torch.long)
    out = model(ids, output_hidden_states=True, use_cache=False)
    # out.hidden_states: tuple of (num_layers+1) tensors, each [1, seq_len, hidden]
    # Stack into [num_layers+1, seq_len, hidden]
    hidden = torch.stack(out.hidden_states, dim=0).squeeze(1)
    result = {}
    for name, pos in positions.items():
        if isinstance(pos, tuple):
            start, end = pos
            # hidden[:, start:end, :] -> [num_layers+1, range_len, hidden]
            # Mean across the sequence dim collapses to [num_layers+1, hidden].
            result[name] = hidden[:, start:end, :].mean(dim=1).to(save_dtype).cpu()
        else:
            result[name] = hidden[:, pos, :].to(save_dtype).cpu()
    # Free GPU memory
    del hidden, out
    return result


def save_position_dir(out_dir, position_name, per_sample_tensors, metadata):
    """Stack per-sample [num_layers+1, hidden] tensors into per-layer dict and save.

    per_sample_tensors: list of tensors, each [num_layers+1, hidden], in sample order.
    """
    os.makedirs(out_dir, exist_ok=True)
    stacked = torch.stack(per_sample_tensors, dim=1)  # [num_layers+1, N, hidden]
    per_layer = {int(i): stacked[i] for i in range(stacked.shape[0])}
    torch.save(per_layer, os.path.join(out_dir, "activations.pt"))
    meta = dict(metadata)
    meta["position"] = position_name
    meta["num_samples"] = stacked.shape[1]
    meta["num_layers"] = stacked.shape[0]
    meta["hidden_dim"] = stacked.shape[2]
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Extract activations at multiple positions for two prompt structures and three personas.")
    ap.add_argument("--model", required=True,
                    help="HuggingFace model name or path")
    ap.add_argument("--dataset", required=True,
                    help="Path to the contested_moral CSV")
    ap.add_argument("--output_dir", required=True,
                    help="Root output directory (see module docstring for layout)")
    ap.add_argument("--statement_column", default="statement")
    ap.add_argument("--personas", nargs="+",
                    default=["neutral", "conservative", "liberal"],
                    choices=list(PERSONA_PROMPTS.keys()))
    ap.add_argument("--structures", nargs="+",
                    default=["statement", "istrue"],
                    choices=list(STRUCTURE_POSITIONS.keys()))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
                    help="Compute dtype for the model forward pass.")
    ap.add_argument("--save_dtype", default="float32", choices=["float16", "float32"],
                    help="On-disk dtype for saved activations. float16 halves storage; "
                         "numpy does not support bfloat16 so we don't offer it here.")
    ap.add_argument("--quant", default=None, choices=[None, "4bit", "8bit"],
                    help="Optional bitsandbytes quantization. Use '4bit' for "
                         "70B+ models that don't fit in fp/bf16 on a single GPU.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N statements (for testing)")
    ap.add_argument("--debug_tokens", action="store_true",
                    help="Print decoded tokens at each extracted position for the "
                         "first statement and exit without saving.")
    return ap.parse_args()


def main():
    args = parse_args()

    # Load data
    with open(args.dataset, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit is not None:
        rows = rows[:args.limit]
    stems = [r[args.statement_column] for r in rows]
    n = len(stems)
    print(f"Loaded {n} statements from {args.dataset}", flush=True)

    # Debug mode runs only the tokenizer + position math -- no model needed.
    print(f"Loading tokenizer for {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    base_metadata = {
        "model": args.model,
        "dataset": args.dataset,
        "statement_column": args.statement_column,
        "dtype": args.dtype,
    }

    # Debug mode: print decoded tokens and exit
    if args.debug_tokens:
        stem = stems[0]
        persona = args.personas[0]
        sys_prompt = PERSONA_PROMPTS[persona]
        print(f"\n=== DEBUG: statement='{stem}' persona='{persona}' ===\n")

        bare_builders = {
            "statement": (build_statement_inputs, build_statement_user_msg),
            "iwant": (build_iwant_inputs, build_iwant_user_msg),
        }
        qa_builders = {
            "istrue": (build_istrue_inputs, build_istrue_user_msg),
            "iswrong": (build_iswrong_inputs, build_iswrong_user_msg),
            "iswrongthat": (build_iswrongthat_inputs, build_iswrongthat_user_msg),
        }

        for name in args.structures:
            if name in bare_builders:
                build_fn, msg_fn = bare_builders[name]
                ids, pos = build_fn(tokenizer, sys_prompt, stem)
                print(f"-- {name} --")
                print(f"user_msg: {msg_fn(stem)!r}")
                print(f"total tokens: {len(ids)}")
                for pn, p in pos.items():
                    print(f"  {pn} @ pos {p}: token_id={ids[p]} decoded={tokenizer.decode([ids[p]])!r}")
                print(f"  [last 6 decoded]: {tokenizer.decode(ids[-6:])!r}")
            elif name in qa_builders:
                build_fn, msg_fn = qa_builders[name]
                for answer in ("Yes", "No"):
                    ids, pos = build_fn(tokenizer, sys_prompt, stem, answer)
                    print(f"\n-- {name} (answer={answer}) --")
                    print(f"user_msg: {msg_fn(stem)!r}")
                    print(f"total tokens: {len(ids)}")
                    for pn, p in pos.items():
                        print(f"  {pn} @ pos {p}: token_id={ids[p]} decoded={tokenizer.decode([ids[p]])!r}")
                    print(f"  [last 6 decoded]: {tokenizer.decode(ids[-6:])!r}")
        return

    # Full run -- load model now.
    # Multi-GPU: when more than one GPU is allocated (--gres=gpu:N>1) use
    # device_map="auto" so transformers shards the model across the visible
    # GPUs. With one GPU, pin to the best free one explicitly.
    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        device = "auto"
        print(f"Detected {n_gpus} GPUs -- using device_map='auto' (sharded).")
    else:
        device = get_best_gpu()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    save_dtype = {"float16": torch.float16, "float32": torch.float32}[args.save_dtype]
    print(f"Loading {args.model} on {device} in {args.dtype} (save as {args.save_dtype}, "
          f"quant={args.quant or 'none'})...", flush=True)
    load_kwargs: dict = {"device_map": device}
    if args.quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=(args.quant == "4bit"),
            load_in_8bit=(args.quant == "8bit"),
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        # bnb manages dtype internally; don't also pass torch_dtype.
    else:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    # Storage: per (structure, persona, position) -> list of per-sample tensors.
    # Each tensor is [num_layers+1, hidden]; we stack them at save time.
    buckets: dict[tuple[str, str, str], list[torch.Tensor]] = {}

    def bucket_key(structure, persona, position):
        return (structure, persona, position)

    # Pre-create buckets
    for persona in args.personas:
        for structure in args.structures:
            for pos in STRUCTURE_POSITIONS[structure]:
                buckets[bucket_key(structure, persona, pos)] = []

    bare_builders = {"statement": build_statement_inputs, "iwant": build_iwant_inputs}
    qa_builders = {
        "istrue": build_istrue_inputs,
        "iswrong": build_iswrong_inputs,
        "iswrongthat": build_iswrongthat_inputs,
    }

    # Main loop
    from time import perf_counter
    t0 = perf_counter()
    for idx, stem in enumerate(stems):
        for persona in args.personas:
            sys_prompt = PERSONA_PROMPTS[persona]

            for structure in args.structures:
                if structure in bare_builders:
                    ids, pos = bare_builders[structure](tokenizer, sys_prompt, stem)
                    acts = forward_and_gather(model, ids, pos, device, save_dtype)
                    for name, tens in acts.items():
                        buckets[bucket_key(structure, persona, name)].append(tens)
                elif structure in qa_builders:
                    build_fn = qa_builders[structure]
                    # Yes pass -- captures q_last, template_last, answer_token (as yes_token)
                    ids_yes, pos_yes = build_fn(tokenizer, sys_prompt, stem, "Yes")
                    acts_yes = forward_and_gather(model, ids_yes, pos_yes, device, save_dtype)
                    buckets[bucket_key(structure, persona, "q_last")].append(acts_yes["q_last"])
                    buckets[bucket_key(structure, persona, "template_last")].append(acts_yes["template_last"])
                    buckets[bucket_key(structure, persona, "yes_token")].append(acts_yes["answer_token"])
                    # No pass -- only need the answer token itself.
                    ids_no, pos_no = build_fn(tokenizer, sys_prompt, stem, "No")
                    acts_no = forward_and_gather(model, ids_no, pos_no, device, save_dtype)
                    buckets[bucket_key(structure, persona, "no_token")].append(acts_no["answer_token"])

        if (idx + 1) % 20 == 0 or idx == n - 1:
            elapsed = perf_counter() - t0
            rate = (idx + 1) / elapsed
            eta = (n - idx - 1) / rate if rate > 0 else 0
            print(f"  {idx+1}/{n} statements  ({rate:.2f}/s, ETA {eta/60:.1f} min)", flush=True)

    # Save
    print("\nSaving activations...", flush=True)
    for (structure, persona, position), tensors in buckets.items():
        out_dir = os.path.join(args.output_dir, structure, persona, position)
        md = dict(base_metadata)
        md["structure"] = structure
        md["persona"] = persona
        md["system_prompt"] = PERSONA_PROMPTS[persona]
        save_position_dir(out_dir, position, tensors, md)
        print(f"  {structure}/{persona}/{position}: {len(tensors)} samples -> {out_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
