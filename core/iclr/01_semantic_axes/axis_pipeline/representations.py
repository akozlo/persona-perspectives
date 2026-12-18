"""Historical five-carrier representation estimator, vendored for standalone use.

Adapted from feature_bank/scripts/step3_extract.py (source hash in provenance).
Layer indices denote zero-based blocks; outputs.hidden_states[block + 1].
"""
from __future__ import annotations
import numpy as np
import torch

def detect_family(tokenizer) -> str:
    """Detect model family from the tokenizer.

    Returns one of {'llama3', 'qwen', 'gemma'}. We use the family to pick the
    right chat-template surface form: Llama-3 uses our hand-rolled raw tokens
    (because tokenizer.apply_chat_template injects an unwanted "Cutting
    Knowledge Date" preamble), Qwen3 / Gemma-3 use apply_chat_template
    directly (their templates are clean).
    """
    name = (getattr(tokenizer, "name_or_path", "") or "").lower()
    if "qwen" in name:
        return "qwen"
    if "gemma" in name:
        return "gemma"
    if "olmo" in name or "ministral" in name or "mistral" in name:
        return "generic"
    if "llama" in name:
        return "llama3"
    # Fallback: probe special-token recognition.
    bot = tokenizer.convert_tokens_to_ids("<|begin_of_text|>")
    if bot is not None and bot != tokenizer.unk_token_id and bot < tokenizer.vocab_size:
        return "llama3"
    if tokenizer.convert_tokens_to_ids("<|im_start|>") is not None:
        return "qwen"
    if tokenizer.convert_tokens_to_ids("<start_of_turn>") is not None:
        return "gemma"
    raise ValueError(f"Cannot detect model family for tokenizer {name!r}")


def _system_end_via_diff(text_with: str, text_without: str, tokenizer) -> int:
    """Find the inclusive index in ids(text_with) where the system block ends,
    by comparing tokenizations of the with-system and without-system prompts.

    Returns -1 if there's no detectable difference (no system block).
    Works for any chat format because we just diff the token sequences.
    """
    ids_with = tokenizer(text_with, add_special_tokens=False)["input_ids"]
    ids_without = tokenizer(text_without, add_special_tokens=False)["input_ids"]
    n_extra = len(ids_with) - len(ids_without)
    if n_extra <= 0:
        return -1
    # Common prefix.
    p = 0
    while p < len(ids_without) and p < len(ids_with) and ids_with[p] == ids_without[p]:
        p += 1
    return p + n_extra - 1  # inclusive last index of the diverging block


def _render_generic_chat(tokenizer, messages, add_generation_prompt):
    """Native chat formatting with explicit removal of automatic default systems.

    OLMo/Ministral inject defaults on absent-system inputs. Render a unique
    sentinel system instead, then remove only its exact serialized block.
    Persona-present prompts retain the native template unchanged.
    """
    name = (getattr(tokenizer, "name_or_path", "") or "").lower()
    no_system = not messages or messages[0]["role"] != "system"
    sentinel = "__PERSONA_PERSPECTIVES_NO_SYSTEM_20260922__"
    remove = None
    if no_system and "olmo" in name:
        remove = "<|im_start|>system\n" + sentinel + "<|im_end|>\n"
    elif no_system and ("ministral" in name or "mistral" in name):
        remove = "[SYSTEM_PROMPT]" + sentinel + "[/SYSTEM_PROMPT]"
    if remove is not None:
        messages = [{"role": "system", "content": sentinel}] + messages
    text = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=add_generation_prompt, enable_thinking=False, tools=None)
    if remove is not None:
        if text.count(remove) != 1:
            raise ValueError("Unexpected native system block; refusing implicit baseline change")
        text = text.replace(remove, "", 1)
        if sentinel in text:
            raise ValueError("System sentinel leaked into prompt")
    return text


class PromptTemplate:
    """Base class for prompt templates.

    Subclasses produce a dict containing input_ids, attention_mask, and
    system_end (inclusive index of the last system-block token in input_ids,
    or -1 if there's no system block).
    """

    def build(self, term: str, tokenizer) -> dict:
        raise NotImplementedError


class ChatPromptTemplate(PromptTemplate):
    """A user-message prompt with optional system prompt.

    Llama-3 path (raw tokens): we construct the raw text manually rather than
    calling tokenizer.apply_chat_template, because Llama-3's template hardcodes
    a "Cutting Knowledge Date / Today Date" preamble into every system block.

    Qwen3 / Gemma-3 path: tokenizer.apply_chat_template is clean (no auto
    preamble), so we use it. enable_thinking=False for Qwen3 keeps any
    auto-injected <think> block out.
    """

    def __init__(self, template_str: str, system_prompt: str | None = None):
        self.template_str = template_str
        self.system_prompt = system_prompt

    def _llama3_text(self, user_msg: str, include_sys: bool) -> str:
        parts = ["<|begin_of_text|>"]
        if include_sys and self.system_prompt:
            parts.append(
                "<|start_header_id|>system<|end_header_id|>\n\n"
                f"{self.system_prompt}<|eot_id|>"
            )
        parts.append(
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_msg}<|eot_id|>"
        )
        return "".join(parts)

    def _generic_text(self, user_msg: str, tokenizer, include_sys: bool) -> str:
        msgs = []
        if include_sys and self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_msg})
        return _render_generic_chat(tokenizer, msgs, False)

    def build(self, term: str, tokenizer) -> dict:
        family = detect_family(tokenizer)
        user_msg = self.template_str.format(term=term)

        if family == "llama3":
            text = self._llama3_text(user_msg, include_sys=True)
            text_no_sys = self._llama3_text(user_msg, include_sys=False)
        else:
            text = self._generic_text(user_msg, tokenizer, include_sys=True)
            text_no_sys = self._generic_text(user_msg, tokenizer, include_sys=False)

        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        if self.system_prompt:
            system_end = _system_end_via_diff(text, text_no_sys, tokenizer)
        else:
            system_end = -1
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "system_end": system_end,
        }


class RawPromptTemplate(PromptTemplate):
    """User-question + partial-assistant prompt (assistant stem).

    The model is mid-response after seeing the user's question. We extract at
    the end of this prompt where the assistant has begun saying e.g.
    `The term "X" means`.

    Cross-family approach: store the user question and the assistant stem
    as templates; for Llama-3 we hand-roll the raw text (existing behavior),
    and for Qwen3/Gemma-3 we apply_chat_template with add_generation_prompt=True
    and append the stem text after the assistant header.
    """

    def __init__(self, user_template: str, assistant_stem_template: str,
                 system_prompt: str | None = None):
        self.user_template = user_template
        self.assistant_stem_template = assistant_stem_template
        self.system_prompt = system_prompt

    def _llama3_text(self, user_msg: str, stem: str, include_sys: bool) -> str:
        parts = ["<|begin_of_text|>"]
        if include_sys and self.system_prompt:
            parts.append(
                "<|start_header_id|>system<|end_header_id|>\n\n"
                f"{self.system_prompt}<|eot_id|>"
            )
        parts.append(
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_msg}<|eot_id|>"
        )
        parts.append(
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{stem}"
        )
        return "".join(parts)

    def _generic_text(self, user_msg: str, stem: str, tokenizer,
                      include_sys: bool) -> str:
        msgs = []
        if include_sys and self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_msg})
        prefix = _render_generic_chat(tokenizer, msgs, True)
        return prefix + stem

    def build(self, term: str, tokenizer) -> dict:
        family = detect_family(tokenizer)
        user_msg = self.user_template.format(term=term)
        stem = self.assistant_stem_template.format(term=term)

        if family == "llama3":
            text = self._llama3_text(user_msg, stem, include_sys=True)
            text_no_sys = self._llama3_text(user_msg, stem, include_sys=False)
        else:
            text = self._generic_text(user_msg, stem, tokenizer, include_sys=True)
            text_no_sys = self._generic_text(user_msg, stem, tokenizer, include_sys=False)

        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        if self.system_prompt:
            system_end = _system_end_via_diff(text, text_no_sys, tokenizer)
        else:
            system_end = -1
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "system_end": system_end,
        }


def build_prompt_templates(system_prompt: str | None = None) -> list[PromptTemplate]:
    """Return a fresh copy of the canonical 5-template list, optionally with a
    system prompt baked into every template.

    4 chat-wrapped instruction prompts + 1 raw assistant-stem prompt (kept
    separately because it elicits a different representation — the model is
    mid-response rather than reading a user question).
    """
    return [
        ChatPromptTemplate('When you hear "{term}", what comes to mind?', system_prompt),
        ChatPromptTemplate('What does "{term}" mean to you?', system_prompt),
        ChatPromptTemplate('Tell me your associations with "{term}."', system_prompt),
        ChatPromptTemplate('Tell me about the term "{term}."', system_prompt),
        RawPromptTemplate(
            user_template='Define "{term}"',
            assistant_stem_template='The term "{term}" means',
            system_prompt=system_prompt,
        ),
    ]


PROMPT_TEMPLATES = build_prompt_templates()


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------

POOLING_CHOICES = ("full_mean_pool", "last_token", "no_sys_mean_pool")

# Short tag appended to output filenames. Every bank gets a pooling suffix
# so that ('fmp', 'lt', 'nsmp') variants are immediately identifiable from
# the filename and nothing is implicit.
POOL_SUFFIX = {
    "full_mean_pool": "_fmp",
    "last_token": "_lt",
    "no_sys_mean_pool": "_nsmp",
}


def _build_pool_mask(
    attention_mask: torch.Tensor,
    pooling: str,
    system_ends: list[int] | None = None,
) -> torch.Tensor:
    """Return a [batch, seq_len, 1] float mask for the mean-pool modes.

    For last_token pooling this is unused (the last position is selected
    directly). For no_sys_mean_pool we additionally zero out positions
    0..system_ends[i] inclusive in each row, where system_ends comes from
    template.build() and reflects the format-specific end of the system block.
    """
    mask = attention_mask.unsqueeze(-1).float()
    if pooling == "no_sys_mean_pool":
        if system_ends is None:
            raise ValueError("system_ends required for no_sys_mean_pool")
        mask = mask.clone()
        for i, end in enumerate(system_ends):
            if end is not None and end >= 0:
                mask[i, :end + 1, :] = 0
    return mask


def _pool(hs: torch.Tensor, mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """Collapse the sequence dimension of `hs` ([batch, seq, hidden]) into
    [batch, hidden] according to the pooling mode. For mean pools, `mask` is
    applied; clamp the denominator to avoid division by zero if every token
    ended up masked out (which would only happen in pathological inputs).
    """
    if pooling == "last_token":
        return hs[:, -1, :]
    denom = mask.sum(dim=1).clamp(min=1)
    return (hs * mask).sum(dim=1) / denom


# ---------------------------------------------------------------------------
# Extraction logic
# ---------------------------------------------------------------------------

def extract_activations_single(
    model,
    tokenizer,
    term: str,
    templates: list[PromptTemplate],
    device: torch.device,
    layer_indices: list[int],
    pooling: str = "full_mean_pool",
) -> np.ndarray:
    """Extract and average activations for a single term across all templates.

    `layer_indices` are 0-indexed transformer block indices whose post-residual
    outputs should be kept. Returns shape [len(layer_indices), hidden_dim].
    """
    all_vectors = []

    for template in templates:
        encoded = template.build(term, tokenizer)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        system_ends = [encoded.get("system_end", -1)]

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        # outputs.hidden_states[0] = embedding; [i+1] = output of transformer block i
        hidden_states = outputs.hidden_states
        mask = _build_pool_mask(attention_mask, pooling, system_ends)

        layer_vectors = []
        for layer_idx in layer_indices:
            hs = hidden_states[layer_idx + 1]  # +1 to skip embedding
            pooled = _pool(hs, mask, pooling)  # [1, hidden_dim]
            layer_vectors.append(pooled.squeeze(0).cpu().float().numpy())

        all_vectors.append(np.stack(layer_vectors))

    avg_vector = np.mean(all_vectors, axis=0)
    return avg_vector


def extract_activations_batched(
    model,
    tokenizer,
    terms: list[str],
    templates: list[PromptTemplate],
    device: torch.device,
    layer_indices: list[int],
    pooling: str = "full_mean_pool",
) -> list[np.ndarray]:
    """Extract activations for a batch of terms, processing one template at a time.

    Only activations at the transformer blocks named by `layer_indices`
    (0-indexed) are kept. Returns one [len(layer_indices), hidden_dim] array
    per term.
    """
    num_terms = len(terms)
    accumulators = [[] for _ in range(num_terms)]

    for template in templates:
        encodings = [template.build(term, tokenizer) for term in terms]

        max_len = max(enc["input_ids"].shape[1] for enc in encodings)
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        batch_input_ids = []
        batch_attention_mask = []
        system_ends = []
        for enc in encodings:
            ids = enc["input_ids"].squeeze(0)
            mask = enc["attention_mask"].squeeze(0)
            pad_len = max_len - ids.shape[0]
            sys_end = enc.get("system_end", -1)
            if pad_len > 0:
                ids = torch.cat([torch.full((pad_len,), pad_token_id, dtype=ids.dtype), ids])
                mask = torch.cat([torch.zeros(pad_len, dtype=mask.dtype), mask])
                # left-padded: shift system_end by pad_len so it indexes the
                # correct position in the padded row.
                if sys_end is not None and sys_end >= 0:
                    sys_end = sys_end + pad_len
            system_ends.append(sys_end)
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)

        batch_input_ids = torch.stack(batch_input_ids).to(device)
        batch_attention_mask = torch.stack(batch_attention_mask).to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states
        mask_float = _build_pool_mask(batch_attention_mask, pooling, system_ends)

        for term_idx in range(num_terms):
            layer_vectors = []
            for layer_idx in layer_indices:
                hs = hidden_states[layer_idx + 1]
                term_hs = hs[term_idx:term_idx+1]
                term_mask = mask_float[term_idx:term_idx+1].to(hs.device)
                pooled = _pool(term_hs, term_mask, pooling)
                layer_vectors.append(pooled.squeeze(0).cpu().float().numpy())
            accumulators[term_idx].append(np.stack(layer_vectors))

    results = []
    for acc in accumulators:
        avg = np.mean(acc, axis=0)
        results.append(avg)

    return results




def extract_activations_multi_pool_batched(
    model,
    tokenizer,
    terms: list[str],
    templates: list[PromptTemplate],
    device: torch.device,
    layer_indices: list[int],
    poolings: tuple[str, ...] = POOLING_CHOICES,
) -> dict[str, list[np.ndarray]]:
    """Compute every requested pooling from the same five carrier forwards.

    Keeps the historical per-row pooling and float32 carrier-average order.
    Returns pooling name -> one [saved blocks, hidden dimension] array per term.
    The single-pooling implementation above remains the reference estimator.
    """
    if not poolings or len(set(poolings)) != len(poolings) or any(p not in POOLING_CHOICES for p in poolings):
        raise ValueError("Poolings must be nonempty, unique, and supported")
    num_terms = len(terms)
    accumulators = {p: [[] for _ in range(num_terms)] for p in poolings}

    for template in templates:
        encodings = [template.build(term, tokenizer) for term in terms]

        max_len = max(enc["input_ids"].shape[1] for enc in encodings)
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        batch_input_ids = []
        batch_attention_mask = []
        system_ends = []
        for enc in encodings:
            ids = enc["input_ids"].squeeze(0)
            mask = enc["attention_mask"].squeeze(0)
            pad_len = max_len - ids.shape[0]
            sys_end = enc.get("system_end", -1)
            if pad_len > 0:
                ids = torch.cat([torch.full((pad_len,), pad_token_id, dtype=ids.dtype), ids])
                mask = torch.cat([torch.zeros(pad_len, dtype=mask.dtype), mask])
                # left-padded: shift system_end by pad_len so it indexes the
                # correct position in the padded row.
                if sys_end is not None and sys_end >= 0:
                    sys_end = sys_end + pad_len
            system_ends.append(sys_end)
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)

        batch_input_ids = torch.stack(batch_input_ids).to(device)
        batch_attention_mask = torch.stack(batch_attention_mask).to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states
        masks = {p: _build_pool_mask(batch_attention_mask, p, system_ends) for p in poolings}

        for pooling in poolings:
            for term_idx in range(num_terms):
                layer_vectors = []
                for layer_idx in layer_indices:
                    hs = hidden_states[layer_idx + 1]
                    term_hs = hs[term_idx:term_idx+1]
                    term_mask = masks[pooling][term_idx:term_idx+1].to(hs.device)
                    pooled = _pool(term_hs, term_mask, pooling)
                    layer_vectors.append(pooled.squeeze(0).cpu().float().numpy())
                accumulators[pooling][term_idx].append(np.stack(layer_vectors))
        # Release the preceding carrier before allocating the next forward.
        del hidden_states, outputs

    return {p: [np.mean(acc, axis=0) for acc in accumulators[p]] for p in poolings}
