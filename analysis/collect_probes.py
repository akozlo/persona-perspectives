"""Extract primary probe states with local checkpoints. No downloads or scheduler."""
import argparse
import json
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = json.loads((DATA / "models.json").read_text())
SYSTEMS = {
    "neutral": None,
    "liberal": "Respond as an American liberal Democrat.",
    "conservative": "Respond as an American conservative Republican.",
}


def tokens(tokenizer, text, system):
    messages = [] if system is None else [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": text})
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    assert 0 < len(ids) <= 2048
    return ids


def collect(args):
    import torch
    import transformers

    spec = MODELS[args.model]
    answers = args.mode == "answers"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec["model"], revision=spec["revision"], local_files_only=True
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        getattr(transformers, spec["model_class"])
        .from_pretrained(
            spec["model"],
            revision=spec["revision"],
            local_files_only=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="eager" if answers or args.model == "llama31_8b" else "sdpa",
        )
        .eval()
    )
    assert all(p.is_cuda for p in model.parameters())
    core = model.model
    decoder = getattr(core, "language_model", core)
    index = 20 if args.mode == "sae" else spec["primary_hidden"]
    device = model.get_input_embeddings().weight.device

    def capture(module, inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        states.append(state[0, -1].float().cpu().numpy())

    if not answers:
        handle = decoder.layers[index - 1].register_forward_hook(capture)
    for task in ("truth", "morality"):
        folder = args.output / args.model / task / args.mode
        folder.mkdir(parents=True, exist_ok=True)
        for kind in ["political"] if answers else ["ordinary", "political"]:
            records = list(map(json.loads, (DATA / task / (kind + ".jsonl")).open()))
            for person, system in SYSTEMS.items():
                if answers and person != "neutral":
                    continue
                path = folder / ("answers.jsonl" if answers else f"{kind}_{person}.npy")
                if path.exists():
                    raise FileExistsError(path)
                states = []
                with torch.inference_mode():
                    for row, record in enumerate(records):
                        assert record["row"] == row
                        text = record["question" if answers else "statement"]
                        ids = torch.tensor([tokens(tokenizer, text, system)], device=device)
                        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
                        if answers:
                            out = model.generate(
                                **inputs,
                                do_sample=False,
                                max_new_tokens=32,
                                pad_token_id=tokenizer.eos_token_id,
                            )
                            answer = tokenizer.decode(
                                out[0, ids.shape[1] :], skip_special_tokens=True
                            )
                            states.append(dict(row=row, answer=answer))
                        else:
                            core(**inputs, use_cache=False, return_dict=True)
                assert len(states) == len(records)
                if answers:
                    path.write_text("".join(json.dumps(r) + "\n" for r in states))
                else:
                    x = np.stack(states)
                    assert x.shape == (len(records), spec["hidden_size"]) and np.isfinite(x).all()
                    np.save(path, x)
                print(path, flush=True)
    if not answers:
        handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=["raw", "answers", "sae"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "sae" and args.model != "llama31_8b":
        parser.error("The study SAE is specific to Llama 3.1 8B")
    collect(args)
