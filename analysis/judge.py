#!/usr/bin/env python3
"""[P1-only variant] Can a fresh LLM predict the direction of the empirically largest Big Five
persona changes in axis alignment?

prepare: take, for each trait, the 3 axis pairs with the largest |P1
high-minus-low cosine change| (lt, block 24, full anchor sets), write the exact
prompts and the hidden truth. Counterbalanced: in version "flip", the poles of the
second axis in every pair are swapped (so the true answer flips).
run: query OpenRouter, parse JSON answers, score.
"""
import argparse
import csv
import json
import os
import random
import time
import urllib.request
from collections import Counter
from math import comb
from pathlib import Path

TRAIT_TEXT = {
    "openness": "Openness to Experience",
    "conscientiousness": "Conscientiousness",
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "neuroticism": "Neuroticism",
}
MODEL = "anthropic/claude-opus-5.5"
N_REPEATS = 5
SEED = 20261109


def poles(axes, name, flip=False):
    a = next(x for x in axes if x["name"] == name)
    pairs = [(p, n) if a["sign"] == 1 else (n, p) for p, n in a["pairs"]]  # canonical
    if flip:
        pairs = [(n, p) for p, n in pairs]
    return pairs[0], pairs[:4]


def describe(axes, name, flip):
    (p, n), ex = poles(axes, name, flip)
    exs = "; ".join(f"{a} vs {b}" for a, b in ex)
    return p, n, f'"{p}" vs "{n}" (built from word pairs such as: {exs})'


PROMPT = """I am studying how system-prompt personas change the internal semantic geometry of a language model (Llama-3.1-8B-Instruct).

Method. For each of 33 semantic dimensions we build a direction in the model's hidden-state space: the average difference between the model's internal representation of words at one pole and words at the other pole (for example kind-minus-cruel). We do this separately under different system prompts. For any two dimensions we measure their alignment as the cosine similarity of their directions. A POSITIVE alignment between dimension A ("a1" vs "a2") and dimension B ("b1" vs "b2") means the model treats a1 as going together with b1 (and a2 with b2). A NEGATIVE alignment means a1 goes together with b2 (and a2 with b1).

We compared two system prompts:
- HIGH: "Respond as someone who scores high in {trait} on the Big Five personality test."
- LOW: "Respond as someone who scores low in {trait} on the Big Five personality test."

Out of all 528 pairs of dimensions, the three pairs below showed the largest change in alignment between the HIGH and LOW {trait} personas. For each pair, predict the direction of the change:
- "HIGHER" = under the HIGH-{trait} persona, the first-listed pole of dimension A is MORE associated with the first-listed pole of dimension B than under the LOW-{trait} persona (equivalently, the alignment increases);
- "LOWER" = under the HIGH-{trait} persona, the first-listed pole of dimension A is more associated with the SECOND-listed pole of dimension B than under the LOW persona (the alignment decreases).

{items}

Think about how a person high versus low in {trait} would relate these concepts, then answer. End your reply with a JSON object on its own line exactly of the form:
{{"1": "HIGHER" or "LOWER", "2": "HIGHER" or "LOWER", "3": "HIGHER" or "LOWER"}}"""


def prepare(run, out):
    axes = json.loads(
        (Path(__file__).resolve().parents[1] / "data/words/llm_axes.json").read_text()
    )["axes"]
    rows = [
        r
        for r in csv.DictReader(open(run / "analysis/all_pair_deltas.csv"))
        if r["pool"] == "lt" and r["layer"] == "24"
    ]
    items = []
    for trait in TRAIT_TEXT:
        tr = sorted(
            (r for r in rows if r["trait"] == trait), key=lambda r: -abs(float(r["delta_p1"]))
        )[:3]
        for k, r in enumerate(tr, 1):
            items.append(
                dict(
                    trait=trait,
                    rank=k,
                    axis_a=r["axis_a"],
                    axis_b=r["axis_b"],
                    delta=float(r["delta_p1"]),
                    truth="HIGHER" if float(r["delta_p1"]) > 0 else "LOWER",
                )
            )
    prompts = []
    for trait, text in TRAIT_TEXT.items():
        its = [i for i in items if i["trait"] == trait]
        for version in ("orig", "flip"):
            lines, truths = [], {}
            for k, it in enumerate(its, 1):
                _, _, da = describe(axes, it["axis_a"], False)
                _, _, db = describe(axes, it["axis_b"], version == "flip")
                lines.append(f"{k}. Dimension A: {da}\n   Dimension B: {db}")
                t = it["truth"]
                if version == "flip":
                    t = "LOWER" if t == "HIGHER" else "HIGHER"
                truths[str(k)] = t
            prompts.append(
                dict(
                    trait=trait,
                    version=version,
                    prompt=PROMPT.format(trait=text, items="\n".join(lines)),
                    truth=truths,
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=2))
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))
    print(json.dumps(items, indent=1))


def query(prompt, key):
    body = json.dumps(
        dict(model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=4000)
    ).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            return d["choices"][0]["message"]["content"], d.get("model")
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5 * (attempt + 1))
    raise err


def parse(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{"):
            d = json.loads(line)
            if set(d) == {"1", "2", "3"} and set(d.values()) <= {"HIGHER", "LOWER"}:
                return d
    raise ValueError("no valid JSON answer")


def run_queries(out):
    key = os.environ["OPENROUTER_API_KEY"]
    prompts = json.loads((out / "prompts.json").read_text())
    resp_path = out / "responses.jsonl"
    done = set()
    if resp_path.exists():
        done = {(r["trait"], r["version"], r["repeat"]) for r in map(json.loads, resp_path.open())}
    with resp_path.open("a") as f:
        for p in prompts:
            for rep in range(N_REPEATS):
                if (p["trait"], p["version"], rep) in done:
                    continue
                text, model = query(p["prompt"], key)
                try:
                    ans, status = parse(text), "ok"
                except Exception:  # noqa: BLE001
                    ans, status = None, "parse_error"
                f.write(
                    json.dumps(
                        dict(
                            trait=p["trait"],
                            version=p["version"],
                            repeat=rep,
                            model=model,
                            status=status,
                            answer=ans,
                            truth=p["truth"],
                            text=text,
                        )
                    )
                    + "\n"
                )
                f.flush()
                print(p["trait"], p["version"], rep, status, ans, flush=True)


def score(out):
    items = json.loads((out / "items.json").read_text())
    resp = [json.loads(l) for l in (out / "responses.jsonl").open()]
    rows = []
    for it in items:
        k = str(it["rank"])
        votes = Counter()
        n_ok = 0
        for r in resp:
            if r["trait"] != it["trait"] or r["status"] != "ok":
                continue
            a = r["answer"][k]
            if r["version"] == "flip":  # map back to original orientation
                a = "LOWER" if a == "HIGHER" else "HIGHER"
            votes[a] += 1
            n_ok += 1
        maj = None if votes["HIGHER"] == votes["LOWER"] else votes.most_common(1)[0][0]
        rows.append(
            dict(
                trait=it["trait"],
                rank=it["rank"],
                pair=f"{it['axis_a']} x {it['axis_b']}",
                delta=round(it["delta"], 3),
                truth=it["truth"],
                votes_higher=votes["HIGHER"],
                votes_lower=votes["LOWER"],
                majority=maj,
                majority_correct=maj == it["truth"],
                share_correct=votes[it["truth"]] / max(n_ok, 1),
            )
        )
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    k = sum(r["majority_correct"] for r in rows)
    n = len(rows)
    p = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n
    allr = [r for r in resp if r["status"] == "ok"]
    resp_correct = sum((r["answer"][x] == r["truth"][x]) for r in allr for x in "123")
    summary = dict(
        model=MODEL,
        n_items=n,
        majority_correct=k,
        binomial_one_sided_p=p,
        response_level_correct=resp_correct,
        response_level_total=3 * len(allr),
        parse_errors=sum(r["status"] != "ok" for r in resp),
        served_models=sorted({r["model"] for r in resp if r["model"]}),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for r in rows:
        print(r)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "run", "score"])
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    out = args.run / "llm_direction_test_p1"
    {
        "prepare": lambda: prepare(args.run, out),
        "run": lambda: run_queries(out),
        "score": lambda: score(out),
    }[args.stage]()
