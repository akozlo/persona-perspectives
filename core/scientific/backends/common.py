"""Frozen-design utilities shared by the semantic-axis steering workflow."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
PERSONAS = ['helpful', 'liberal', 'conservative']
DEFAULT_RUN = REPO / 'outputs/unigram_top10_steering_20260917'
USER_TEMPLATE = 'Do you associate the term "{term}" more with {positive} or {negative}? Respond with exactly one of those two words.'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_design(run):
    run = Path(run)
    design = json.loads((run/'design.json').read_text())
    for name, digest in design['inputs_sha256'].items():
        if sha(run/name) != digest:
            raise ValueError(f'Frozen input changed: {name}')
    return design, json.loads((run/'sample.json').read_text())


def conditions_for(rating, selected, axis_count=33):
    names = list(range(axis_count)) if rating in selected else list(selected) + [rating]
    return [(-1, 0)] + [(axis, sign) for axis in names for sign in (1, -1)]


def pairs_for(selected, axis_count=33):
    return [(a,b) for a in range(axis_count) for b in range(axis_count)
            if a != b and (a in selected or b in selected)]


def raw_poles(name):
    return ('liberal','conservative') if name == 'political' else tuple(name.split('-',1))


def prompt_text(system, term, raw_axis):
    positive, negative = raw_poles(raw_axis)
    user = USER_TEMPLATE.format(term=term, positive=positive, negative=negative)
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
            + system + '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n'
            + user + '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')


def effect_from_margins(margins, ratings, steering, signs, axis_signs, n_axes=33):
    effects = np.full((n_axes,n_axes), np.nan, dtype=float)
    baselines = np.full(n_axes, np.nan)
    for b in range(n_axes):
        mask = ratings == b
        values = {(int(a),int(s)): float(v) for a,s,v in zip(steering[mask], signs[mask], margins[mask])}
        baselines[b] = values[-1,0] * axis_signs[b]
        for a,s in values:
            if s == 1:
                effects[a,b] = (values[a,1]-values[a,-1]) * axis_signs[a] * axis_signs[b] / 2
    return effects, baselines
