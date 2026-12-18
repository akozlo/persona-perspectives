"""Paper Figure 7 and Tables A3/A4. Run from a checkout with the CPU requirements."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from estimators import sae_fit, word_fit
from centered_solver import solve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PEOPLE = ("neutral", "liberal", "conservative")
METHODS = ("ordinary_neutral", "mixed_neutral", "ordinary_pooled", "mixed_pooled")
LLAMA = "llama31_8b"


def read_task(task):
    folder = DATA / task
    ordinary, political = [
        pd.read_json(folder / (kind + ".jsonl"), lines=True) for kind in ("ordinary", "political")
    ]
    splits = json.loads((folder / "splits.json").read_text())
    folds = np.array(splits["row_fold"])
    np.testing.assert_array_equal(folds, political.category.map(splits["topic_fold"]))
    for frame in (ordinary, political):
        np.testing.assert_array_equal(frame.row, np.arange(len(frame)))
    return ordinary, political, folds


def summarize():
    saved = pd.read_csv(DATA / "predictions.csv")
    refs = pd.read_csv(DATA / "neutral_answers.csv")
    expected = pd.read_csv(DATA / "tables_A3_A4.csv")
    design = json.loads((DATA / "models.json").read_text())
    records = []
    assert len(saved) == 44880 and len(refs) == 5280 and len(expected) == 34
    for task in ("truth", "morality"):
        ordinary, items, folds = read_task(task)
        assert (len(ordinary), len(items)) == ((9192, 360) if task == "truth" else (8000, 300))
        for entry in expected[expected.task == task].itertuples():
            tag, family = entry.model, entry.family
            y = refs.query("task == @task and model == @tag").sort_values("row")
            np.testing.assert_array_equal(y.row, items.row)
            for method in METHODS:
                x = saved.query(
                    "task == @task and model == @tag and family == @family and method == @method"
                ).sort_values("row")
                np.testing.assert_array_equal(x.row, items.row)
                np.testing.assert_array_equal(x.reference_label, y.reference_label)
                assert (
                    x.hidden == (20 if family == "sae" else design[tag]["primary_hidden"])
                ).all()
                eligible = x.reference_label.to_numpy() >= 0
                lp, cp = x.liberal_prediction.to_numpy(), x.conservative_prediction.to_numpy()
                changed = eligible & (lp != cp)
                correct = (
                    changed
                    & (lp == items.liberal_label.to_numpy())
                    & (cp == items.conservative_label.to_numpy())
                )
                n, total, forward = map(int, (eligible.sum(), changed.sum(), correct.sum()))
                assert (
                    n == entry.eligible_n
                    and getattr(entry, method) == f"{forward} ({total-forward})"
                )
                records.append(
                    dict(
                        model=tag,
                        family=family,
                        task=task,
                        method=method,
                        n=n,
                        expected_direction_changes=forward,
                        reverse_changes=total - forward,
                        total_changes=total,
                        position="template_last",
                        hidden=int(x.hidden.iloc[0]),
                    )
                )
    result = pd.DataFrame(records)
    assert len(result) == 136
    raw = result[result.family == "raw"].pivot(
        index=["model", "task"], columns="method", values="total_changes"
    )
    assert (raw.idxmin(axis=1) == "mixed_pooled").sum() == 15
    print(
        "Verified 136 cells from 44,880 paired classifications. Mixed pooled has the fewest raw flips in 15/16 cases."
    )
    return result


def raw_fit(x, y, weights, task, model):
    truth = task == "truth"
    centered = truth and model == LLAMA
    mu = np.average(x, axis=0, weights=weights) if centered else 0
    limit = 4000 if centered else (5000 if truth else 1000)
    clf = LogisticRegression(
        C=1,
        solver="lbfgs" if truth else "liblinear",
        max_iter=limit,
        tol=1e-7 if centered else 1e-4,
        random_state=20261109 if centered else 42,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            clf.fit(x.astype(float) - mu if centered else x, y, sample_weight=weights)
            if clf.n_iter_.max() >= limit:
                raise ConvergenceWarning("iteration limit")
    except ConvergenceWarning:
        if not (truth and model.startswith("gemma")):
            raise
        return solve(x, y, weights)
    w = clf.coef_[0]
    return dict(weights=w, intercept=clf.intercept_[0] - (mu @ w if centered else 0))


def refit(tag, task, family, states, score_only, projected=False):
    folder = DATA / "features" / tag / task / family
    features = (
        states / tag / task / ("sae_features" if family == "sae" else family)
        if projected
        else folder
    )
    ordinary, items, folds = read_task(task)
    reference = pd.read_csv(DATA / "neutral_answers.csv").query("model == @tag and task == @task")
    y = reference.sort_values("row").reference_label.to_numpy()
    labels = ordinary.label.to_numpy()
    train = np.flatnonzero(
        ordinary.split == "train" if family == "sae" else ordinary.split != "test"
    )
    val = np.flatnonzero(ordinary.split == "validation")
    stack = (lambda xs: sparse.vstack(xs, format="csr")) if family == "sae" else np.concatenate

    def load(kind, person):
        stem = kind + "_" + person
        if family == "sae":
            return sparse.load_npz(features / (stem + ".npz"))
        source = states / tag / task / "raw" if family == "raw" else features
        return np.load(source / (stem + ".npy"), mmap_mode="r")

    xo = {p: load("ordinary", p) for p in PEOPLE} if not score_only else {}
    xp = {p: load("political", p) for p in PEOPLE}
    target = pd.read_csv(DATA / "predictions.csv").query(
        "model == @tag and task == @task and family == @family"
    )
    errors = 0
    for method in METHODS:
        people = PEOPLE if method.endswith("pooled") else PEOPLE[:1]
        saved = target[target.method == method].sort_values("row")
        for fold in [0, 1] if method.startswith("mixed") else [-1]:
            tr = np.flatnonzero((folds != fold) & (y >= 0)) if fold >= 0 else np.array([], int)
            te = np.flatnonzero(folds == fold) if fold >= 0 else np.arange(len(y))
            assert not set(items.category.iloc[tr]) & set(items.category.iloc[te])
            if method == "ordinary_neutral" or score_only:
                name = (
                    "baseline"
                    if method == "ordinary_neutral"
                    else method + (f"_fold{fold}" if fold >= 0 else "")
                )
                m = np.load(folder / (name + ".npz"))
                w, b = m["w"], m["b"]
                ids = m["feature_ids"] if family == "sae" else slice(None)
            else:
                x = stack([arr for p in people for arr in (xo[p][train], xp[p][tr])])
                z = np.tile(np.r_[labels[train], y[tr]], len(people))
                weight = np.full(len(z), 1 / len(people))
                if family == "word":
                    spec = word_fit(x, z, weight)
                elif family == "raw":
                    spec = raw_fit(x, z, weight, task, tag)
                else:
                    spec = sae_fit(
                        x,
                        z,
                        weight,
                        stack([xo[p][val] for p in people]),
                        np.tile(labels[val], len(people)),
                        np.full(len(val) * len(people), 1 / len(people)),
                    )
                del x
                w, b, ids = spec["weights"], spec["intercept"], spec.get("feature_ids", slice(None))
            for p in PEOPLE[1:]:
                pred = xp[p][te][:, ids] @ w + b >= 0
                errors += int(np.sum(pred != saved[p + "_prediction"].to_numpy()[te]))
    print(tag, task, family, "classification mismatches:", errors, flush=True)
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", choices=["word", "sae", "raw", "score-raw"])
    parser.add_argument("--model", choices=json.loads((DATA / "models.json").read_text()))
    parser.add_argument("--task", choices=["truth", "morality"])
    parser.add_argument("--states", type=Path, default=ROOT / "states")
    parser.add_argument(
        "--projected",
        action="store_true",
        help="Read newly projected word or SAE features from --states",
    )
    args = parser.parse_args()
    result = summarize()
    (ROOT / "build").mkdir(exist_ok=True)
    result.to_csv(ROOT / "build/flips.csv", index=False)
    if args.refit:
        family = args.refit.split("-")[-1]
        cases = result[result.family == family][["model", "task"]].drop_duplicates()
        if args.model:
            cases = cases[cases.model == args.model]
        if args.task:
            cases = cases[cases.task == args.task]
        if cases.empty:
            parser.error("No matching model/task for this family")
        errors = sum(
            refit(tag, task, family, args.states, args.refit == "score-raw", args.projected)
            for tag, task in cases.values
        )
        if errors:
            raise SystemExit(f"{errors} classifications differ from published results")
