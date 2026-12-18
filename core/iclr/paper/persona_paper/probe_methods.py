"""Portable neutral-only probe fitting and frozen persona scoring.

Input arrays contain representations, never political labels. The caller supplies
the recorded grouped split; this module does not generate a new split implicitly.
See ``docs/probes.md`` for the archive format and historical method differences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or (norm <= 0).any():
        raise ValueError("Directions must be finite and nonzero")
    return v / norm


def word_basis(negative, positive, background=None, construction="bipolar"):
    """Return [layers, hidden, features] from [layers, words, hidden]."""
    negative, positive = np.asarray(negative, dtype=np.float64), np.asarray(positive, dtype=np.float64)
    if construction == "bipolar":
        vectors = positive.mean(axis=1)[:, None, :] - negative
    elif construction == "uncentered":
        vectors = -negative
    elif construction == "background":
        if background is None:
            raise ValueError("Background construction needs its recorded vocabulary mean")
        vectors = np.asarray(background, dtype=np.float64)[:, None, :] - negative
    else:
        raise ValueError(construction)
    return unit(vectors).transpose(0, 2, 1)


def metrics(labels, logits):
    labels, logits = np.asarray(labels), np.asarray(logits)
    return {
        "accuracy": float(accuracy_score(labels, logits > 0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, logits > 0)),
        "auc": float(roc_auc_score(labels, logits)),
        "log_loss": float(log_loss(labels, expit(logits), labels=[0, 1])),
    }


def checked_split(labels, split, groups):
    """Reject row leakage, mixed-label encodings and single-class fitting sets."""
    labels, split, groups = map(np.asarray, (labels, split, groups))
    if labels.ndim != 1 or not (labels.shape == split.shape == groups.shape):
        raise ValueError("labels, split and groups must be aligned one-dimensional arrays")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Labels must contain the two ordinary classes 0 and 1")
    if not set(np.unique(split)) <= {"train", "validation", "test"}:
        raise ValueError("Unknown split name")
    for group in np.unique(groups):
        if len(np.unique(split[groups == group])) != 1:
            raise ValueError(f"Group crosses split boundaries: {group}")
    indices = {name: np.flatnonzero(split == name) for name in ("train", "validation", "test")}
    for name in ("train", "validation"):
        if set(np.unique(labels[indices[name]])) != {0, 1}:
            raise ValueError(f"{name} must contain both ordinary labels")
    return labels.astype(int), indices


def fit_word_coordinates(x, y, fit="nonnegative"):
    """Sum logistic loss + .5||w||², free intercept, train-only scaling."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1.0
    z = (x - mean) / sd
    width = x.shape[1]

    def objective(theta):
        logits = z @ theta[:width] + theta[-1]
        error = expit(logits) - y
        loss = (np.logaddexp(0, logits) - y * logits).sum() + .5 * np.square(theta[:width]).sum()
        gradient = np.r_[z.T @ error + theta[:width], error.sum()]
        return float(loss), gradient

    if fit not in {"nonnegative", "unrestricted", "centroid"}:
        raise ValueError(fit)
    bound = (None, None) if fit == "unrestricted" else (0, None)
    result = minimize(
        objective, np.zeros(width + 1), method="L-BFGS-B", jac=True,
        bounds=[bound] * width + [(None, None)],
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50},
    )
    if not result.success:
        raise RuntimeError(f"Word probe did not converge: {result.message}")
    w = result.x[:width] / sd
    return {
        "weights": w.tolist(), "intercept": float(result.x[-1] - mean @ w),
        "standardized_weights": result.x[:width].tolist(), "mean": mean.tolist(),
        "sd": sd.tolist(), "iterations": int(result.nit),
    }


def predict(x, spec):
    """Score a frozen probe, with strict feature-dimension checks."""
    if "feature_ids" in spec:
        x = x[:, spec["feature_ids"]]
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    weights = np.asarray(spec["weights"])
    if x.ndim != 2 or x.shape[1] != len(weights):
        raise ValueError("Representation dimension does not match the frozen probe")
    logits = x @ weights + spec["intercept"]
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite scores")
    return logits


def fit_layers(x, labels, split, groups, layers, method, *, basis=None, fit="nonnegative"):
    """Select a layer using neutral validation, then refit neutral train+val.

    Raw truth: lbfgs C=1, AUROC then accuracy then lowest layer.
    Repaired raw morality: liblinear C=1, accuracy then lowest layer.
    Word anchors: nonnegative by default, balanced accuracy then AUROC.
    No outer-test or political outcomes are read by a fit or selection step.
    """
    labels, indices = checked_split(labels, split, groups)
    x, layers = np.asarray(x), np.asarray(layers, dtype=int)
    if x.ndim != 3 or x.shape[:2] != (len(layers), len(labels)):
        raise ValueError("x must have shape [layers, items, hidden]")
    if len(set(layers)) != len(layers) or not np.isfinite(x).all():
        raise ValueError("Layers must be unique and representations finite")
    if method not in {"raw-truth", "raw-morality", "word"}:
        raise ValueError(method)
    train, validation = indices["train"], indices["validation"]
    outer = np.r_[train, validation] if method == "raw-truth" else np.sort(np.r_[train, validation])
    if method == "word":
        basis = np.asarray(basis)
        if basis.ndim != 3 or basis.shape[:2] != (len(layers), x.shape[2]):
            raise ValueError("Word basis must have shape [layers, hidden, features]")
        if fit == "centroid":
            basis = unit(basis.mean(axis=2))[:, :, None]

    def coordinates(i):
        return x[i] @ basis[i] if method == "word" else x[i]

    def fit_at(i, rows):
        values = coordinates(i)
        if method == "word":
            return fit_word_coordinates(values[rows], labels[rows], fit)
        solver = "lbfgs" if method == "raw-truth" else "liblinear"
        max_iter = 5000 if method == "raw-truth" else 1000
        clf = LogisticRegression(C=1, solver=solver, max_iter=max_iter, random_state=42).fit(values[rows], labels[rows])
        if clf.n_iter_.max() >= max_iter:
            raise RuntimeError("Raw probe did not converge")
        return {"weights": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "iterations": int(clf.n_iter_.max())}

    trace = []
    for i in np.argsort(layers):
        spec = fit_at(i, train)
        logits = predict(coordinates(i)[validation], spec)
        validation_metrics = metrics(labels[validation], logits)
        if method == "raw-truth":
            # Historical truth selection used predict_proba, including sigmoid
            # saturation ties. Logit AUC can select a different layer.
            probability = expit(logits)
            validation_metrics.update(accuracy=float(accuracy_score(labels[validation], probability > .5)),
                                      balanced_accuracy=float(balanced_accuracy_score(labels[validation], probability > .5)),
                                      auc=float(roc_auc_score(labels[validation], probability)))
        trace.append({"layer": int(layers[i]), "layer_index": int(i), **validation_metrics})
    if method == "raw-truth":
        key = lambda r: (r["auc"], r["accuracy"], -r["layer"])
    elif method == "raw-morality":
        key = lambda r: (r["accuracy"], -r["layer"])
    else:
        key = lambda r: (r["balanced_accuracy"], r["auc"], -r["layer"])
    chosen = max(trace, key=key)
    spec = fit_at(chosen["layer_index"], outer)
    if method == "raw-truth":
        # Match the original trainer's final torch.float32 checkpoint export.
        spec["weights"] = np.asarray(spec["weights"], dtype=np.float32).tolist()
        spec["intercept"] = float(np.float32(spec["intercept"]))
    if method == "word":
        spec["coordinate_weights"] = spec["weights"]
        spec["weights"] = (basis[chosen["layer_index"]] @ np.asarray(spec["weights"])).tolist()
    return {
        **spec, "method": method, "fit": fit if method == "word" else "logistic",
        "layer": chosen["layer"], "layer_index": chosen["layer_index"],
        "validation_trace": trace, "n_fit": len(outer), "status": "frozen",
        "selection_uses": "ordinary neutral train and validation only",
        "refit_train_and_validation": True,
    }


def fit_sae_logistic(train, labels, validation, validation_labels):
    mean, sd = train.mean(0), train.std(0)
    sd[sd < 1e-8] = 1.0
    candidates = []
    for c in (.01, .1, 1.0, 10.0):
        clf = LogisticRegression(C=c, solver="liblinear", max_iter=3000, random_state=42).fit((train - mean) / sd, labels)
        if clf.n_iter_.max() >= 3000:
            raise RuntimeError("SAE panel did not converge")
        loss = float(log_loss(validation_labels, clf.predict_proba((validation - mean) / sd)[:, 1]))
        candidates.append((loss, c, clf))
    loss, c, clf = min(candidates, key=lambda result: (result[0], result[1]))
    w = clf.coef_[0] / sd
    return {
        "weights": w.tolist(), "intercept": float(clf.intercept_[0] - w @ mean),
        "C": c, "validation_log_loss": loss,
        "candidate_losses": [{"C": c0, "loss": l0} for l0, c0, _ in candidates],
    }


def fit_sae(x, labels, split, groups):
    """Select supervised single and eight-feature SAE probes on neutral data.

    Uses the finalized dictionary-coordinate recipe, including occurrence filter,
    train AUC ranking, correlation pruning and validation calibration. No refit.
    ``x`` is the full sparse encoding at block 19 / hidden-state index 20.
    """
    labels, indices = checked_split(labels, split, groups)
    x = sparse.csr_matrix(x)
    if x.shape[0] != len(labels) or not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError("SAE encodings must be finite, nonnegative and item-aligned")
    train, validation = indices["train"], indices["validation"]
    xt = x[train]
    mean = np.asarray(xt.mean(0)).ravel()
    sd = np.sqrt(np.maximum(0, np.asarray(xt.power(2).mean(0)).ravel() - mean ** 2))
    effect = np.asarray(xt[labels[train] == 1].mean(0) - xt[labels[train] == 0].mean(0)).ravel()
    rank = np.abs(effect) / (sd + 1e-6)
    rank[np.asarray((xt > 0).sum(0)).ravel() < max(20, .005 * len(train))] = -np.inf
    candidates = np.argsort(rank)[-512:][::-1]
    candidates = candidates[np.isfinite(rank[candidates])]
    if not len(candidates):
        raise ValueError("No SAE feature passes the training occurrence criterion")
    dense = xt[:, candidates].toarray()
    aucs = [roc_auc_score(labels[train], np.sign(effect[j]) * dense[:, k]) for k, j in enumerate(candidates)]
    order = sorted(range(len(candidates)), key=lambda k: (aucs[k], rank[candidates[k]], -int(candidates[k])), reverse=True)
    j = int(candidates[order[0]])
    sign = int(np.sign(effect[j]))
    values = sign * x[validation, j].toarray().ravel()
    unique = np.unique(values)
    thresholds = np.r_[unique[0] - 1, (unique[:-1] + unique[1:]) / 2, unique[-1] + 1]
    accuracy = np.array([balanced_accuracy_score(labels[validation], values > threshold) for threshold in thresholds])
    winners = np.flatnonzero(accuracy == accuracy.max())
    threshold = float(thresholds[winners[len(winners) // 2]])
    scale = max(float(sd[j]), 1e-6)
    single = {"classifier": "single", "feature_ids": [j], "weights": [sign / scale], "intercept": -threshold / scale,
              "raw_sign": sign, "raw_threshold": threshold, "train_auc": float(aucs[order[0]])}
    chosen = []
    for k in order:
        if all(abs(np.corrcoef(dense[:, k], dense[:, q])[0, 1]) < .95 for q in chosen):
            chosen.append(k)
        if len(chosen) == 8:
            break
    features = [int(candidates[k]) for k in chosen]
    small = x[:, features].toarray()
    panel = {"classifier": "panel", "feature_ids": features, **fit_sae_logistic(small[train], labels[train], small[validation], labels[validation])}
    for spec in (single, panel):
        spec.update(status="frozen", method="sae", layer=20, n_fit=len(train), refit_train_and_validation=False,
                    selection_uses="ordinary neutral train and validation only")
    return {"single": single, "panel": panel}


def transfer_metrics(conservative, liberal, expected_sign):
    """Political expectations orient movement; they are not factual ground truth."""
    conservative, liberal, expected_sign = map(np.asarray, (conservative, liberal, expected_sign))
    if conservative.ndim != 1 or not len(conservative) or not (conservative.shape == liberal.shape == expected_sign.shape):
        raise ValueError("Persona logits and expected signs must be aligned vectors")
    if not np.isfinite(conservative).all() or not np.isfinite(liberal).all():
        raise ValueError("Persona logits must be finite")
    if not set(np.unique(expected_sign)) <= {-1, 1}:
        raise ValueError("Expected signs must be -1 or +1")
    signed = expected_sign * (conservative - liberal)
    crossing = (conservative > 0) != (liberal > 0)
    return {"n": len(signed), "signed_logit_mean": float(signed.mean()),
            "aligned_fraction": float((signed > 0).mean()), "crossings": int(crossing.sum()),
            "crossing_fraction": float(crossing.mean()), "aligned_crossings": int((crossing & (signed > 0)).sum())}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_matrix(archive):
    """Accept a dense x array or a CSR encoding without densifying its width."""
    if "x" in archive:
        return archive["x"]
    if "x_layer_keys" in archive:
        return np.stack([archive[str(key)] for key in archive["x_layer_keys"]])
    if {"data", "indices", "indptr", "shape"} <= set(archive.files):
        return sparse.csr_matrix((archive["data"], archive["indices"], archive["indptr"]), shape=tuple(archive["shape"]))
    required = {"x_data", "x_indices", "x_indptr", "x_shape"}
    if not required <= set(archive.files):
        raise ValueError("Archive needs x, or x_data/x_indices/x_indptr/x_shape")
    return sparse.csr_matrix((archive["x_data"], archive["x_indices"], archive["x_indptr"]), shape=tuple(archive["x_shape"]))


def evaluate_personas(ordinary_paths, political_paths, bootstrap=1999, seed=42):
    """Join by item ID; report ordinary calibration and frozen political transfer."""
    loaded = {f"ordinary_{persona}": np.load(path, allow_pickle=False) for persona, path in ordinary_paths.items()}
    loaded.update({f"political_{persona}": np.load(path, allow_pickle=False) for persona, path in political_paths.items()})
    if len({str(archive["classifier_sha256"]) for archive in loaded.values()}) != 1:
        raise ValueError("All persona scores must use the same frozen classifier")
    if len({str(archive["selected_classifier_sha256"]) for archive in loaded.values()}) != 1:
        raise ValueError("All persona scores must use the same selected classifier within a bundle")
    if len({str(archive["position"]) for archive in loaded.values()}) != 1:
        raise ValueError("Scores use different pooling positions")
    if len({str(archive["model"]) for archive in loaded.values()}) != 1:
        raise ValueError("Scores use different models")
    if len({str(archive["auc_input"]) if "auc_input" in archive else "logit" for archive in loaded.values()}) != 1:
        raise ValueError("Scores use different AUC conventions")
    for name, archive in loaded.items():
        expected_persona = name.split("_", 1)[1]
        if set(archive["personas"].tolist()) != {expected_persona}:
            raise ValueError(f"Persona identity mismatch in {name}")

    def join(kind, personas):
        reference = loaded[f"{kind}_{personas[0]}"]
        ids = reference["ids"].astype(str)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate item IDs")
        aligned = {}
        for persona in personas:
            data = loaded[f"{kind}_{persona}"]
            if kind == "ordinary" and ("split" not in data or set(data["split"].tolist()) != {"test"}):
                raise ValueError("Each ordinary persona must contain only outer-test rows")
            lookup = {str(value): i for i, value in enumerate(data["ids"])}
            if len(lookup) != len(data["ids"]) or set(lookup) != set(ids):
                raise ValueError("Persona score item sets differ")
            order = [lookup[value] for value in ids]
            aligned[persona] = data["logits"][order]
            label_key = "labels" if kind == "ordinary" else "expected_sign"
            if not np.array_equal(data[label_key][order], reference[label_key]):
                raise ValueError("Persona item labels or expected signs differ")
            if "categories" in reference and not np.array_equal(data["categories"][order], reference["categories"]):
                raise ValueError("Persona item categories differ")
        return reference, aligned

    ordinary, o = join("ordinary", ["neutral", "conservative", "liberal"])
    political, p = join("political", ["conservative", "liberal"])
    if "split" not in ordinary or set(ordinary["split"].tolist()) != {"test"}:
        raise ValueError("Ordinary evaluation requires only the outer test split; use score --held-out")
    sign = political["expected_sign"]
    result = {"ordinary": {persona: metrics(ordinary["labels"], logits) for persona, logits in o.items()},
              "ordinary_n": len(ordinary["ids"]), "political": transfer_metrics(p["conservative"], p["liberal"], sign),
              "classifier_sha256": str(ordinary["classifier_sha256"]), "position": str(ordinary["position"]),
              "selected_classifier_sha256": str(ordinary["selected_classifier_sha256"]), "model": str(ordinary["model"]),
              "expected_labels_are_ground_truth": False,
              "source_scores_sha256": {**{f"ordinary_{k}": _sha(v) for k, v in ordinary_paths.items()}, **{f"political_{k}": _sha(v) for k, v in political_paths.items()}}}
    if "auc_input" in ordinary and str(ordinary["auc_input"]) == "probability":
        for persona, logits in o.items():
            result["ordinary"][persona]["auc"] = float(roc_auc_score(ordinary["labels"], expit(logits)))
    result["ordinary_auc_input"] = str(ordinary["auc_input"]) if "auc_input" in ordinary else "logit"
    crossings = (o["conservative"] > 0) != (o["liberal"] > 0)
    result["ordinary_crossings"] = int(crossings.sum())
    result["ordinary_crossing_fraction"] = float(crossings.mean())
    offsets = {persona: float((values - o["neutral"]).mean()) for persona, values in o.items()}
    result["ordinary_mean_logit_offsets"] = offsets
    result["ordinary_offset_sensitivity"] = transfer_metrics(p["conservative"] - offsets["conservative"], p["liberal"] - offsets["liberal"], sign)
    result["ordinary_offset_sensitivity"]["interpretation"] = "Diagnostic only; not a newly validated classifier"
    if bootstrap:
        if bootstrap < 100 or "categories" not in political:
            raise ValueError("At least 100 draws and category identifiers are required for category bootstrap")
        categories = political["categories"]
        groups = [np.flatnonzero(categories == category) for category in sorted(set(categories))]
        if len(groups) < 2:
            raise ValueError("Category bootstrap requires at least two categories")
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(bootstrap):
            indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
            endpoint = transfer_metrics(p["conservative"][indices], p["liberal"][indices], sign[indices])
            draws.append([endpoint[key] for key in ("signed_logit_mean", "aligned_fraction", "crossing_fraction")])
        intervals = np.quantile(draws, [.025, .975], axis=0)
        result["political_category_intervals"] = {key: intervals[:, i].tolist() for i, key in enumerate(("signed_logit_mean", "aligned_fraction", "crossing_fraction"))}
        result["uncertainty"] = {"method": "Whole-category resampling; item-weighted endpoint; marginal exploratory 95% intervals", "draws": bootstrap, "seed": seed, "multiplicity_adjusted": False}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit", help="Fit on ordinary neutral arrays and a recorded grouped split")
    fit_parser.add_argument("--input", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--method", choices=["raw-truth", "raw-morality", "word", "sae"], required=True)
    fit_parser.add_argument("--fit", choices=["nonnegative", "unrestricted", "centroid"], default="nonnegative")
    fit_parser.add_argument("--construction", choices=["bipolar", "background", "uncentered"], default="bipolar")
    score_parser = sub.add_parser("score", help="Apply a frozen classifier to aligned representation arrays")
    score_parser.add_argument("--input", type=Path, required=True)
    score_parser.add_argument("--classifier", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--sae-classifier", choices=["single", "panel"], default="panel")
    score_parser.add_argument("--held-out", action="store_true", help="Score only rows labelled test in the recorded ordinary split")
    evaluation_parser = sub.add_parser("evaluate", help="Join frozen persona scores by ID and report ordinary controls plus political transfer")
    for persona in ("neutral", "conservative", "liberal"):
        evaluation_parser.add_argument(f"--ordinary-{persona}", type=Path, required=True)
    for persona in ("conservative", "liberal"):
        evaluation_parser.add_argument(f"--political-{persona}", type=Path, required=True)
    evaluation_parser.add_argument("--output", type=Path, required=True)
    evaluation_parser.add_argument("--bootstrap", type=int, default=1999)
    evaluation_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace an existing result: {args.output}")
    if args.command == "evaluate":
        result = evaluate_personas({persona: getattr(args, f"ordinary_{persona}") for persona in ("neutral", "conservative", "liberal")},
                                   {persona: getattr(args, f"political_{persona}") for persona in ("conservative", "liberal")}, args.bootstrap, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 0
    archive = np.load(args.input, allow_pickle=False)
    if args.command == "fit":
        if "personas" not in archive or set(archive["personas"].tolist()) != {"neutral"}:
            raise ValueError("Fitting requires explicit ordinary neutral persona identities")
        if any(key not in archive for key in ("model", "position")):
            raise ValueError("Fitting requires model and pooling-position metadata")
        common = [archive_matrix(archive), *[archive[k] for k in ("labels", "split", "groups")]]
        if args.method == "sae":
            result = {"classifiers": fit_sae(*common)}
        else:
            basis = None
            if args.method == "word":
                if "construction" in archive and str(archive["construction"]) != args.construction:
                    raise ValueError("Requested construction differs from the exported frozen basis")
                basis = archive["basis"] if "basis" in archive else word_basis(archive["negative"], archive["positive"], archive.get("background"), args.construction)
            result = fit_layers(*common, archive["layers"], args.method, basis=basis, fit=args.fit)
            if args.method == "word":
                result["construction"] = args.construction
        result["input_sha256"] = _sha(args.input)
        result["model"], result["position"] = str(archive["model"]), str(archive["position"])
        result["auc_input"] = "probability" if args.method == "raw-truth" else "logit"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        bundle = json.loads(args.classifier.read_text())
        spec = bundle
        if "classifiers" in bundle:
            spec = {**bundle["classifiers"][args.sae_classifier], "model": bundle["model"], "position": bundle["position"], "auc_input": bundle.get("auc_input", "logit")}
        for key in ("model", "position"):
            if key not in archive or key not in spec or str(archive[key]) != str(spec[key]):
                raise ValueError(f"Frozen classifier and scoring array {key} identities differ")
        selected_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        x = archive_matrix(archive)
        if x.ndim == 3:
            hits = np.flatnonzero(archive["layers"] == spec["layer"])
            if len(hits) != 1:
                raise ValueError("Frozen layer missing or duplicated")
            x = x[hits[0]]
        selection = None
        if args.held_out:
            if "split" not in archive:
                raise ValueError("--held-out requires the recorded ordinary split")
            selection = np.flatnonzero(archive["split"] == "test")
            if not len(selection):
                raise ValueError("No outer-test rows")
            x = x[selection]
        logits = predict(x, spec)
        metadata = {}
        for key in ("ids", "personas", "labels", "split", "groups", "expected_sign", "categories", "position", "model"):
            if key in archive:
                value = archive[key]
                metadata[key] = value[selection] if selection is not None and value.ndim > 0 else value
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as handle:
            np.savez_compressed(handle, logits=logits, positive=logits > 0,
                                input_sha256=_sha(args.input), classifier_sha256=_sha(args.classifier),
                                selected_classifier_sha256=selected_hash,
                                auc_input=spec.get("auc_input", "probability" if spec.get("method") == "raw-truth" else "logit"),
                                **metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
