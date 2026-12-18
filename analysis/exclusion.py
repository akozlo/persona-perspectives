"""Recompute Appendix E statistics from the nine difference matrices."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data/exclusion"


def focal_null(matrices, permutations, batch=512):
    """Mean of seven Pearson r's, NOT correlation with a normalized mean matrix."""
    n = matrices.shape[1]
    ij = np.tril_indices(n, -1)
    edges = matrices[:, ij[0], ij[1]]
    means = edges.mean(axis=1)
    norms = np.linalg.norm(edges - means[:, None], axis=1)
    assert np.all(norms > 0)
    unit = (edges - means[:, None]) / norms[:, None]
    references = (unit.sum(axis=0)[None, :] - unit) / (len(matrices) - 1)
    observed = np.einsum("ij,ij->i", unit, references)
    null = np.empty((len(permutations), len(matrices)))
    for start in range(0, len(permutations), batch):
        stop = min(start + batch, len(permutations))
        p = permutations[start:stop]
        for m in range(len(matrices)):
            randomized = (matrices[m, p[:, ij[0]], p[:, ij[1]]] - means[m]) / norms[m]
            null[start:stop, m] = randomized @ references[m]
    return observed, null


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps, kind="stable")
    adjusted = np.empty_like(ps)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1)))
    return adjusted


def check(full):
    table = pd.read_csv(DATA / "results.csv")
    source = np.load(DATA / "comparison.npz")
    tags, names = source["model_tags"].tolist(), source["names"].tolist()
    depth = source["reference_blocks"].tolist().index(24)
    matrices = source["original_differences"][:, depth]
    assert tags[-1] == "canonical_cbow" and len(table) == 80
    for condition in json.loads((DATA / "conditions.json").read_text()):
        keep = [i for i, name in enumerate(names) if name not in condition["excluded"]]
        d = matrices[:, keep][:, :, keep]
        n = len(keep)
        i, j = np.tril_indices(n, -1)
        edges = d[:, i, j]
        means = edges.mean(1)
        norms = np.linalg.norm(edges - means[:, None], axis=1)
        unit = (edges - means[:, None]) / norms[:, None]
        rng = np.random.default_rng(20261110)
        permutations = np.array(
            [rng.permutation(n) for _ in range(99999 if full else 1)], dtype=np.uint8
        )
        obs, null = focal_null(d[:8], permutations)
        other = unit[:8] @ unit[8]
        rows = table[table.condition == condition["id"]]
        assert rows.model.tolist() == tags[:8] * 2
        np.testing.assert_allclose(rows.observed_r, np.r_[obs, other], rtol=0, atol=2e-12)
        if full:
            counts = np.zeros(8, int)
            for start in range(0, len(permutations), 512):
                p = permutations[start : start + 512]
                randomized = (d[8, p[:, i], p[:, j]] - means[8]) / norms[8]
                counts += (randomized @ unit[:8].T >= other).sum(0)
            np.testing.assert_array_equal(
                rows.upper_exceedances, np.r_[(null >= obs).sum(0), counts]
            )
    np.testing.assert_allclose(
        holm((table.upper_exceedances + 1) / (table.permutations + 1)), table.p_upper_tail_holm80
    )
    print("Verified 80 correlations and Holm correction. Regenerated permutations:", full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    check(parser.parse_args().full)
