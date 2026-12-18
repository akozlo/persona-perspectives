"""Recompute focal P1 axes, magnitudes, and both Table A1 direction checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from judge import prepare, score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/big5"


def analyze(banks, dest, replay):
    names = json.loads((DATA / "anchors.json").read_text())
    axes = json.loads((ROOT / "data/words/llm_axes.json").read_text())["axes"]
    labels = [a["name"] for a in axes]
    pairs = np.array([[[names.index(w) for w in pair] for pair in a["pairs"]] for a in axes])
    signs = np.array([a["sign"] for a in axes])
    matrices = {}
    for path in sorted(banks.glob("*.npz")):
        with np.load(path) as bank:
            x = (bank["x"] if "x" in bank else bank["lt"][:, 5]).astype(float)
        assert x.shape == (563, 4096)
        vectors = (x[pairs[:, :, 0]] - x[pairs[:, :, 1]]).mean(axis=1) * signs[:, None]
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        matrices[path.stem] = unit @ unit.T
    assert len(matrices) == 15
    tri = np.triu_indices(33, 1)
    out = dest / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    mag = (
        pd.read_csv(DATA / "analysis/persona_vs_baseline_magnitude.csv")
        .query("layer==24")
        .set_index("persona")
    )
    rows = []
    for key, mat in matrices.items():
        if key == "baseline":
            continue
        value = np.abs(mat - matrices["baseline"])[tri].mean()
        rows.append(dict(persona=key, mean_abs_diff_vs_baseline=value))
        if replay:
            expected = (
                mag.loc[key[:-3], "p1"]
                if key.endswith("_p1")
                else mag.loc[key, "mean_abs_diff_vs_baseline"]
            )
            np.testing.assert_allclose(value, expected, atol=1e-10, rtol=0)
    pd.DataFrame(rows).to_csv(out / "magnitudes.csv", index=False)
    changes = pd.read_csv(DATA / "analysis/all_pair_deltas.csv")[
        ["pool", "layer", "trait", "axis_a", "axis_b", "delta_p1"]
    ]
    results = []
    for row in changes.itertuples():
        diff = matrices[row.trait + "_high_p1"] - matrices[row.trait + "_low_p1"]
        results.append(diff[labels.index(row.axis_a), labels.index(row.axis_b)])
    if replay:
        np.testing.assert_allclose(results, changes.delta_p1, atol=1e-10, rtol=0)
    changes["delta_p1"] = results
    changes.to_csv(out / "all_pair_deltas.csv", index=False)
    target = dest / "llm_direction_test_p1"
    target.mkdir(exist_ok=True)
    prepare(dest, target)
    if replay:
        votes = json.loads((DATA / "votes.json").read_text())
        assert len(votes) == 50
        (target / "responses.jsonl").write_text(
            "".join(json.dumps(dict(v, status="ok")) + "\n" for v in votes)
        )
        score(target)
        pd.testing.assert_frame_equal(
            pd.read_csv(target / "scores.csv"),
            pd.read_csv(DATA / "llm_direction_test_p1/scores.csv"),
        )
        import figureA5

        pd.testing.assert_frame_equal(
            pd.DataFrame(figureA5.load()), pd.read_csv(DATA / "table_A1.csv")
        )
        print("Verified 14 magnitudes, 2,640 P1 differences, and 15 majority votes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, help="New extraction directory, without saved votes")
    args = parser.parse_args()
    analyze((args.run or DATA) / "banks", args.run or ROOT / "build/big5", args.run is None)
