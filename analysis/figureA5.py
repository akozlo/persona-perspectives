#!/usr/bin/env python3
"""Big Five appendix table (prediction checks) and |delta cos| bar chart.
Reads only saved results: analysis/preregistered_results.csv,
llm_direction_test_p1/scores.csv, analysis/persona_vs_baseline_magnitude.csv.
Focal cell: Llama-3.1-8B-Instruct, lt pooling, block 24.
Big Five conditions use only prompt wording P1."""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT
ROOT = PROJ / "data/big5"
sys.path.insert(0, str(PROJ / "core/iclr/paper"))
from persona_paper.style import apply_style, save_figure, COLORS
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = PROJ / "build"
SUP = OUT / "supplementary_files"
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
TNAME = {
    "openness": "Openness",
    "conscientiousness": "Conscientiousness",
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "neuroticism": "Neuroticism",
}
MINUS = "−"


def axis(a):
    return a.replace("-", "–")


def pair(p):
    a, b = p.split(" x ")
    return f"{axis(a)} × {axis(b)}"


def num(x):
    s = f"{abs(x):.2f}".lstrip("0")
    return ("+" if x > 0 else MINUS) + s


def load():
    """P1 wording only: delta = cos_high_p1 - cos_low_p1 (delta_p1 column)."""
    pre = [
        r
        for r in csv.DictReader(open(ROOT / "analysis/preregistered_results.csv"))
        if r["family"] == "primary_good_bad"
    ]
    allp = [
        r
        for r in csv.DictReader(open(ROOT / "analysis/all_pair_deltas.csv"))
        if r["pool"] == "lt" and r["layer"] == "24"
    ]
    llm = list(csv.DictReader(open(ROOT / "llm_direction_test_p1/scores.csv")))
    rows = []
    for t in TRAITS:
        tr = [r for r in allp if r["trait"] == t]
        absd = sorted((abs(float(r["delta_p1"])) for r in tr), reverse=True)
        P = sorted([r for r in pre if r["trait"] == t], key=lambda r: int(r["rank"]))
        L = sorted([r for r in llm if r["trait"] == t], key=lambda r: int(r["rank"]))
        for p, l in zip(P, L):
            a, b = p["pair"].split(" x ")
            m = next(r for r in tr if {r["axis_a"], r["axis_b"]} == {a, b})
            d, s = float(m["delta_p1"]), int(p["predicted_sign"])
            dl = float(l["delta"])
            votes = int(l["votes_higher"]) if l["truth"] == "HIGHER" else int(l["votes_lower"])
            rows.append(
                dict(
                    trait=TNAME[t],
                    rank=int(p["rank"]),
                    predicted_pair=pair(p["pair"]),
                    predicted_sign="+" if s > 0 else MINUS,
                    observed_delta=d,
                    observed_rank_of_528=1 + sum(x > abs(d) for x in absd),
                    observed_same_direction=bool((d > 0) == (s > 0)),
                    top_pair=pair(l["pair"]),
                    top_delta=dl,
                    llm_votes_correct=votes,
                    llm_majority_correct=l["majority_correct"] == "True",
                )
            )
    return rows


def table(rows):
    apply_style()
    dv = FontProperties(family="DejaVu Sans", size=9)
    cols = [
        (0.00, "Trait"),
        (0.135, "Top 3 predicted differences\nwith good\u2013bad axis"),
        (0.385, "Observed in\nsame direction"),
        (0.505, "Top 3 greatest differences\noverall"),
        (0.825, "Predicted correct\ndirection"),
    ]
    nrow = len(rows)
    rh = 0.36
    H = 0.75 + rh * nrow + 0.25 * 4
    fig = plt.figure(figsize=(9.2, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(H, 0)
    ax.axis("off")
    y = 0.15
    for x, h in cols:
        ax.text(x, y, h, fontsize=8.5, fontweight="medium", va="top", ha="left")
    y = 0.62
    ax.plot([0, 1], [y, y], color=COLORS["ink"], lw=0.8)
    for i, r in enumerate(rows):
        if r["rank"] == 1 and i:
            y += 0.25
            ax.plot([0, 1], [y - 0.125, y - 0.125], color="#C9CED3", lw=0.5)
        yc = y + rh / 2
        if r["rank"] == 1:
            ax.text(0, yc, r["trait"], fontsize=8.5, fontweight="medium", va="center")
        ax.text(
            0.135, yc, f"{r['predicted_pair']}  ({r['predicted_sign']})", fontsize=8, va="center"
        )
        ok = r["observed_same_direction"]
        ax.text(
            0.385,
            yc,
            "✓" if ok else "✗",
            fontproperties=dv,
            va="center",
            color=COLORS["ink"] if ok else "#A45F59",
        )
        ax.text(
            0.41,
            yc,
            f"{num(r['observed_delta'])}",
            fontsize=7.5,
            va="center",
            color=COLORS["muted"],
        )
        ax.text(0.505, yc, f"{r['top_pair']}  ({num(r['top_delta'])})", fontsize=8, va="center")
        ok = r["llm_majority_correct"]
        ax.text(
            0.825,
            yc,
            "✓" if ok else "✗",
            fontproperties=dv,
            va="center",
            color=COLORS["ink"] if ok else "#A45F59",
        )
        ax.text(
            0.85,
            yc,
            f"{r['llm_votes_correct']}/10",
            fontsize=7.5,
            va="center",
            color=COLORS["muted"],
        )
        y += rh
    ax.plot([0, 1], [y + 0.08, y + 0.08], color=COLORS["ink"], lw=0.8)
    return save_figure(fig, OUT / "big5_persona_prediction_table_llama31_8b")


def bars():
    apply_style()
    mag = {
        r["persona"]: r
        for r in csv.DictReader(open(ROOT / "analysis/persona_vs_baseline_magnitude.csv"))
        if r["layer"] == "24"
    }
    items = []
    for t in TRAITS:
        for pole in ("high", "low"):
            r = mag[f"{t}_{pole}"]
            items.append(
                (
                    f"{pole.capitalize()} {TNAME[t]}",
                    float(r["p1"]),
                    None,
                    None,
                    "#4E7F6E" if pole == "high" else "#A9C6BA",
                )
            )
    refs = [
        ("Liberal", "liberal", COLORS["liberal"]),
        ("Conservative", "conservative", COLORS["conservative"]),
        ("Helpful AI assistant", "helpful", "#9A96A3"),
        ("Date and time", "context_datetime", "#9A96A3"),
    ]
    gap = len(items)
    for lab, k, c in refs:
        items.append((lab, float(mag[k]["mean_abs_diff_vs_baseline"]), None, None, c))
    ys = [i + (0.7 if i >= gap else 0) for i in range(len(items))]
    fig, ax = plt.subplots(figsize=(5.2, 5.1))
    for y, (lab, v, lo, hi, c) in zip(ys, items):
        ax.barh(y, v, height=0.72, color=c, edgecolor="white", linewidth=0.8)
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=COLORS["ink"], lw=0.8)
            ax.plot([lo, lo], [y - 0.15, y + 0.15], color=COLORS["ink"], lw=0.8)
            ax.plot([hi, hi], [y - 0.15, y + 0.15], color=COLORS["ink"], lw=0.8)
        end = hi if hi is not None else v
        ax.text(
            end + 0.003,
            y,
            f"{v:.3f}".lstrip("0"),
            va="center",
            fontsize=7.5,
            color=COLORS["muted"],
            zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
        )
    ax.set_yticks(ys, [it[0] for it in items])
    ax.invert_yaxis()
    # Equal-weight condition means, using precisely the conditions displayed.
    groups = [
        ("Big Five", items[:gap], "#4E7F6E", "right", -0.003, (0, (4, 3))),
        ("Political", items[gap : gap + 2], "#80638D", "left", 0.003, (3.5, (4, 3))),
        ("Neutral", items[gap + 2 :], "#77717F", "center", 0, (0, (4, 3))),
    ]
    group_rows = []
    ax.set_ylim(ys[-1] + 2.8, -0.8)
    for name, members, color, ha, dx, dash in groups:
        mean = sum(it[1] for it in members) / len(members)
        ax.axvline(mean, color=color, linestyle=dash, alpha=0.55, lw=0.8, zorder=3)
        ax.text(
            mean + dx,
            ys[-1] + 1.65,
            f"{name}\nmean {mean:.3f}",
            ha=ha,
            va="center",
            fontsize=7.5,
            color=color,
            linespacing=1.2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
            zorder=4,
        )
        group_rows.append(
            dict(
                group=name,
                n_conditions=len(members),
                mean=mean,
                conditions="; ".join(it[0] for it in members),
            )
        )
    with open(
        SUP / "big5_persona_axis_change_magnitude_llama31_8b_group_means.csv", "w", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0]))
        w.writeheader()
        w.writerows(group_rows)
    ax.tick_params(axis="y", length=0, labelcolor=COLORS["ink"], labelsize=8.5)
    ax.set_xlim(0, 0.2)
    ax.xaxis.grid(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(
        "Mean |Δ cosine| vs. no system prompt (528 axis pairs)", labelpad=7, color="#606060"
    )
    return save_figure(fig, OUT / "big5_persona_axis_change_magnitude_llama31_8b"), items


if __name__ == "__main__":
    rows = load()
    SUP.mkdir(parents=True, exist_ok=True)
    stem = SUP / "big5_persona_prediction_table_llama31_8b"
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = [
        "| Trait | Top 3 predicted differences with good–bad axis | Observed in same direction | Top 3 greatest differences overall | Predicted correct direction |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['trait'] if r['rank']==1 else ''} | {r['predicted_pair']} ({r['predicted_sign']}) | "
            f"{'✓' if r['observed_same_direction'] else '✗'} ({num(r['observed_delta'])}) | "
            f"{r['top_pair']} ({num(r['top_delta'])}) | {'✓' if r['llm_majority_correct'] else '✗'} ({r['llm_votes_correct']}/10) |"
        )
    stem.with_suffix(".md").write_text("\n".join(md) + "\n")
    print(table(rows))
    files, items = bars()
    print(files)
    with open(SUP / "big5_persona_axis_change_magnitude_llama31_8b.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "mean_abs_delta_cos_vs_no_system", "min_wording", "max_wording"])
        for lab, v, lo, hi, _ in items:
            w.writerow([lab, v, lo, hi])
