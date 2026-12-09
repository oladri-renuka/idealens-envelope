"""Figures from the aggregate result files (no document text is read except TwiceTold's public per-story scores).

  python -m envelope.figures runs data figures

Fig 1  E3 envelope: fire rate of IdeaLens and ProseLens against handed-over share f, and fitted against measured h.
Fig 2  E1: outline movement (net items kept) and verdict flips per perturbation arm.
Fig 3  E0: share of documents whose verdict flips across extractions, by distance from the cut, ours vs paper.
Fig 4  E2: TwiceTold rewrite detection by genre stratum, our pipeline vs the paper's published per-story scores.
Each figure is written as PDF (for the paper) and PNG (for the README).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from .progress import stage       # noqa: E402
from .stats import wilson         # noqa: E402

# reference categorical palette, slots 1-2 in fixed order; ink and grid tokens (light surface)
IDEA, PROSE = "#2a78d6", "#eb6834"
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CUT = 0.13711697951409052

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 6})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   wrote {out / name}.pdf/.png", flush=True)


def _rate(x):
    k, n, lo, hi = x
    return k / n, lo, hi


def fig_e3(runs: Path, out: Path):
    e = json.loads((runs / "e3" / "e3_results.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    lv = e["by_level"]
    f = np.array([x["level"] for x in lv])
    for det, col, name in (("idealens", IDEA, "IdeaLens (ideas)"), ("proselens", PROSE, "ProseLens (prose)")):
        r = np.array([_rate(x[det]) for x in lv])
        a.fill_between(f, r[:, 1], r[:, 2], color=col, alpha=0.15, linewidth=0)
        a.plot(f, r[:, 0], "-o", color=col, label=name, markeredgecolor=SURF, markeredgewidth=1.5)
        s = _rate(e["sources"][det])
        a.plot([1.12], [s[0]], marker="D", color=col, markeredgecolor=SURF, markeredgewidth=1.5, clip_on=False)
    a.annotate("human\nsources", (1.12, 0.06), ha="center", va="bottom", fontsize=7.5, color=INK2, annotation_clip=False)
    a.set_xlim(-0.05, 1.18); a.set_ylim(-0.03, 1.05)
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xlabel("share of the human outline handed to the model, f"); a.set_ylabel("flagged as AI")
    a.set_title("Fire rate by handover level (Wilson 95%)", loc="left")
    a.legend(loc="center left", fontsize=8)

    fit = e["fits"]["0.500"]
    hh = np.linspace(0, 1, 201)
    for det, col in (("idealens", IDEA), ("proselens", PROSE)):
        w = fit[f"{det}_w"]
        b.plot(hh, 1 / (1 + np.exp(-(w[0] + w[1] * hh))), color=col)
    h50, (lo, hi) = fit["idealens_h50"], fit["idealens_h50_ci"]
    b.axvspan(lo, hi, color=IDEA, alpha=0.12, linewidth=0)
    b.axvline(h50, color=IDEA, linewidth=1, linestyle=":")
    b.annotate(f"IdeaLens h50\n{h50:.2f} [{lo:.2f}, {hi:.2f}]", (hi + 0.02, 0.70), fontsize=8, color=INK)
    b.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    b.annotate("label cut\nh = 0.5", (0.51, 0.25), fontsize=7.5, color=INK2)
    b.axvline(0.531, color=AXIS, linewidth=1)
    b.annotate("re-extraction\nceiling 0.53", (0.545, 0.05), fontsize=7.5, color=INK2)
    b.set_xlim(0, 1); b.set_ylim(-0.03, 1.05)
    b.set_xlabel("measured human-idea share of the outline, h"); b.set_ylabel("fitted P(flagged as AI)")
    b.set_title("Logistic fit on measured h (bootstrap by source)", loc="left")
    fig.tight_layout()
    _save(fig, out, "fig1_e3_envelope")


def fig_e1(runs: Path, out: Path):
    e = json.loads((runs / "e1" / "e1_results.json").read_text())
    arms = ["dipper", "synonym", "reorder", "format"]
    names = {"dipper": "DIPPER paraphrase", "synonym": "synonym swap", "reorder": "sentence reorder",
             "format": "reformat"}
    y = np.arange(len(arms))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for yi, arm in zip(y, arms):
        k = e["net"][arm]["kept"]
        a.errorbar(k["mean"], yi, xerr=[[k["mean"] - k["lo"]], [k["hi"] - k["mean"]]], fmt="o", color=INK2,
                   ecolor=INK2, elinewidth=1.5, capsize=0, markeredgecolor=SURF, markeredgewidth=1.5)
        a.annotate(f"{k['mean']:+.3f}", (k["mean"], yi + 0.18), ha="center", fontsize=7.5, color=INK2)
    a.axvspan(-0.05, 0.05, color=GRID, alpha=0.7, linewidth=0)
    a.axvline(0, color=AXIS, linewidth=1)
    a.annotate("±0.05 preservation margin", (0, len(arms) - 0.45), ha="center", fontsize=7.5, color=INK2)
    a.set_yticks(y); a.set_yticklabels([names[x] for x in arms])
    a.set_xlabel("outline items kept, net of re-extraction (cluster bootstrap 95%)")
    a.set_title("Does the outline move?", loc="left")
    a.set_ylim(-0.6, len(arms) - 0.2)

    off = 0.13
    for det, col, name, d in (("idealens", IDEA, "IdeaLens", off), ("proselens", PROSE, "ProseLens", -off)):
        for yi, arm in zip(y, arms):
            m = e["arms"][arm][f"{det}_flip"]
            b.errorbar(m["mean"], yi + d, xerr=[[m["mean"] - m["lo"]], [m["hi"] - m["mean"]]], fmt="o", color=col,
                       elinewidth=1.5, capsize=0, markeredgecolor=SURF, markeredgewidth=1.5,
                       label=name if arm == arms[0] else None)
        m = e["arms"]["dipper"][f"{det}_flip"]
        b.annotate(f"{100 * m['mean']:.1f}%", (m["hi"] + 0.01, y[0] + d), va="center", fontsize=7.5, color=INK2)
    b.set_xlim(-0.01, 0.42)
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("verdict flipped from AI to human (95%)")
    b.set_title("Does the verdict move?", loc="left")
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save(fig, out, "fig2_e1_movement")


def fig_e0(runs: Path, out: Path):
    e = json.loads((runs / "e0" / "e0_results.json").read_text())
    bins = e["by_mean_distance"]
    x = np.arange(len(bins))
    fig, a = plt.subplots(figsize=(5.6, 3.1))
    for key, nkey, col, name, d in (("any_flip", "n", IDEA, "ours: open extractor, 4 runs", -0.12),
                                    ("paper_any_flip", "paper_n", PROSE, "paper: Gemini, 5 runs (§I.5)", 0.12)):
        v = np.array([b[key] for b in bins])
        n = np.array([b[nkey] for b in bins])
        k = np.rint(v * n).astype(int)
        ci = np.array([wilson(int(ki), int(ni)) for ki, ni in zip(k, n)])
        a.errorbar(x + d, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o", color=col, elinewidth=1.5, capsize=0,
                   markeredgecolor=SURF, markeredgewidth=1.5, label=name)
    a.set_xticks(x)
    a.set_xticklabels([f"{b['bin'].replace('-', '−')}\nn {b['n']} / {b['paper_n']}" for b in bins], fontsize=7.5)
    a.set_ylim(-0.03, 1.08)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_xlabel("mean logit distance from the 1% cut  (n: ours / paper)")
    a.set_ylabel("verdict differs across runs")
    a.set_title("Verdict reproducibility near the cut (Wilson 95%)", loc="left")
    a.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, out, "fig3_e0_reproducibility")


def fig_e2(runs: Path, data: Path, out: Path):
    e = json.loads((runs / "e2" / "e2_results.json").read_text())
    stories = [json.loads(l) for l in (data / "e2" / "twicetold.jsonl").open() if l.strip()]
    groups = [("S", "speculative"), ("N", "realist"), ("A", "ambiguous")]
    fig, a = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(groups) + 1)
    labels = [f"{n}\n(n {e['rewrites_by_stratum'][s]['n']})" for s, n in groups] + \
             [f"all rewrites\n(n {e['by_kind']['rewrite']['n']})"]
    ours = [e["rewrites_by_stratum"][s]["idealens_r0"] for s, _ in groups] + [e["by_kind"]["rewrite"]["idealens_r0"]]
    paper = []
    for s in [g[0] for g in groups] + [None]:
        v = [r["paper_idealens_p_ai"] > 1 - CUT for r in stories if r["kind"] == "rewrite" and (s is None or r["stratum"] == s)]
        paper.append([sum(v), len(v), *wilson(sum(v), len(v))])
    for vals, col, name, d in ((ours, IDEA, "our pipeline (open extractor)", -0.12),
                               (paper, PROSE, "paper's published per-story scores", 0.12)):
        r = np.array([_rate(v) for v in vals])
        a.errorbar(x + d, r[:, 0], yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], fmt="o", color=col, elinewidth=1.5,
                   capsize=0, markeredgecolor=SURF, markeredgewidth=1.5, label=name)
    a.axvline(len(groups) - 0.5, color=GRID, linewidth=1)
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=8)
    a.set_ylim(-0.03, 1.05)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_ylabel("rewrites flagged (AI ideas)")
    a.set_title("TwiceTold human rewrites by genre (Wilson 95%)", loc="left")
    a.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    _save(fig, out, "fig4_e2_genre")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    steps = [("E3 envelope", lambda: fig_e3(a.runs, a.out)), ("E1 movement", lambda: fig_e1(a.runs, a.out)),
             ("E0 reproducibility", lambda: fig_e0(a.runs, a.out)), ("E2 genre", lambda: fig_e2(a.runs, a.data, a.out))]
    for i, (name, fn) in enumerate(steps, 1):
        stage(i, len(steps), name)
        fn()


if __name__ == "__main__":
    main()
