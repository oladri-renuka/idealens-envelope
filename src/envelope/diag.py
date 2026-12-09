"""Exploratory diagnostics written after the E2 and E3 results were read (preregistration D23). Descriptive only.

  python -m envelope.diag data runs

E2: where does our IdeaLens part company with the paper on TwiceTold rewrites (32% flagged vs the paper's 68%)?
E3: fire rate on nominal f, h50 rescaled by E1's identity ceiling, and whether the model realised what it was handed.
Writes runs/diag/diag_results.json (aggregates only).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from .progress import stage
from .stats import wilson


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def _rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):                       # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1]) if len(a) > 2 else float("nan")


def _q(v):
    v = np.asarray(v, float)
    return {"n": len(v), "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
            "p75": float(np.percentile(v, 75))} if len(v) else {"n": 0}


def e2(data: Path, runs: Path) -> dict:
    stage(1, 2, "E2: our verdicts against the paper's, by story")
    stories = {r["id"]: r for r in read_jsonl(data / "e2" / "twicetold.jsonl")}
    sc = collections.defaultdict(dict)
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, i, tag = r["id"].split("|")
        if exp == "e2" and tag.startswith("r") and r.get("p_human") is not None:
            sc[i][int(tag[1:])] = r
    fmt = {r["id"]: r.get("format") for r in read_jsonl(runs / "e2" / "open" / "formats.jsonl")}
    items = collections.defaultdict(list)
    for k in range(4):
        for r in read_jsonl(runs / "e2" / "open" / f"outlines_r{k}.jsonl"):
            items[r["id"]].append(len(((r.get("outline") or {}).get("items")) or []))
    res = {}
    for kind in ("rewrite", "original"):
        ids = [i for i, s in stories.items() if s["kind"] == kind and len(sc[i]) == 4]
        cut = sc[ids[0]][0]["verdict"]["cut"]
        ours = {i: bool(sc[i][0]["verdict"]["ai"]) for i in ids}
        our_p = {i: 1 - sc[i][0]["p_human"] for i in ids}
        our_m = {i: float(np.mean([1 - sc[i][k]["p_human"] for k in range(4)])) for i in ids}
        paper = {i: stories[i]["paper_idealens_p_ai"] > 1 - cut for i in ids}
        pp = {i: stories[i]["paper_idealens_p_ai"] for i in ids}
        tab = collections.Counter((paper[i], ours[i]) for i in ids)
        lost = [i for i in ids if paper[i] and not ours[i]]
        gained = [i for i in ids if ours[i] and not paper[i]]
        by_fmt = {}
        for f in sorted({fmt.get(i) or "?" for i in ids}):
            sel = [i for i in ids if (fmt.get(i) or "?") == f]
            k = sum(ours[i] for i in sel)
            by_fmt[f] = [k, len(sel), *wilson(k, len(sel))]
        res[kind] = {
            "n": len(ids), "cut_p_ai": 1 - cut,
            "table_paper_x_ours": {"both_flag": tab[(True, True)], "paper_only": tab[(True, False)],
                                   "ours_only": tab[(False, True)], "neither": tab[(False, False)]},
            "spearman_paper_vs_ours_r0": spearman([pp[i] for i in ids], [our_p[i] for i in ids]),
            "spearman_paper_vs_ours_mean4": spearman([pp[i] for i in ids], [our_m[i] for i in ids]),
            "paper_p_ai_on_paper_only": _q([pp[i] for i in lost]),
            "our_p_ai_on_paper_only": _q([our_p[i] for i in lost]),
            "paper_p_ai_on_ours_only": _q([pp[i] for i in gained]),
            "mean_p_ai_ours": float(np.mean(list(our_p.values()))), "mean_p_ai_paper": float(np.mean(list(pp.values()))),
            "detection_by_format_r0": by_fmt,
            "outline_items": _q([x for i in ids for x in items[i]]),
        }
    return res


def e3(runs: Path) -> dict:
    stage(2, 2, "E3: nominal f, ceiling-rescaled h50, handed-item recall")
    from .e3 import _fit
    prov = {r["id"]: r for r in read_jsonl(runs / "e3" / "provenance.jsonl")}
    ide = {}
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, i, tag = r["id"].split("|")
        if exp == "e3" and (r.get("verdict") or {}).get("ai") is not None:
            ide[i] = bool(r["verdict"]["ai"])
    rows = [p | {"fires": ide[i]} for i, p in prov.items() if "h" in p and i in ide]
    by = {}
    for f in sorted({r["level"] for r in rows}):
        r = [x for x in rows if x["level"] == f]
        hr = [x["handed_recall"] for x in r if x.get("handed_recall") is not None]
        by[f"{f:.1f}"] = {"n": len(r), "recall": float(np.mean([x["recall"] for x in r])),
                          "handed_recall": float(np.mean(hr)) if hr else None,
                          "items_out": float(np.mean([x["items_out"] for x in r]))}
    w = _fit(np.array([r["level"] for r in rows], float), np.array([float(r["fires"]) for r in rows]))
    wh = _fit(np.array([r["h"] for r in rows], float), np.array([float(r["fires"]) for r in rows]))
    top = [r for r in rows if r["level"] == 1.0 and r.get("handed_recall") is not None]
    med = float(np.median([r["handed_recall"] for r in top])) if top else None
    split = {}
    for name, sel in (("handed_recall >= median", [r for r in top if r["handed_recall"] >= med]),
                      ("handed_recall < median", [r for r in top if r["handed_recall"] < med])):
        k = sum(r["fires"] for r in sel)
        split[name] = [k, len(sel), *wilson(k, len(sel))] if sel else None
    return {"by_level": by, "f50_nominal": float(-w[0] / w[1]), "h50": float(-wh[0] / wh[1]),
            "identity_ceiling": IDENTITY_CEILING, "h50_rescaled": float(-wh[0] / wh[1]) / IDENTITY_CEILING,
            "f1_handed_recall_median": med, "f1_fire_by_handed_recall": split}


IDENTITY_CEILING = 0.531   # E1 identity arm: mean share of clean items kept on re-extraction (preservation.jsonl)


def _p(res):
    def rate(x):
        return "n/a" if not x else f"{100 * x[0] / x[1]:5.1f}% ({x[0]}/{x[1]}) [{100 * x[2]:4.1f},{100 * x[3]:4.1f}]"
    print("\n   E2 (exploratory, D23)")
    for kind, x in res["e2"].items():
        t = x["table_paper_x_ours"]
        print(f"   {kind:8s} n {x['n']}: both flag {t['both_flag']}, paper only {t['paper_only']}, ours only "
              f"{t['ours_only']}, neither {t['neither']}; Spearman paper vs ours r0 {x['spearman_paper_vs_ours_r0']:.2f}, "
              f"mean-of-4 {x['spearman_paper_vs_ours_mean4']:.2f}; mean P(AI) ours {x['mean_p_ai_ours']:.3f} paper "
              f"{x['mean_p_ai_paper']:.3f} (cut {x['cut_p_ai']:.3f})")
        a, b = x["paper_p_ai_on_paper_only"], x["our_p_ai_on_paper_only"]
        if a["n"]:
            print(f"            paper-only stories: paper P(AI) median {a['median']:.3f} [p25 {a['p25']:.3f}, p75 "
                  f"{a['p75']:.3f}]; ours median {b['median']:.3f} [p25 {b['p25']:.3f}, p75 {b['p75']:.3f}]")
        print("            detection by assigned format: " + "; ".join(f"{f} {rate(v)}" for f, v in
                                                                      x["detection_by_format_r0"].items()))
        o = x["outline_items"]
        print(f"            outline items per extraction: median {o['median']:.0f} [p25 {o['p25']:.0f}, p75 {o['p75']:.0f}]")
    e = res["e3"]
    print("\n   E3 (exploratory, D23)")
    print(f"   {'f':>4s} {'recall':>7s} {'handed recall':>14s} {'items out':>10s}")
    for f, x in e["by_level"].items():
        hr = "n/a" if x["handed_recall"] is None else f"{x['handed_recall']:.3f}"
        print(f"   {f:>4s} {x['recall']:7.3f} {hr:>14s} {x['items_out']:10.1f}")
    print(f"   IdeaLens switch point: on nominal f {e['f50_nominal']:.2f}; on measured h {e['h50']:.2f}; "
          f"on h / identity ceiling ({e['identity_ceiling']}) {e['h50_rescaled']:.2f}")
    print(f"   f = 1.0 fire rate by handed-item recall (median {e['f1_handed_recall_median']:.2f}): "
          + "; ".join(f"{k} {rate(v)}" for k, v in e["f1_fire_by_handed_recall"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("runs", type=Path)
    a = ap.parse_args()
    res = {"e2": e2(a.data, a.runs), "e3": e3(a.runs)}
    _p(res)
    out = a.runs / "diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diag_results.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out / 'diag_results.json'}", flush=True)


if __name__ == "__main__":
    main()
