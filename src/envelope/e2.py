"""E2: is the extractor weaker on speculative fiction? TwiceTold by genre stratum (preregistration §4 E2, D5, D20).

  python -m envelope.e2 build   upstream/twicetold_raw configs/twicetold_genre_strata.json data/e2   # Mac, seconds
  (extraction job: r0-r3 into runs/e2/open; scoring through envelope.collect)
  python -m envelope.e2 analyze data/e2 runs

Every TwiceTold story has model ideas, so every IdeaLens flag is a correct detection and every miss an error. Strata
come from the frozen genre rule (S speculative, N realist, A ambiguous). Primary comparison S vs N; A on its own; a
sensitivity analysis moves A into S, then into N. n = 50 rewrites: descriptive, with intervals, never a test (§4).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import time
from pathlib import Path

from .progress import stage
from .stats import wilson

REPS = (0, 1, 2, 3)
TWICETOLD_REV = "4136243dd21cd25918b48f7136ced9986ef55c4a"


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def build(raw: Path, strata: Path, out: Path) -> None:
    import pandas as pd
    st = json.loads(strata.read_text())["strata"]
    rows = []
    stage(1, 1, f"TwiceTold @ {TWICETOLD_REV} -> {out}")
    for f, kind in (("human_rewrite.parquet", "rewrite"), ("ai_original.parquet", "original")):
        d = pd.read_parquet(raw / f)
        for r in d.to_dict("records"):
            rows.append({"id": r["id"], "text": r["text"], "kind": kind, "genre": r["genre"],
                         "stratum": st[r["genre"]][0], "words": int(r["words"]), "writer": r["writer"],
                         # the paper's per-story scores, kept for a descriptive agreement check only
                         "paper_idealens_p_ai": r["idealens_p_ai"], "paper_proselens_p_ai": r["proselens_p_ai"]})
    out.mkdir(parents=True, exist_ok=True)
    if (out / "twicetold.jsonl").exists():
        raise SystemExit(f"{out}/twicetold.jsonl exists; not overwriting")
    with (out / "twicetold.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    c = collections.Counter((r["kind"], r["stratum"]) for r in rows)
    print(f"   wrote {len(rows)} stories; {dict(sorted(c.items()))}", flush=True)


def _logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def analyze(d: Path, runs: Path) -> dict:
    stories = {r["id"]: r for r in read_jsonl(d / "twicetold.jsonl")}
    stage(1, 3, f"scores for {len(stories)} stories x {len(REPS)} extractions, and ProseLens")
    ide = collections.defaultdict(dict)
    pro = {}
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, i, rep = r["id"].split("|")
        if exp == "e2":
            ide[i][int(rep[1:])] = r
    for r in read_jsonl(runs / "score" / "proselens_out.jsonl"):
        exp, i, _ = r["id"].split("|")
        if exp == "e2":
            pro[i] = r
    per = {}
    for i, s in stories.items():
        recs = [ide[i].get(k) or {} for k in REPS]
        if any(r.get("p_human") is None or (r.get("verdict") or {}).get("ai") is None for r in recs):
            continue
        v = [bool(r["verdict"]["ai"]) for r in recs]
        pai = [1 - r["p_human"] for r in recs]
        m = sum(pai) / 4
        cut = recs[0]["verdict"]["cut"]
        pv = (pro.get(i) or {}).get("verdict") or {}
        per[i] = {"r0": v[0], "fire_share": sum(v) / 4, "all_same": len(set(v)) == 1,
                  "pairwise": sum(v[a] == v[b] for a, b in itertools.combinations(range(4), 2)) / 6,
                  "sd_pai": math.sqrt(sum((x - m) ** 2 for x in pai) / 3), "mean_pai": m,
                  "mean_logit_fires": sum(_logit(1 - x) for x in pai) / 4 < _logit(cut),
                  "proselens": pv.get("ai"),
                  "paper_ide": s["paper_idealens_p_ai"] > 1 - cut}
    print(f"   {len(per)} of {len(stories)} stories have all {len(REPS)} IdeaLens scores", flush=True)

    def summ(ids):
        n = len(ids)
        if not n:
            return {"n": 0}
        k0 = sum(per[i]["r0"] for i in ids)
        km = sum(per[i]["mean_logit_fires"] for i in ids)
        kp = sum(1 for i in ids if per[i]["proselens"])
        np_ = sum(1 for i in ids if per[i]["proselens"] is not None)
        return {"n": n,
                "idealens_r0": [k0, n, *wilson(k0, n)],
                "idealens_mean_of_4": [km, n, *wilson(km, n)],
                "fire_share_mean": sum(per[i]["fire_share"] for i in ids) / n,
                "all_same": [sum(per[i]["all_same"] for i in ids), n, *wilson(sum(per[i]["all_same"] for i in ids), n)],
                "pairwise_mean": sum(per[i]["pairwise"] for i in ids) / n,
                "sd_pai_mean": sum(per[i]["sd_pai"] for i in ids) / n,
                "mean_pai": sum(per[i]["mean_pai"] for i in ids) / n,
                "proselens": [kp, np_, *(wilson(kp, np_) if np_ else (float("nan"),) * 2)],
                "agree_with_paper_r0": sum(per[i]["r0"] == per[i]["paper_ide"] for i in ids) / n}

    stage(2, 3, "by stratum (primary S vs N; A alone; sensitivity A->S, A->N)")
    res = {"by_kind": {}, "rewrites_by_stratum": {}, "originals_by_stratum": {}, "sensitivity": {}}
    for kind in ("rewrite", "original"):
        ids = [i for i in per if stories[i]["kind"] == kind]
        res["by_kind"][kind] = summ(ids)
        key = "rewrites_by_stratum" if kind == "rewrite" else "originals_by_stratum"
        for s in ("S", "N", "A"):
            res[key][s] = summ([i for i in ids if stories[i]["stratum"] == s])
    rw = [i for i in per if stories[i]["kind"] == "rewrite"]
    for name, amap in (("primary (A apart)", None), ("A -> S", "S"), ("A -> N", "N")):
        lab = {i: (amap if (amap and stories[i]["stratum"] == "A") else stories[i]["stratum"]) for i in rw}
        errs = [i for i in rw if not per[i]["r0"]]
        s_err = sum(lab[i] == "S" for i in errs)
        res["sensitivity"][name] = {
            "S": summ([i for i in rw if lab[i] == "S"]), "N": summ([i for i in rw if lab[i] == "N"]),
            "errors_r0": len(errs), "errors_in_S": s_err,
            "share_of_errors_in_S": (s_err / len(errs)) if errs else None,
            "base_rate_S": sum(lab[i] == "S" for i in rw) / len(rw) if rw else None}
    stage(3, 3, "report")
    _print(res)
    (runs / "e2").mkdir(parents=True, exist_ok=True)
    out = runs / "e2" / "e2_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}", flush=True)
    return res


def _print(res):
    def rate(x):
        k, n, lo, hi = x
        return f"{100 * k / n:5.1f}% ({k}/{n}) [{100 * lo:4.1f},{100 * hi:4.1f}]" if n else "n/a"
    print(f"\n   paper: IdeaLens flags 68.0% of rewrites, 96.0% of originals; ProseLens 0.0% / 100.0%")
    for kind, x in res["by_kind"].items():
        if x["n"]:
            print(f"   {kind:9s} IdeaLens r0 {rate(x['idealens_r0'])}  mean-of-4 {rate(x['idealens_mean_of_4'])}  "
                  f"ProseLens {rate(x['proselens'])}  same verdict in all 4: {rate(x['all_same'])}  "
                  f"agrees with paper's per-story verdict {100 * x['agree_with_paper_r0']:.0f}%")
    print(f"\n   rewrites by stratum   {'IdeaLens r0':>30s} {'same in all 4':>30s} {'pairwise':>9s} {'SD P(AI)':>9s} "
          f"{'mean P(AI)':>10s}")
    for s, x in res["rewrites_by_stratum"].items():
        if x["n"]:
            print(f"   {s} (n {x['n']:2d})            {rate(x['idealens_r0']):>30s} {rate(x['all_same']):>30s} "
                  f"{x['pairwise_mean']:9.3f} {x['sd_pai_mean']:9.3f} {x['mean_pai']:10.3f}")
    print("\n   share of rewrite misses (r0) on S, against S's share of rewrites (paper: 12 of 16 = 75%):")
    for name, x in res["sensitivity"].items():
        sh = "n/a" if x["share_of_errors_in_S"] is None else f"{100 * x['share_of_errors_in_S']:.0f}%"
        print(f"   {name:18s} {x['errors_in_S']}/{x['errors_r0']} misses on S = {sh}; S is "
              f"{100 * x['base_rate_S']:.0f}% of rewrites; detection S {rate(x['S']['idealens_r0'])}, "
              f"N {rate(x['N']['idealens_r0'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    b = sub.add_parser("build")
    for n in ("raw", "strata", "out"):
        b.add_argument(n, type=Path)
    b.set_defaults(fn=lambda a: build(a.raw, a.strata, a.out))
    z = sub.add_parser("analyze"); z.add_argument("dir", type=Path); z.add_argument("runs", type=Path)
    z.set_defaults(fn=lambda a: analyze(a.dir, a.runs))
    a = ap.parse_args()
    t0 = time.time()
    a.fn(a)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
