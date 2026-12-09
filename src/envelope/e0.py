"""E0: how reproducible is one verdict under the open extractor? (preregistration D9, D13, D14)

  python -m envelope.e0 select  runs/gate/open data/gate/gate_sample.jsonl data/e0 runs/e0/open   # login node, secs
  (extraction job: r1-r3 into runs/e0/open; scoring through envelope.collect)
  python -m envelope.e0 analyze data/e0 runs                                                          # after scoring

`select` stratifies the gate sample by the logit distance of its r0 P(human) from the cut, draws the D14 quotas, and
seeds runs/e0/open with the gate's formats and r0 outlines, so the extraction job only adds r1-r3 (same format, seeds
SEED + 1..3).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import random
import time
from pathlib import Path

from .progress import stage

SEED = 20261130
BINS = [(-math.inf, -2.0), (-2.0, -0.5), (-0.5, 0.5), (0.5, 2.0), (2.0, math.inf)]
LABELS = ["below -2", "[-2, -0.5)", "[-0.5, +0.5)", "[+0.5, +2)", "above +2"]
QUOTA = [25, 25, 50, 25, 25]
REPS = (0, 1, 2, 3)
# paper, extraction_variance_out_of_domain.md (gemini-3.7-flash, 5 runs, DetectRL-X + MELD + Saha): any flip by bin
PAPER_ANY_FLIP = [0.030, 0.574, 1.000, 0.783, 0.017]
PAPER_N = [133, 94, 29, 23, 121]


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def write_jsonl(p, rows) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def logit(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def distance(rec: dict):
    """logit P(human) - logit cut, or None when the record has no score."""
    if rec.get("p_human") is None or not (rec.get("verdict") or {}).get("cut"):
        return None
    return logit(rec["p_human"]) - logit(rec["verdict"]["cut"])


def bin_of(dist: float) -> int:
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= dist < hi)


def _gate_files(gate: Path, name: str) -> list[dict]:
    """The merged gate file, else the three shards (open_s0..2) next to it."""
    f = gate / name
    if f.exists():
        return read_jsonl(f)
    out = []
    for k in range(3):
        out += read_jsonl(gate.parent / f"{gate.name}_s{k}" / name)
    return out


def select(gate: Path, sample: Path, out: Path, run: Path) -> None:
    stage(1, 3, f"gate scores and distances from {gate}")
    scores = {r["id"]: r for r in read_jsonl(gate / "scores_r0.jsonl")}
    docs = {r["id"]: r for r in read_jsonl(sample)}
    dist = {i: distance(r) for i, r in scores.items()}
    dist = {i: d for i, d in dist.items() if d is not None and i in docs}
    by_bin = collections.defaultdict(list)
    for i, d in sorted(dist.items()):
        by_bin[bin_of(d)].append(i)
    print(f"   {len(dist)} scored gate documents; per bin: "
          + ", ".join(f"{LABELS[b]} {len(by_bin[b])}" for b in range(5)), flush=True)

    stage(2, 3, f"draw quotas {QUOTA}, seed {SEED}")
    rng = random.Random(SEED)
    pick = []
    for b in range(5):
        pool = by_bin[b]
        take = pool if len(pool) <= QUOTA[b] else rng.sample(pool, QUOTA[b])
        if len(pool) < QUOTA[b]:
            print(f"   bin {LABELS[b]}: only {len(pool)} of {QUOTA[b]}; taken whole, no backfill (D14)", flush=True)
        for i in sorted(take):
            pick.append(docs[i] | {"e0_bin": b, "e0_dist_r0": dist[i]})
    if (out / "e0_sample.jsonl").exists():
        raise SystemExit(f"{out}/e0_sample.jsonl exists; refusing to overwrite a frozen draw")
    write_jsonl(out / "e0_sample.jsonl", pick)
    write_jsonl(out / "gate_distances.jsonl", [{"id": i, "dist": d, "bin": bin_of(d)} for i, d in sorted(dist.items())])
    print(f"   wrote {len(pick)} documents to {out}/e0_sample.jsonl", flush=True)

    stage(3, 3, f"seed {run} with the gate's formats and r0 outlines (r1-r3 are extracted next)")
    ids = {r["id"] for r in pick}
    fm = [r for r in _gate_files(gate, "formats.jsonl") if r["id"] in ids]
    ol = [r for r in _gate_files(gate, "outlines_r0.jsonl") if r["id"] in ids]
    if (run / "formats.jsonl").exists():
        raise SystemExit(f"{run}/formats.jsonl exists; not overwriting")
    write_jsonl(run / "formats.jsonl", fm)
    write_jsonl(run / "outlines_r0.jsonl", ol)
    print(f"   {len(fm)} formats, {len(ol)} r0 outlines copied", flush=True)
    if len(fm) != len(ids) or len(ol) != len(ids):
        raise SystemExit("   missing gate records for some selected documents")


def analyze(d: Path, runs: Path) -> dict:
    from .stats import cluster_bootstrap_mean
    sample = read_jsonl(d / "e0_sample.jsonl")
    stage(1, 3, f"scores for {len(sample)} documents x {len(REPS)} repetitions")
    r0 = {r["id"]: r for r in read_jsonl(runs / "gate" / "open" / "scores_r0.jsonl")}
    sc = collections.defaultdict(dict)
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, i, rep = r["id"].split("|")
        if exp == "e0":
            sc[i][int(rep[1:])] = r
    lg = {}
    cut = None
    for s in sample:
        i = s["id"]
        recs = {0: r0.get(i), **sc[i]}
        vals = []
        for k in REPS:
            rec = recs.get(k) or {}
            if rec.get("p_human") is None or (rec.get("verdict") or {}).get("ai") is None:
                break
            cut = rec["verdict"]["cut"]
            vals.append(logit(rec["p_human"]))
        if len(vals) == len(REPS):
            lg[i] = vals
    lcut = logit(cut)
    print(f"   {len(lg)} of {len(sample)} documents have all {len(REPS)} scores; cut {cut}", flush=True)

    def verdicts(v):
        return [x < lcut for x in v]

    def sd_pai(v):
        ps = [1 - 1 / (1 + math.exp(-x)) for x in v]
        m = sum(ps) / len(ps)
        return math.sqrt(sum((p - m) ** 2 for p in ps) / (len(ps) - 1))

    per = {}
    for i, v in lg.items():
        vd = verdicts(v)
        pairs = list(itertools.combinations(range(4), 2))
        per[i] = {
            "all_same": float(len(set(vd)) == 1),
            "any_flip": float(len(set(vd)) > 1),
            "pairwise": sum(vd[a] == vd[b] for a, b in pairs) / len(pairs),
            "sd_pai": sd_pai(v),
            # E0b (i): disjoint k-means
            "k1_disjoint": sum(vd[a] == vd[b] for a, b in pairs) / len(pairs),
            "k2_disjoint": sum(((v[a] + v[b]) / 2 < lcut) == ((v[c] + v[e]) / 2 < lcut)
                               for (a, b), (c, e) in [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]) / 3,
        }
        full = sum(v) / 4 < lcut
        for k in (1, 2, 3):
            subs = list(itertools.combinations(range(4), k))
            per[i][f"k{k}_vs_all4"] = sum((sum(v[j] for j in s) / k < lcut) == full for s in subs) / len(subs)

    stage(2, 3, "per-bin agreement, cluster bootstrap over documents (10,000 resamples)")
    bin_ = {s["id"]: s["e0_bin"] for s in sample}
    keys = ("all_same", "any_flip", "pairwise", "sd_pai", "k1_disjoint", "k2_disjoint", "k1_vs_all4", "k2_vs_all4", "k3_vs_all4")
    res = {"cut": cut, "n_docs": len(lg), "bins": [], "pooled_near": {}}
    for b in range(5):
        row = {"bin": LABELS[b], "paper_any_flip": PAPER_ANY_FLIP[b], "paper_n": PAPER_N[b]}
        ids = [i for i in lg if bin_[i] == b]
        row["n"] = len(ids)
        for k in keys:
            m, lo, hi, n = cluster_bootstrap_mean({i: [per[i][k]] for i in ids}) if ids else (float("nan"),) * 3 + (0,)
            row[k] = {"mean": m, "lo": lo, "hi": hi}
        res["bins"].append(row)
    # the paper bins by the mean over runs of logit P(human) - logit cut; same binning here, for a like-for-like column
    res["by_mean_distance"] = []
    for b in range(5):
        ids = [i for i, v in lg.items() if bin_of(sum(v) / len(v) - lcut) == b]
        fl = [per[i]["any_flip"] for i in ids]
        res["by_mean_distance"].append({"bin": LABELS[b], "n": len(ids), "any_flip": (sum(fl) / len(fl)) if fl else None,
                                        "paper_any_flip": PAPER_ANY_FLIP[b], "paper_n": PAPER_N[b]})
    near = [i for i in lg if bin_[i] in (1, 2, 3)]
    for k in keys:
        m, lo, hi, n = cluster_bootstrap_mean({i: [per[i][k]] for i in near})
        res["pooled_near"][k] = {"mean": m, "lo": lo, "hi": hi, "n": n}

    stage(3, 3, "E0c: deployed resubmission flip rate on the full gate sample")
    gd = read_jsonl(d / "gate_distances.jsonl")
    import numpy as np
    gb = np.array([g["bin"] for g in gd])
    w = np.bincount(gb, minlength=5) / len(gb)
    res["e0c"] = {"bin_weights": w.tolist(), "gate_docs": len(gd)}
    # any_flip: the verdict differs in at least one of 4 runs (D14). resubmit_flip: two independent submissions
    # disagree, i.e. 1 - pairwise agreement (the quantity D9 describes in words).
    for name, f in (("any_flip", lambda i: 1 - per[i]["all_same"]), ("resubmit_flip", lambda i: 1 - per[i]["pairwise"])):
        val = {b: np.array([f(i) for i in lg if bin_[i] == b]) for b in range(5)}
        point = float(sum(w[b] * val[b].mean() for b in range(5) if len(val[b])))
        rng = np.random.default_rng(20261202)
        boots = []
        for _ in range(10_000):
            wb = np.bincount(gb[rng.integers(0, len(gb), len(gb))], minlength=5) / len(gb)
            fb = [val[b][rng.integers(0, len(val[b]), len(val[b]))].mean() if len(val[b]) else 0.0 for b in range(5)]
            boots.append(float(np.dot(wb, fb)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res["e0c"][name] = {"rate": point, "lo": float(lo), "hi": float(hi)}
    _print(res)
    out = runs / "e0" / "e0_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}", flush=True)
    return res


def _print(res):
    def p(x):
        return "   n/a          " if x["mean"] != x["mean"] else f"{100 * x['mean']:5.1f} [{100 * x['lo']:5.1f},{100 * x['hi']:5.1f}]"
    print(f"\n   {'logit distance':14s} {'n':>4s} {'any flip in 4 runs':>20s} {'paper (5 runs)':>16s} "
          f"{'pairwise agree':>20s} {'k=2 disjoint':>20s} {'k=3 vs all 4':>20s}")
    for r in res["bins"]:
        print(f"   {r['bin']:14s} {r['n']:4d} {p(r['any_flip']):>20s} "
              f"{100 * r['paper_any_flip']:9.1f} (n {r['paper_n']:3d}) {p(r['pairwise']):>20s} "
              f"{p(r['k2_disjoint']):>20s} {p(r['k3_vs_all4']):>20s}")
    print("\n   binned like the paper (mean distance over the runs): any flip, ours vs paper")
    for r in res["by_mean_distance"]:
        ours = "  n/a" if r["any_flip"] is None else f"{100 * r['any_flip']:5.1f}"
        print(f"   {r['bin']:14s} ours {ours}% (n {r['n']:3d})   paper {100 * r['paper_any_flip']:5.1f}% (n {r['paper_n']:3d})")
    n = res["pooled_near"]
    print(f"\n   near the cut ([-2, +2), n {n['all_same']['n']}): same in all 4 {p(n['all_same'])}; pairwise "
          f"{p(n['pairwise'])}  (paper, Gemini, 5 runs: 52.5% / 76.6%)")
    print(f"   E0b near the cut: k=1 disjoint {p(n['k1_disjoint'])}, k=2 disjoint {p(n['k2_disjoint'])}; vs the 4-run "
          f"verdict: k=1 {p(n['k1_vs_all4'])}, k=2 {p(n['k2_vs_all4'])}, k=3 {p(n['k3_vs_all4'])}")
    for k, what in (("any_flip", "changes verdict in at least one of 4 runs"),
                    ("resubmit_flip", "gets a different verdict on one resubmission")):
        e = res["e0c"][k]
        print(f"   E0c: a random gate-sample document {what}: {100 * e['rate']:.2f}% "
              f"[{100 * e['lo']:.2f}, {100 * e['hi']:.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("select")
    for n in ("gate", "sample", "out", "run"):
        s.add_argument(n, type=Path)
    s.set_defaults(fn=lambda a: select(a.gate, a.sample, a.out, a.run))
    z = sub.add_parser("analyze"); z.add_argument("dir", type=Path); z.add_argument("runs", type=Path)
    z.set_defaults(fn=lambda a: analyze(a.dir, a.runs))
    a = ap.parse_args()
    t0 = time.time()
    a.fn(a)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
