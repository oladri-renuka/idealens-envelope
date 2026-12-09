"""Acceptance gate A (preregistration D8, D11): open extractor -> released IdeaLens -> GEDE, against the paper.

  python -m envelope.gate sample   data/gede/gede.jsonl data/gate/gate_sample.jsonl
  python -m envelope.gate evaluate data/gate/gate_sample.jsonl runs/gate/open/scores_r0.jsonl

Arms, paper rates and margins are fixed in the preregistration. The paper's rates are from paper/results/gede.md
("By arm", IdeaLens · outline, global 1% cut); the pooled rows are n-weighted from those arms, so k is rebuilt exactly.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from .stats import equivalent, wilson

SEED = 20261130

# gate arm -> (GEDE arms it pools, documents to draw, margin in proportion)
ARMS = {
    "human":                 (("human",), None, 0.010),
    "human_ideas_ai_prose":  (("improve-human", "rewrite-human"), 900, 0.020),
    "task":                  (("task", "task+resource"), 600, 0.015),
    "summary":               (("summary", "task+summary"), 900, 0.030),
}

# Paper, "By arm": (n scored, fire rate %) for IdeaLens · outline.
PAPER_BY_ARM = {"human": (915, 0.1), "improve-human": (1818, 0.5), "rewrite-human": (1830, 2.6),
                "task": (1830, 99.5), "task+resource": (40, 95.0), "summary": (1775, 96.2),
                "task+summary": (1775, 93.5)}


def paper_counts(gede_arms) -> tuple[int, int]:
    """(k flagged, n) for the pooled arm, k rebuilt per arm by rounding n * rate."""
    k = n = 0
    for a in gede_arms:
        na, r = PAPER_BY_ARM[a]
        k += round(na * r / 100)
        n += na
    return k, n


def draw(docs: list[dict]) -> list[dict]:
    """Uniform within each gate arm, proportionally allocated over (GEDE arm, generator) cells (largest remainder)."""
    rng = random.Random(SEED)
    out = []
    for gate_arm, (gede_arms, size, _) in ARMS.items():
        pool = [d for d in docs if d["arm"] in gede_arms]
        if size is None or size >= len(pool):
            chosen = list(pool)
        else:
            cells = collections.defaultdict(list)
            for d in pool:
                cells[(d["arm"], d["generator"])].append(d)
            keys = sorted(cells, key=str)
            quota = {c: size * len(cells[c]) / len(pool) for c in keys}
            take = {c: int(quota[c]) for c in keys}
            for c in sorted(keys, key=lambda c: (-(quota[c] - take[c]), str(c)))[: size - sum(take.values())]:
                take[c] += 1
            chosen = []
            for c in keys:
                members = sorted(cells[c], key=lambda d: d["id"])
                chosen += rng.sample(members, take[c])
        out += [d | {"gate_arm": gate_arm} for d in sorted(chosen, key=lambda d: d["id"])]
    return out


def cmd_sample(a):
    docs = [json.loads(l) for l in a.gede.open() if l.strip()]
    humans = sum(1 for d in docs if d["arm"] == "human")
    if humans < 900:
        raise SystemExit(f"only {humans} human essays in {a.gede}: export GEDE with --aae first (expected 916)")
    rows = draw(docs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; the sample is drawn once (delete it only if the draw itself was wrong)")
    with a.out.open("w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    c = collections.Counter((r["gate_arm"], r["arm"], r["generator"]) for r in rows)
    print(f"wrote {len(rows)} documents to {a.out} (seed {SEED})")
    for k in sorted(c, key=str):
        print(f"   {k[0]:22s} {k[1]:15s} {str(k[2]):36s} {c[k]:5d}")


def cmd_smoke(a):
    """The first two documents of each gate arm: an 8-document end-to-end check before the full gate is spent."""
    rows = [json.loads(l) for l in a.sample.open() if l.strip()]
    pick = []
    for arm in ARMS:
        pick += [r for r in rows if r["gate_arm"] == arm][:2]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pick)
    print(f"wrote {len(pick)} documents to {a.out}: {[r['id'] + '/' + r['gate_arm'] for r in pick]}")


def evaluate(sample: list[dict], scores: list[dict]) -> tuple[bool, list[dict]]:
    by_id = {s["id"]: s for s in scores}
    rows, ok_all = [], True
    for gate_arm, (gede_arms, _, margin) in ARMS.items():
        members = [d for d in sample if d["gate_arm"] == gate_arm]
        scored = [by_id[d["id"]] for d in members if d["id"] in by_id and by_id[d["id"]].get("p_human") is not None
                  and (by_id[d["id"]].get("verdict") or {}).get("ai") is not None]
        k = sum(1 for s in scored if s["verdict"]["ai"])
        n = len(scored)
        pk, pn = paper_counts(gede_arms)
        coverage = n / len(members) if members else 0.0
        if n == 0:
            rows.append({"arm": gate_arm, "pass": False, "reason": "nothing scored"})
            ok_all = False
            continue
        eq, d, lo, hi = equivalent(k, n, pk, pn, margin)
        cov_ok = coverage >= 0.98
        ok = eq and cov_ok
        ok_all &= ok
        rows.append({"arm": gate_arm, "ours_k": k, "ours_n": n, "ours_rate": 100 * k / n,
                     "ours_wilson": [100 * x for x in wilson(k, n)], "paper_k": pk, "paper_n": pn,
                     "paper_rate": 100 * pk / pn, "diff": 100 * d, "diff_ci": [100 * lo, 100 * hi],
                     "margin": 100 * margin, "coverage": coverage, "equivalent": eq, "coverage_ok": cov_ok,
                     "pass": ok})
    return ok_all, rows


def cmd_evaluate(a):
    sample = [json.loads(l) for l in a.sample.open() if l.strip()]
    scores = [json.loads(l) for l in a.scores.open() if l.strip()]
    ok, rows = evaluate(sample, scores)
    print(f"{'arm':22s} {'ours':>16s} {'paper':>16s} {'diff [95% CI]':>24s} {'margin':>7s} {'scored':>7s}  result")
    for r in rows:
        if "ours_n" not in r:
            print(f"{r['arm']:22s} FAIL: {r['reason']}")
            continue
        print(f"{r['arm']:22s} {r['ours_rate']:6.2f}% ({r['ours_k']}/{r['ours_n']})".ljust(39)
              + f"{r['paper_rate']:6.2f}% ({r['paper_k']}/{r['paper_n']})".ljust(17)
              + f"{r['diff']:+6.2f} [{r['diff_ci'][0]:+6.2f}, {r['diff_ci'][1]:+6.2f}]".rjust(24)
              + f"  ±{r['margin']:.1f}  {100 * r['coverage']:5.1f}%  {'PASS' if r['pass'] else 'FAIL'}")
    print(f"\nGATE A: {'PASS' if ok else 'FAIL'}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"pass": ok, "arms": rows}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("gede", type=Path); s.add_argument("out", type=Path)
    s.set_defaults(fn=cmd_sample)
    m = sub.add_parser("smoke"); m.add_argument("sample", type=Path); m.add_argument("out", type=Path)
    m.set_defaults(fn=cmd_smoke)
    e = sub.add_parser("evaluate"); e.add_argument("sample", type=Path); e.add_argument("scores", type=Path)
    e.add_argument("--json", type=Path); e.set_defaults(fn=cmd_evaluate)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
