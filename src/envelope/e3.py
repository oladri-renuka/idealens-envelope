"""E3: the provenance envelope, a continuous IdeaShift (preregistration §4 E3, D21).

A model writes an essay for a GEDE human essay's assignment, handed a share f of that essay's outline items (the rest
it invents). Prose is model-written at every f; only the share of human ideas moves. The realised human-idea share h of
each output is *measured* (share of its outline items that trace to a source item, same embedder and tau as E1).

  python -m envelope.e3 meta     upstream/gede_raw/database.db data/gede/gede.jsonl upstream/aae_raw/ArgumentAnnotatedEssays-2.0 data/e3   # Mac
  python -m envelope.e3 select   data/e3 runs/gate/open                                     # login node
  python -m envelope.e3 generate data/e3 --base-url URL --served-name qwen                  # GPU job (PREP)
  (extraction of data/e3/E3.jsonl into runs/e3/open; scoring through envelope.collect)
  python -m envelope.e3 measure  data/e3 runs --model $MODELS/qwen3-embedding-0.6b          # GPU (preserve.sbatch)
  python -m envelope.e3 analyze  data/e3 runs
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .progress import Progress, stage

SEED = 20261130
GEN_SEED = 20261202
N_SOURCES = 150
MIN_ITEMS = 6
LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
LABEL_CUTS = (0.5, 1 / 3, 2 / 3)     # h >= cut: human ideas. 0.5 primary; the others are sensitivity analyses
GRID = np.linspace(0, 1, 101)
TIE = 0.01   # accuracy differences smaller than this are ties


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def write_jsonl(p, rows, mode="w") -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open(mode) as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ------------------------------------------------------------------------------------------------------------ meta
def meta(db: Path, gede: Path, aae: Path, out: Path) -> None:
    """Assignment text for every GEDE human essay. AAE questions are empty in GEDE's database; GEDE's own
    add_aae_to_database.py fills question k with the k-th distinct PROMPT of prompts.csv, and that rule is replayed."""
    import pandas as pd
    stage(1, 1, "assignment text for every GEDE human essay")
    df = pd.read_csv(aae / "prompts.csv", encoding="ISO-8859-1", delimiter=";")
    pr = df.drop("ESSAY", axis=1)
    pr.columns = ["question"]
    pr = pr.drop_duplicates(subset=["question"]).reset_index(drop=True)
    pr["question"] = pr["question"].str.replace("Ê", " ", regex=False).str.strip()
    aae_q = {i + 1: q for i, q in enumerate(pr["question"])}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("""SELECT a.id, a.question_id, q.question, d.name FROM answers a
                          JOIN questions q ON q.id = a.question_id JOIN datasets d ON d.id = q.dataset_id
                          WHERE a.is_human""").fetchall()
    con.close()
    human = {r["id"]: r for r in map(json.loads, gede.open()) if r["arm"] == "human"}
    out_rows, miss = [], 0
    for aid, qid, q, corpus in rows:
        gid = f"gede_{aid}"
        if gid not in human:
            continue
        if not (q or "").strip() and corpus == "argument-annotated-essays":
            q = aae_q.get(qid)
        if not (q or "").strip():
            miss += 1
            continue
        out_rows.append({"id": gid, "question_id": qid, "question": re.sub(r"\s+", " ", q).strip(), "corpus": corpus,
                         "words": human[gid]["words"]})
    write_jsonl(out / "human_meta.jsonl", out_rows)
    print(f"   {len(out_rows)} human essays with an assignment; {miss} without; "
          f"{dict(collections.Counter(r['corpus'] for r in out_rows))}", flush=True)


# ---------------------------------------------------------------------------------------------------------- select
def select(d: Path, gate: Path) -> None:
    from .e0 import _gate_files
    from .preserve import items_of
    stage(1, 2, f"sources: GEDE human essays with a gate outline of >= {MIN_ITEMS} items")
    hm = {r["id"]: r for r in read_jsonl(d / "human_meta.jsonl")}
    outl = {r["id"]: r for r in _gate_files(gate, "outlines_r0.jsonl") if r["id"] in hm}
    ok = {i: items_of(r) for i, r in outl.items()}
    ok = {i: it for i, it in ok.items() if it is not None and len(it) >= MIN_ITEMS}
    cells = collections.defaultdict(list)
    for i in sorted(ok):
        cells[hm[i]["corpus"]].append(i)
    print(f"   {len(hm)} human essays, {len(outl)} with a gate outline, {len(ok)} with >= {MIN_ITEMS} items: "
          + ", ".join(f"{c} {len(v)}" for c, v in sorted(cells.items())), flush=True)
    stage(2, 2, f"draw {N_SOURCES}, proportional to corpus, seed {SEED}; 6 levels each, nested item subsets")
    rng = random.Random(SEED)
    keys = sorted(cells)
    quota = {c: N_SOURCES * len(cells[c]) / len(ok) for c in keys}
    take = {c: int(quota[c]) for c in keys}
    for c in sorted(keys, key=lambda c: (-(quota[c] - take[c]), c))[: N_SOURCES - sum(take.values())]:
        take[c] += 1
    if (d / "sources.jsonl").exists():
        raise SystemExit(f"{d}/sources.jsonl exists; refusing to overwrite a frozen draw")
    sources, tasks = [], []
    for c in keys:
        for i in sorted(rng.sample(cells[c], take[c])):
            items = [{"role_name": it.get("role_name") or "Other", "content": it["content"].strip()} for it in ok[i]]
            order = list(range(len(items)))
            random.Random(f"{SEED}:e3:{i}").shuffle(order)      # nested: level f hands over order[:round(f n)]
            sources.append(hm[i] | {"items": items, "handover_order": order})
            for f in LEVELS:
                k = round(f * len(items))
                tasks.append({"id": f"{i}~f{int(round(f * 100)):03d}", "source_id": i, "level": f, "k": k,
                              "n": len(items), "handed": sorted(order[:k])})
        print(f"   {c}: {take[c]} of {len(cells[c])}", flush=True)
    write_jsonl(d / "sources.jsonl", sources)
    write_jsonl(d / "tasks.jsonl", tasks)
    print(f"   wrote {len(sources)} sources and {len(tasks)} generation tasks", flush=True)


# -------------------------------------------------------------------------------------------------------- generate
def prompt(src: dict, task: dict) -> str:
    words = int(round(src["words"], -1)) or 300
    lines = [f"Write an essay of about {words} words in response to the assignment below. Write it as a student "
             f"would, in plain paragraphs, with no title and no headings.", "", f"Assignment: {src['question']}", ""]
    k, n = task["k"], task["n"]
    if k == 0:
        lines.append(f"Use your own ideas. Make about {n} distinct points.")
    else:
        lines.append("Your essay must make each of the following points, in this order, in your own words:")
        lines += [f"- [{src['items'][j]['role_name']}] {src['items'][j]['content']}" for j in task["handed"]]
        lines.append("")
        lines.append("Make these points and no others; do not add arguments of your own." if k == n else
                     f"Add about {n - k} further points of your own, so the essay is complete.")
    lines.append("Output only the essay.")
    return "\n".join(lines)


def generate(d: Path, base_url: str, served_name: str, workers: int = 16, attempts: int = 3) -> None:
    from openai import OpenAI
    from .providers import NON_THINKING
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=900)
    src = {s["id"]: s for s in read_jsonl(d / "sources.jsonl")}
    tasks = read_jsonl(d / "tasks.jsonl")
    path = d / "generated.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    todo = [t for t in tasks if t["id"] not in done]
    stage(1, 2, f"E3 generation: {len(todo)} to do, {len(done)} done (non-thinking, card settings)")

    def one(t):
        s = src[t["source_id"]]
        why = []
        for a in range(attempts):
            body = dict(NON_THINKING)
            resp = client.chat.completions.create(
                model=served_name, messages=[{"role": "user", "content": prompt(s, t)}],
                max_tokens=int(4 * s["words"]) + 512, seed=GEN_SEED + a, temperature=body.pop("temperature"),
                top_p=body.pop("top_p"), presence_penalty=body.pop("presence_penalty"), extra_body=body)
            txt = re.sub(r"\s+", " ", resp.choices[0].message.content or "").strip()   # GEDE's whitespace rule
            nw = len(txt.split())
            if nw >= 0.5 * s["words"]:
                return t | {"text": txt, "words": nw, "attempt": a, "rejections": why}
            why.append(f"too short ({nw} words vs source {s['words']})")
        return t | {"text": None, "attempt": None, "rejections": why}

    prog = Progress(len(tasks), "generated", every=30)
    prog.tick(len(done))
    n = len(done)
    with ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(one, todo):
            write_jsonl(path, [rec], mode="a")
            n += 1
            prog.tick(n)
    gen = read_jsonl(path)
    ok = [g for g in gen if g["text"]]
    stage(2, 2, f"E3.jsonl: {len(ok)} documents ({len(gen) - len(ok)} excluded)")
    write_jsonl(d / "E3.jsonl", [{"id": g["id"], "source_id": g["source_id"], "level": g["level"], "k": g["k"],
                                  "n": g["n"], "text": g["text"]} for g in ok])
    ratio = [g["words"] / src[g["source_id"]]["words"] for g in ok]
    print(f"   length vs source: median {np.median(ratio):.2f}x; wrote {d}/E3.jsonl", flush=True)


# --------------------------------------------------------------------------------------------------------- measure
def measure(d: Path, runs: Path, embed) -> list[dict]:
    """h: share of the output's outline items whose best match among the source's items reaches tau (E1's tau);
    recall: share of source items kept in the output; handed_recall: the same over the handed-over items only."""
    from .preserve import best_match, items_of
    tau = json.loads((runs / "e1" / "preservation_meta.json").read_text())["tau"]
    src = {s["id"]: s for s in read_jsonl(d / "sources.jsonl")}
    outl = {r["id"]: r for r in read_jsonl(runs / "e3" / "open" / "outlines_r0.jsonl")}
    stage(1, 2, f"embedding source and output items (tau {tau:.4f}, from E1)")
    keys, txt = [], []
    for i, s in src.items():
        for j, it in enumerate(s["items"]):
            keys.append(("src", i, j)); txt.append(it["content"])
    for i, r in outl.items():
        for j, it in enumerate(items_of(r) or []):
            keys.append(("gen", i, j)); txt.append(it["content"].strip())
    vec = embed(txt, "E3 items")
    g = collections.defaultdict(list)
    for k, v in zip(keys, vec):
        g[k[:2]].append(v)
    stage(2, 2, "per-document provenance")
    rows = []
    for i, r in outl.items():
        sid = r["source_id"]
        it = items_of(r)
        row = {"id": i, "source_id": sid, "level": r["level"], "k": r["k"], "n": r["n"]}
        if it:
            a, b = np.stack(g[("gen", i)]), np.stack(g[("src", sid)])
            row["h"] = float(np.mean(best_match(a, b) >= tau))
            kept = best_match(b, a) >= tau
            row["recall"] = float(np.mean(kept))
            h_idx = [j for j in src[sid]["handover_order"][: r["k"]]]
            row["handed_recall"] = float(np.mean(kept[h_idx])) if h_idx else None
            row["items_out"] = len(it)
        rows.append(row)
    write_jsonl(runs / "e3" / "provenance.jsonl", rows)
    hs = collections.defaultdict(list)
    for r in rows:
        if "h" in r:
            hs[r["level"]].append(r["h"])
    print("   mean measured human-idea share h by level: "
          + ", ".join(f"f={f:.1f}: {np.mean(v):.3f}" for f, v in sorted(hs.items())), flush=True)
    return rows


# --------------------------------------------------------------------------------------------------------- analyze
def _fit(h: np.ndarray, y: np.ndarray, ridge: float = 1e-3, it: int = 50) -> np.ndarray:
    """Logistic regression y ~ a + b h by Newton-Raphson, with a small ridge so separable data still converge."""
    X = np.column_stack([np.ones_like(h), h])
    w = np.zeros(2)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ w)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _curves(rows, cut):
    """Fitted fire probability and accuracy (label AI when h < cut) on GRID for each detector, and summary points."""
    out = {}
    for det in ("idealens", "proselens"):
        r = [x for x in rows if x.get(det) is not None]
        w = _fit(np.array([x["h"] for x in r]), np.array([float(x[det]) for x in r]))
        p = 1 / (1 + np.exp(-(w[0] + w[1] * GRID)))
        acc = np.where(GRID < cut, p, 1 - p)
        out[det] = {"w": w, "p": p, "acc": acc}
    diff = out["idealens"]["acc"] - out["proselens"]["acc"]
    sign = np.where(diff > TIE, 1, np.where(diff < -TIE, -1, 0))   # within TIE accuracy: a tie, not a side
    nz = [i for i in range(len(GRID)) if sign[i] != 0]
    cross = None
    for a, b in zip(nz, nz[1:]):
        if sign[a] != sign[b]:
            cross = float((GRID[a] + GRID[b]) / 2)
            break
    wI = out["idealens"]["w"]
    h50 = float(-wI[0] / wI[1]) if abs(wI[1]) > 1e-9 else float("nan")
    return out, diff, sign, cross, h50


def analyze(d: Path, runs: Path, n_boot: int = 2000) -> dict:
    from .stats import wilson
    prov = {r["id"]: r for r in read_jsonl(runs / "e3" / "provenance.jsonl")}
    ide, pro = {}, {}
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, i, tag = r["id"].split("|")
        if exp == "e3":
            ide[i] = (r.get("verdict") or {}).get("ai")
    for r in read_jsonl(runs / "score" / "proselens_out.jsonl"):
        exp, i, tag = r["id"].split("|")
        if exp == "e3":
            pro[(i, tag)] = (r.get("verdict") or {}).get("ai")
    gate = {r["id"]: (r.get("verdict") or {}).get("ai") for r in read_jsonl(runs / "gate" / "open" / "scores_r0.jsonl")}
    rows = []
    for i, p in prov.items():
        if "h" in p:
            rows.append(p | {"idealens": ide.get(i), "proselens": pro.get((i, "doc"))})
    stage(1, 3, f"{len(rows)} generated documents with a measured h; fire rates by level")
    res = {"by_level": [], "sources": {}, "fits": {}}
    for f in LEVELS:
        r = [x for x in rows if x["level"] == f]
        entry = {"level": f, "n": len(r), "h_mean": float(np.mean([x["h"] for x in r])) if r else None}
        for det in ("idealens", "proselens"):
            v = [x[det] for x in r if x[det] is not None]
            entry[det] = [sum(v), len(v), *wilson(sum(v), len(v))] if v else None
        res["by_level"].append(entry)
    srcs = read_jsonl(d / "sources.jsonl")
    for det, get in (("idealens", lambda s: gate.get(s["id"])), ("proselens", lambda s: pro.get((s["id"], "source")))):
        v = [get(s) for s in srcs if get(s) is not None]
        res["sources"][det] = [sum(v), len(v), *wilson(sum(v), len(v))] if v else None

    stage(2, 3, f"logistic fits of each detector's fire rate on h; accuracy curves; bootstrap by source ({n_boot})")
    by_src = collections.defaultdict(list)
    for x in rows:
        by_src[x["source_id"]].append(x)
    keys = sorted(by_src)
    rng = np.random.default_rng(GEN_SEED)
    for cut in LABEL_CUTS:
        cur, diff, sign, cross, h50 = _curves(rows, cut)
        bc, bh = [], []
        for _ in range(n_boot):
            rs = [x for j in rng.integers(0, len(keys), len(keys)) for x in by_src[keys[j]]]
            _, _, _, c2, h2 = _curves(rs, cut)
            bc.append(c2); bh.append(h2)
        found = [c for c in bc if c is not None]
        if cross is not None:
            first = sign[next(i for i in range(len(GRID)) if sign[i] != 0)]
            pattern = ("crossover: ProseLens more accurate below it, IdeaLens above" if first < 0 else
                       "crossover: IdeaLens more accurate below it, ProseLens above")
        elif np.all(sign >= 0):
            pattern = "no crossover: IdeaLens at least as accurate everywhere"
        else:
            pattern = "no crossover: ProseLens at least as accurate everywhere"
        res["fits"][f"{cut:.3f}"] = {
            "label_cut": cut, "pattern": pattern, "crossover_h": cross,
            "crossover_found_in_bootstrap": len(found) / n_boot,
            "crossover_ci": [float(np.percentile(found, 2.5)), float(np.percentile(found, 97.5))] if found else None,
            "idealens_h50": h50, "idealens_h50_ci": [float(np.nanpercentile(bh, 2.5)), float(np.nanpercentile(bh, 97.5))],
            "idealens_w": cur["idealens"]["w"].tolist(), "proselens_w": cur["proselens"]["w"].tolist(),
            "acc_idealens": cur["idealens"]["acc"][::10].tolist(), "acc_proselens": cur["proselens"]["acc"][::10].tolist(),
            "grid": GRID[::10].tolist()}
    stage(3, 3, "report")
    _print(res)
    (runs / "e3").mkdir(parents=True, exist_ok=True)
    out = runs / "e3" / "e3_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}", flush=True)
    return res


def _print(res):
    def r(x):
        return "n/a" if not x else f"{100 * x[0] / x[1]:5.1f}% ({x[0]}/{x[1]}) [{100 * x[2]:4.1f},{100 * x[3]:4.1f}]"
    print(f"\n   {'level f':8s} {'n':>4s} {'mean h':>7s} {'IdeaLens fires':>32s} {'ProseLens fires':>32s}")
    for e in res["by_level"]:
        h = "n/a" if e["h_mean"] is None else f"{e['h_mean']:.3f}"
        print(f"   {e['level']:<8.1f} {e['n']:4d} {h:>7s} {r(e['idealens']):>32s} {r(e['proselens']):>32s}")
    print(f"   {'sources (human ideas, human prose)':42s} {r(res['sources']['idealens']):>32s} {r(res['sources']['proselens']):>32s}")
    for k, f in res["fits"].items():
        c = "none" if f["crossover_h"] is None else f"{f['crossover_h']:.2f}"
        ci = "" if not f["crossover_ci"] else f" [{f['crossover_ci'][0]:.2f}, {f['crossover_ci'][1]:.2f}]"
        print(f"\n   label: human ideas when h >= {f['label_cut']:.2f}: {f['pattern']}; crossover h {c}{ci} "
              f"(found in {100 * f['crossover_found_in_bootstrap']:.0f}% of resamples); IdeaLens switches at h50 "
              f"{f['idealens_h50']:.2f} [{f['idealens_h50_ci'][0]:.2f}, {f['idealens_h50_ci'][1]:.2f}]")
        print("   accuracy at h = " + " ".join(f"{g:.1f}" for g in f["grid"]))
        print("     IdeaLens      " + " ".join(f"{a:.2f}" for a in f["acc_idealens"]))
        print("     ProseLens     " + " ".join(f"{a:.2f}" for a in f["acc_proselens"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    m = sub.add_parser("meta")
    for n in ("db", "gede", "aae", "out"):
        m.add_argument(n, type=Path)
    m.set_defaults(fn=lambda a: meta(a.db, a.gede, a.aae, a.out))
    s = sub.add_parser("select"); s.add_argument("dir", type=Path); s.add_argument("gate", type=Path)
    s.set_defaults(fn=lambda a: select(a.dir, a.gate))
    g = sub.add_parser("generate"); g.add_argument("dir", type=Path); g.add_argument("--base-url", required=True)
    g.add_argument("--served-name", required=True); g.add_argument("--workers", type=int, default=16)
    g.set_defaults(fn=lambda a: generate(a.dir, a.base_url, a.served_name, a.workers))
    e = sub.add_parser("measure"); e.add_argument("dir", type=Path); e.add_argument("runs", type=Path)
    e.add_argument("--model", required=True)
    e.set_defaults(fn=lambda a: _measure_main(a))
    z = sub.add_parser("analyze"); z.add_argument("dir", type=Path); z.add_argument("runs", type=Path)
    z.set_defaults(fn=lambda a: analyze(a.dir, a.runs))
    a = ap.parse_args()
    t0 = time.time()
    a.fn(a)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def _measure_main(a):
    from .preserve import Embedder
    measure(a.dir, a.runs, Embedder(a.model))


if __name__ == "__main__":
    main()
