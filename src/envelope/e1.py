"""E1: does the outline move under DIPPER, against content-preserving controls on the same documents? (prereg. D15, D16)

  python -m envelope.e1 sample   upstream/gede_raw/database.db data/gede/gede.jsonl data/e1   # Mac, seconds
  python -m envelope.e1 perturb  data/e1                                                       # Mac, seconds
  python -m envelope.e1 synonym  data/e1 --base-url URL --served-name qwen                     # GPU job (vLLM up)
  python -m envelope.e1 analyze  data/e1 runs                                                  # after scoring

Files in data/e1:
  pairs.jsonl     question_id, corpus, generator, clean_id, dipper_id (400 rows)
  clean.jsonl     the clean originals (GEDE records, id = clean_id)
  C.jsonl         reorder + format arms (id = <clean_id>~reorder / ~format), deterministic
  dipper.jsonl    GEDE's DIPPER essays (id = GEDE id, with clean_id); input of extraction job B
  synonym.jsonl   synonym arm v2, every document with its outcome (written by the GPU job S)
  S.jsonl         the accepted synonym documents (id = <clean_id>~synonym); input of extraction job S
  (B.jsonl and synonym_v1.jsonl: the failed v1 synonym attempt, D19; its 2 documents are ignored downstream)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import textops
from .progress import Progress, stage

SEED = 20261130
N_QUESTIONS = 200
ARMS = ("identity", "dipper", "synonym", "reorder", "format")
CONTROLS = ("synonym", "reorder", "format")
MARGIN = 0.05


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def write_jsonl(p: Path, rows, mode="w") -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open(mode) as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def arm_of(doc_id: str) -> tuple[str, str]:
    """(clean_id, arm) for an E1 document id."""
    if "~" in doc_id:
        c, a = doc_id.split("~", 1)
        return c, a
    return doc_id, "clean"


# ---------------------------------------------------------------------------------------------------------- sample
def sample(db: Path, gede: Path, out: Path) -> None:
    stage(1, 3, f"DIPPER pairs and their questions from {db}")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("""SELECT a.id, a2.id, a2.question_id, j2.model, d.name
                          FROM answers a JOIN jobs j ON a.job_id = j.id
                          JOIN answers a2 ON a2.id = CAST(a.rewrite_of AS INTEGER) JOIN jobs j2 ON a2.job_id = j2.id
                          JOIN questions q ON q.id = a2.question_id JOIN datasets d ON d.id = q.dataset_id
                          WHERE j.prompt_mode LIKE 'dipper-%' ORDER BY a.id""").fetchall()
    con.close()
    docs = {}
    for l in gede.open():
        r = json.loads(l)
        if r["arm"] in ("task", "dipper"):
            docs[r["id"]] = r
    byq = collections.defaultdict(lambda: collections.defaultdict(list))
    corpus_of = {}
    for dip, src, q, model, corpus in rows:
        c_id, d_id = f"gede_{src}", f"gede_{dip}"
        if c_id not in docs or d_id not in docs:
            continue
        assert docs[c_id]["arm"] == "task" and docs[d_id]["arm"] == "dipper", (c_id, d_id)
        byq[q][model].append((c_id, d_id))
        corpus_of[q] = corpus
    both = sorted(q for q in byq if len(byq[q]) == 2)
    print(f"   {len(rows)} DIPPER rows; {len(byq)} questions; {len(both)} with both generators", flush=True)

    stage(2, 3, f"draw {N_QUESTIONS} questions, proportional to corpus (largest remainder), seed {SEED}")
    rng = random.Random(SEED)
    cells = collections.defaultdict(list)
    for q in both:
        cells[corpus_of[q]].append(q)
    keys = sorted(cells)
    quota = {c: N_QUESTIONS * len(cells[c]) / len(both) for c in keys}
    take = {c: int(quota[c]) for c in keys}
    for c in sorted(keys, key=lambda c: (-(quota[c] - take[c]), c))[: N_QUESTIONS - sum(take.values())]:
        take[c] += 1
    pairs = []
    for c in keys:
        for q in sorted(rng.sample(sorted(cells[c]), take[c])):
            for model in sorted(byq[q]):
                c_id, d_id = rng.choice(sorted(byq[q][model]))
                pairs.append({"question_id": q, "corpus": c, "generator": model, "clean_id": c_id, "dipper_id": d_id})
        print(f"   {c}: {take[c]} of {len(cells[c])} questions", flush=True)

    stage(3, 3, f"writing {out}")
    if (out / "pairs.jsonl").exists():
        raise SystemExit(f"{out}/pairs.jsonl exists; refusing to overwrite a frozen draw")
    write_jsonl(out / "pairs.jsonl", pairs)
    write_jsonl(out / "clean.jsonl", [docs[p["clean_id"]] for p in pairs])
    write_jsonl(out / "dipper.jsonl", [docs[p["dipper_id"]] | {"clean_id": p["clean_id"]} for p in pairs])
    gens = collections.Counter(p["generator"] for p in pairs)
    print(f"   {len(pairs)} pairs; generators {dict(gens)}", flush=True)


# --------------------------------------------------------------------------------------------------------- perturb
def perturb(d: Path) -> None:
    clean = read_jsonl(d / "clean.jsonl")
    stage(1, 1, f"reorder + format arms for {len(clean)} documents")
    out, short = [], 0
    for r in clean:
        txt, info = textops.reorder(r["text"], r["id"])
        short += info["sentences"] < 2
        out.append({"id": f"{r['id']}~reorder", "clean_id": r["id"], "arm": "reorder", "text": txt, "op": info})
        txt, info = textops.reformat(r["text"])
        out.append({"id": f"{r['id']}~format", "clean_id": r["id"], "arm": "format", "text": txt, "op": info})
    write_jsonl(d / "C.jsonl", out)
    moved = [o["op"]["sentences_moved"] / max(1, o["op"]["sentences"]) for o in out if o["arm"] == "reorder"]
    print(f"   wrote {len(out)} documents to {d}/C.jsonl; {short} with fewer than 2 sentences (left unchanged); "
          f"mean share of sentences moved {sum(moved) / len(moved):.2f}", flush=True)


# --------------------------------------------------------------------------------------------------------- synonym
def synonym(d: Path, base_url: str, served_name: str, workers: int = 16, attempts: int = 4) -> None:
    """Synonym arm, v2 (prereg. D19): the code marks ~35% of eligible words (seeded per document and attempt), the
    model names one in-context synonym per marked word as JSON, the code substitutes them, and textops.check_synonym
    must accept the result. Writes data/e1/synonym.jsonl (every document, with its outcome) and data/e1/S.jsonl (the
    accepted ones: the input of the synonym extraction job). A v1 synonym.jsonl is moved aside, not deleted."""
    from openai import OpenAI
    from .providers import NON_THINKING
    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600)
    clean = read_jsonl(d / "clean.jsonl")
    path = d / "synonym.jsonl"
    old = read_jsonl(path)
    if old and any((r.get("op") or {}).get("version") != 2 for r in old):
        path.rename(d / "synonym_v1.jsonl")
        print(f"   moved the v1 synonym file aside to {d}/synonym_v1.jsonl", flush=True)
    done = {r["clean_id"] for r in read_jsonl(path)}
    todo = [r for r in clean if r["id"] not in done]
    stage(1, 2, f"synonym arm (v2, marked words): {len(todo)} to do, {len(done)} already in {path}")

    def ask(text, seed, n):
        body = dict(NON_THINKING)
        body.pop("presence_penalty")
        resp = client.chat.completions.create(
            model=served_name, messages=[{"role": "user", "content": textops.SYNONYM_PROMPT_V2.format(text=text)}],
            max_tokens=16 * n + 64, seed=seed, temperature=body.pop("temperature"), top_p=body.pop("top_p"),
            presence_penalty=0.0, extra_body=body)
        raw = resp.choices[0].message.content or ""
        i, j = raw.find("{"), raw.rfind("}")
        return json.loads(raw[i:j + 1]) if 0 <= i < j else None

    def one(r):
        tried = []
        for a in range(attempts):
            toks, sel, shown = textops.mark(r["text"], r["id"], a)
            try:
                mapping = ask(shown, textops.SEED + a, len(sel))
            except (json.JSONDecodeError, ValueError):
                mapping = None
            if not isinstance(mapping, dict):
                tried.append("unparseable reply"); continue
            cand, used = textops.apply_synonyms(toks, sel, mapping)
            ok, info = textops.check_synonym(r["text"], cand)
            tried.append(info.get("reason", "ok"))
            if ok:
                return {"id": f"{r['id']}~synonym", "clean_id": r["id"], "arm": "synonym", "text": cand,
                        "op": info | {"version": 2, "attempt": a, "marked": len(sel), "substituted": used,
                                      "rejections": tried[:-1]}}
        return {"id": f"{r['id']}~synonym", "clean_id": r["id"], "arm": "synonym", "text": None,
                "op": {"version": 2, "attempt": None, "rejections": tried}}

    prog = Progress(len(clean), "synonym", every=30)
    prog.tick(len(done))
    n = len(done)
    with ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(one, todo):
            write_jsonl(path, [rec], mode="a")
            n += 1
            prog.tick(n)
    syn = read_jsonl(path)
    ok = [r for r in syn if r["text"]]
    stage(2, 2, f"S.jsonl = {len(ok)} accepted synonym documents ({len(syn) - len(ok)} excluded after {attempts} "
                f"attempts)")
    reasons = collections.Counter(x.split(":")[0] for r in syn for x in r["op"]["rejections"])
    print(f"   rejection reasons over all attempts: {dict(reasons)}", flush=True)
    if ok:
        fr = [r["op"]["fraction"] for r in ok]
        kept = [r["op"]["substituted"] / max(1, r["op"]["marked"]) for r in ok]
        print(f"   accepted: mean share of words swapped {sum(fr) / len(fr):.3f}; the model gave a new word for "
              f"{100 * sum(kept) / len(kept):.0f}% of marked words", flush=True)
    write_jsonl(d / "S.jsonl", ok)
    print(f"   wrote {len(ok)} documents to {d}/S.jsonl", flush=True)


# --------------------------------------------------------------------------------------------------------- analyze
def _logit(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def analyze(d: Path, runs: Path) -> dict:
    from .stats import cluster_bootstrap_mean
    pairs = read_jsonl(d / "pairs.jsonl")
    q_of = {p["clean_id"]: p["question_id"] for p in pairs}
    stage(1, 3, "loading scores, preservation and formats")
    ide = collections.defaultdict(dict)   # clean_id -> arm -> score record
    for r in read_jsonl(runs / "score" / "idealens_out.jsonl"):
        exp, cid, arm = r["id"].split("|")
        if exp == "e1":
            ide[cid][arm] = r
    pro = collections.defaultdict(dict)
    for r in read_jsonl(runs / "score" / "proselens_out.jsonl"):
        exp, cid, arm = r["id"].split("|")
        if exp == "e1":
            pro[cid][arm] = r
    pres = collections.defaultdict(dict)
    for r in read_jsonl(runs / "e1" / "preservation.jsonl"):
        pres[r["clean_id"]][r["arm"]] = r
    meta = json.loads((runs / "e1" / "preservation_meta.json").read_text())
    print(f"   {len(ide)} documents with IdeaLens scores, {len(pro)} with ProseLens, {len(pres)} with preservation; "
          f"tau {meta['tau']:.4f}, doc-cosine reference p95 {meta['doc_cos_ref_p95']:.4f}", flush=True)

    def ai(rec):
        v = (rec or {}).get("verdict") or {}
        return v.get("ai")

    def metric(cid, arm, name):
        """Per-document value of one metric for one arm, or nan when it cannot be computed."""
        nan = float("nan")
        if name == "kept":
            return (pres[cid].get(arm) or {}).get("kept", nan) if pres[cid].get(arm) else nan
        if name == "role_dist":
            return (pres[cid].get(arm) or {}).get("role_dist", nan) if pres[cid].get(arm) else nan
        if name == "doc_cos":
            v = (pres[cid].get(arm) or {}).get("doc_cos")
            return nan if v is None else v
        if name == "format_same":
            v = (pres[cid].get(arm) or {}).get("format_same")
            return nan if v is None else float(v)
        if name == "idealens_flip":
            a, b = ai(ide[cid].get("clean")), ai(ide[cid].get(arm))
            return nan if a is None or b is None else float(a != b)
        if name == "idealens_ai":
            b = ai(ide[cid].get(arm))
            return nan if b is None else float(b)
        if name == "proselens_flip":
            if arm == "identity":
                return 0.0 if ai(pro[cid].get("clean")) is not None else nan
            a, b = ai(pro[cid].get("clean")), ai(pro[cid].get(arm))
            return nan if a is None or b is None else float(a != b)
        if name == "proselens_ai":
            b = ai(pro[cid].get("clean" if arm == "identity" else arm))
            return nan if b is None else float(b)
        raise KeyError(name)

    names = ("kept", "role_dist", "doc_cos", "format_same", "idealens_flip", "idealens_ai", "proselens_flip",
             "proselens_ai")
    stage(2, 3, f"cluster bootstrap by question ({len(set(q_of.values()))} clusters, 10,000 resamples)")
    res = {"n_pairs": len(pairs), "tau": meta["tau"], "doc_cos_ref_p95": meta["doc_cos_ref_p95"], "arms": {}, "net": {}}
    for arm in ARMS:
        res["arms"][arm] = {}
        for nm in names:
            cl = collections.defaultdict(list)
            for cid, q in q_of.items():
                cl[q].append(metric(cid, arm, nm))
            m, lo, hi, used = cluster_bootstrap_mean(cl)
            res["arms"][arm][nm] = {"mean": m, "lo": lo, "hi": hi, "n": used}
    for c in ("clean",):
        cl = collections.defaultdict(list)
        for cid, q in q_of.items():
            v = ai(ide[cid].get(c))
            cl[q].append(float("nan") if v is None else float(v))
        res["clean_idealens_tpr"] = dict(zip(("mean", "lo", "hi", "n"), cluster_bootstrap_mean(cl)))
    for arm in ARMS[1:]:
        res["net"][arm] = {}
        for nm in ("kept", "role_dist", "idealens_flip"):
            cl = collections.defaultdict(list)
            for cid, q in q_of.items():
                cl[q].append(metric(cid, arm, nm) - metric(cid, "identity", nm))
            m, lo, hi, used = cluster_bootstrap_mean(cl)
            res["net"][arm][nm] = {"mean": m, "lo": lo, "hi": hi, "n": used}

    # flips by distance of the clean verdict from the cut (E0's bins), set against E0 in the write-up
    bins = [(-math.inf, -2), (-2, -0.5), (-0.5, 0.5), (0.5, 2), (2, math.inf)]
    res["flip_by_bin"] = {}
    for arm in ARMS:
        rows = []
        for lo_, hi_ in bins:
            fl = []
            for cid in q_of:
                c = ide[cid].get("clean") or {}
                if c.get("p_human") is None or not (c.get("verdict") or {}).get("cut"):
                    continue
                dist = _logit(c["p_human"]) - _logit(c["verdict"]["cut"])
                if lo_ <= dist < hi_:
                    v = metric(cid, arm, "idealens_flip")
                    if v == v:
                        fl.append(v)
            rows.append({"bin": [lo_, hi_], "n": len(fl), "flip": (sum(fl) / len(fl)) if fl else None})
        res["flip_by_bin"][arm] = rows

    stage(3, 3, "preregistered decisions (D16)")
    dec = {}
    for arm in CONTROLS:
        n = res["net"][arm]["kept"]
        dec[f"{arm}_preserves"] = bool(n["lo"] > -MARGIN) if n["n"] else None
    nd = res["net"]["dipper"]["kept"]
    if nd["hi"] < -MARGIN:
        dipper = "moves"
    elif -MARGIN < nd["lo"] and nd["hi"] < MARGIN:
        dipper = "stable"
    else:
        dipper = "indeterminate"
    dec["dipper_outline"] = dipper
    passing = [a for a in CONTROLS if dec[f"{a}_preserves"]]
    failing = [a for a in CONTROLS if dec[f"{a}_preserves"] is False]
    flip_lo = res["net"]["dipper"]["idealens_flip"]["lo"]
    if dipper == "moves" and not failing:
        row = "row 1: DIPPER changes the outline; content-preserving edits do not. The 77.6% is the cost of a content change"
    elif dipper == "moves" and failing:
        row = (f"row 2: DIPPER moves the outline, and so does at least one content-preserving arm ({', '.join(failing)}). "
               "Extractor robustness is the open problem")
    elif dipper == "stable" and flip_lo > 0:
        row = "row 3: the outline is stable under DIPPER but the verdict still flips. The failure is in the classifier"
    else:
        row = f"unmatched: DIPPER outline {dipper}, net flip lower bound {flip_lo:+.3f}; report the numbers as they are"
    dec["section5"] = row
    dec["controls_passing"] = passing
    res["decisions"] = dec
    _print(res)
    out = runs / "e1" / "e1_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}", flush=True)
    return res


def _print(res: dict) -> None:
    def f(x, pct=True):
        if x["n"] == 0 or x["mean"] != x["mean"]:
            return "      n/a        "
        s = 100 if pct else 1
        return f"{s * x['mean']:6.1f} [{s * x['lo']:5.1f},{s * x['hi']:5.1f}]" if pct else \
            f"{x['mean']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]"
    t = res["clean_idealens_tpr"]
    print(f"\n   clean originals: IdeaLens fires on {100 * t['mean']:.1f}% [{100 * t['lo']:.1f}, {100 * t['hi']:.1f}] "
          f"(n {t['n']}); tau {res['tau']:.3f}")
    print(f"\n   {'arm':9s} {'items kept':>22s} {'role edit dist':>22s} {'doc cosine':>22s} {'same format %':>20s} "
          f"{'IdeaLens flip %':>20s} {'ProseLens flip %':>20s}")
    for arm, m in res["arms"].items():
        print(f"   {arm:9s} {f(m['kept'], False):>22s} {f(m['role_dist'], False):>22s} {f(m['doc_cos'], False):>22s} "
              f"{f(m['format_same']):>20s} {f(m['idealens_flip']):>20s} {f(m['proselens_flip']):>20s}")
    print(f"\n   net of identity (arm - identity, paired):")
    print(f"   {'arm':9s} {'items kept':>22s} {'role edit dist':>22s} {'IdeaLens flip %':>20s}")
    for arm, m in res["net"].items():
        print(f"   {arm:9s} {f(m['kept'], False):>22s} {f(m['role_dist'], False):>22s} {f(m['idealens_flip']):>20s}")
    print("\n   decisions:")
    for k, v in res["decisions"].items():
        print(f"   - {k}: {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("sample"); s.add_argument("db", type=Path); s.add_argument("gede", type=Path)
    s.add_argument("out", type=Path); s.set_defaults(fn=lambda a: sample(a.db, a.gede, a.out))
    p = sub.add_parser("perturb"); p.add_argument("dir", type=Path); p.set_defaults(fn=lambda a: perturb(a.dir))
    y = sub.add_parser("synonym"); y.add_argument("dir", type=Path); y.add_argument("--base-url", required=True)
    y.add_argument("--served-name", required=True); y.add_argument("--workers", type=int, default=16)
    y.set_defaults(fn=lambda a: synonym(a.dir, a.base_url, a.served_name, a.workers))
    z = sub.add_parser("analyze"); z.add_argument("dir", type=Path); z.add_argument("runs", type=Path)
    z.set_defaults(fn=lambda a: analyze(a.dir, a.runs))
    a = ap.parse_args()
    t0 = time.time()
    a.fn(a)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
