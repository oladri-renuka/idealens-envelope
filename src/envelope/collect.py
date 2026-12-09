"""Build the two scoring inputs for E0 + E1, so each detector is copied to a GPU node once (login node, seconds).

  python -m envelope.collect data runs [--exp e0 e1 e2]      (default: every experiment whose input exists)

Writes
  runs/score/idealens_in.jsonl   E0 r1-r3 outlines, E1 outlines, E2 r0-r3 outlines
                                 id = e0|<doc>|r<k>,  e1|<clean>|<arm>,  e2|<story>|r<k>,  e3|<doc>|r0
  runs/score/proselens_in.jsonl  E1 documents (clean + 4 perturbed arms), E2 stories, E3 documents and their sources
                                 id = e1|<clean>|<arm>,  e2|<story>|doc,  e3|<doc>|doc,  e3|<source>|source
E1 arms: clean (clean r0), identity (clean r1), dipper, synonym, reorder, format. Failed extractions are kept: idealens
scores them as p_human null, so they count against coverage instead of disappearing.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .progress import stage

FMT = ("format", "format_method", "forced_format", "original_format", "format_error")


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def _failed(r) -> bool:
    return bool(((r.get("outline") or {}).get("meta") or {}).get("error"))


def _keep(r: dict, new_id: str, **extra) -> dict:
    out = {"id": new_id, "source_id": r["id"], **{k: r.get(k) for k in FMT}, **extra}
    if "outline" in r:
        out["outline"] = r["outline"]
    return out


def collect(data: Path, runs: Path, exps=None) -> None:
    ide, pro = [], []
    have = {"e0": (data / "e0" / "e0_sample.jsonl").exists(), "e1": (data / "e1" / "pairs.jsonl").exists(),
            "e2": (data / "e2" / "twicetold.jsonl").exists(), "e3": (data / "e3" / "tasks.jsonl").exists()}
    exps = [e for e in (exps or [e for e, ok in have.items() if ok])]
    print(f"   experiments: {exps}", flush=True)
    if "e0" in exps:
        _e0(data, runs, ide)
    if "e1" in exps:
        _e1(data, runs, ide, pro)
    if "e2" in exps:
        _e2(data, runs, ide, pro)
    if "e3" in exps:
        _e3(data, runs, ide, pro)
    out = runs / "score"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("idealens_in.jsonl", ide), ("proselens_in.jsonl", pro)):
        if len({r["id"] for r in rows}) != len(rows):
            raise SystemExit(f"duplicate ids in {name}")
        with (out / name).open("w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"   wrote {len(rows)} records to {out / name}", flush=True)


def _e3(data, runs, ide, pro):
    stage(1, 1, "E3 outlines, generated documents and their human sources")
    docs = read_jsonl(data / "e3" / "E3.jsonl")
    recs = {r["id"]: r for r in read_jsonl(runs / "e3" / "open" / "outlines_r0.jsonl")}
    miss = [d["id"] for d in docs if d["id"] not in recs]
    print(f"   {len(recs)} outlines of {len(docs)} generated documents, {sum(map(_failed, recs.values()))} failed, "
          f"{len(miss)} missing", flush=True)
    if miss:
        raise SystemExit("   E3 is incomplete; resubmit its extraction job first (or leave out e3 with --exp)")
    ide += [_keep(recs[d["id"]], f"e3|{d['id']}|r0", exp="e3") for d in docs]
    fm = {r["id"]: r for r in read_jsonl(runs / "e3" / "open" / "formats.jsonl")}
    pro += [{"id": f"e3|{d['id']}|doc", "source_id": d["id"], "text": d["text"], "exp": "e3",
             **{k: (fm.get(d["id"]) or {}).get(k) for k in FMT}} for d in docs]
    gate = {r["id"]: r for r in read_jsonl(data / "gate" / "gate_sample.jsonl")}
    pro += [{"id": f"e3|{s['id']}|source", "source_id": s["id"], "text": gate[s["id"]]["text"], "exp": "e3"}
            for s in read_jsonl(data / "e3" / "sources.jsonl")]


def _e2(data, runs, ide, pro):
    stage(1, 1, "E2 outlines r0-r3 and stories")
    stories = read_jsonl(data / "e2" / "twicetold.jsonl")
    ids = [r["id"] for r in stories]
    for k in (0, 1, 2, 3):
        recs = {r["id"]: r for r in read_jsonl(runs / "e2" / "open" / f"outlines_r{k}.jsonl")}
        miss = [i for i in ids if i not in recs]
        print(f"   r{k}: {len(recs)} outlines, {sum(map(_failed, recs.values()))} failed, {len(miss)} missing", flush=True)
        if miss:
            raise SystemExit(f"   E2 r{k} is incomplete; resubmit its extraction job first (or --exp e0 e1)")
        ide += [_keep(recs[i], f"e2|{i}|r{k}", exp="e2", rep=k) for i in ids]
    fm = {r["id"]: r for r in read_jsonl(runs / "e2" / "open" / "formats.jsonl")}
    pro += [{"id": f"e2|{r['id']}|doc", "source_id": r["id"], "text": r["text"], "exp": "e2",
             **{k: (fm.get(r["id"]) or {}).get(k) for k in FMT}} for r in stories]


def _e0(data, runs, ide):
    stage(1, 1, "E0 outlines r1-r3")
    e0_ids = [r["id"] for r in read_jsonl(data / "e0" / "e0_sample.jsonl")]
    for k in (1, 2, 3):
        recs = {r["id"]: r for r in read_jsonl(runs / "e0" / "open" / f"outlines_r{k}.jsonl")}
        miss = [i for i in e0_ids if i not in recs]
        print(f"   r{k}: {len(recs)} outlines, {sum(map(_failed, recs.values()))} failed, {len(miss)} missing", flush=True)
        if miss:
            raise SystemExit(f"   E0 r{k} is incomplete; resubmit its extraction job first")
        ide += [_keep(recs[i], f"e0|{i}|r{k}", exp="e0", rep=k) for i in e0_ids]


def _e1(data, runs, ide, pro):
    stage(1, 2, "E1 outlines")
    pairs = read_jsonl(data / "e1" / "pairs.jsonl")
    clean_ids = [p["clean_id"] for p in pairs]
    dip_of = {p["dipper_id"]: p["clean_id"] for p in pairs}
    got = collections.defaultdict(dict)   # arm -> clean_id -> record
    for k, arm in ((0, "clean"), (1, "identity")):
        for r in read_jsonl(runs / "e1" / "clean" / f"outlines_r{k}.jsonl"):
            got[arm][r["id"]] = r
    for sub in ("B", "C", "S"):   # B: dipper (its 2 v1 synonym documents are ignored, D19); C: reorder, format; S: synonym
        for r in read_jsonl(runs / "e1" / sub / "outlines_r0.jsonl"):
            if r["id"] in dip_of:
                got["dipper"][dip_of[r["id"]]] = r
            elif sub != "B":
                cid, arm = r["id"].split("~", 1)
                got[arm][cid] = r
    syn_ok = {r["clean_id"] for r in read_jsonl(data / "e1" / "synonym.jsonl") if r.get("text")}
    for arm in ("clean", "identity", "dipper", "synonym", "reorder", "format"):
        expect = [c for c in clean_ids if arm != "synonym" or c in syn_ok]
        miss = [c for c in expect if c not in got[arm]]
        print(f"   {arm:9s}: {len(got[arm])} outlines of {len(expect)} expected, "
              f"{sum(map(_failed, got[arm].values()))} failed, {len(miss)} missing", flush=True)
        if miss:
            raise SystemExit(f"   E1 {arm} is incomplete; resubmit its extraction job first")
        ide += [_keep(got[arm][c], f"e1|{c}|{arm}", exp="e1", arm=arm, clean_id=c) for c in expect]

    stage(2, 2, "E1 documents for ProseLens")
    texts = {"clean": {r["id"]: r for r in read_jsonl(data / "e1" / "clean.jsonl")},
             "dipper": {r["clean_id"]: r for r in read_jsonl(data / "e1" / "dipper.jsonl")}}
    for f in ("S.jsonl", "C.jsonl"):
        for r in read_jsonl(data / "e1" / f):
            if "~" in r["id"]:
                texts.setdefault(r["arm"], {})[r["clean_id"]] = r
    for arm in ("clean", "dipper", "synonym", "reorder", "format"):
        fm = got[arm]   # the format the extractor saw for this document (classified afresh, except identity)
        for c, r in texts[arm].items():
            pro.append({"id": f"e1|{c}|{arm}", "source_id": r["id"], "text": r["text"], "exp": "e1", "arm": arm,
                        "clean_id": c, **{k: (fm.get(c) or {}).get(k) for k in FMT}})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--exp", nargs="+", choices=["e0", "e1", "e2", "e3"])
    a = ap.parse_args()
    collect(a.data, a.runs, a.exp)


if __name__ == "__main__":
    main()
