"""Classify and extract documents with one extractor, for repetitions r = 0..R-1. Resumable.

Writes records in the exact shape `idealens classify` / `idealens extract` write, so `idealens score` reads them:
  <out>/formats.jsonl      record | FormatAssignment.to_dict()           (once per document)
  <out>/outlines_r<r>.jsonl record | format fields | {"outline": ...}     (one file per repetition)
Repetition r sends seed idealens.prompts.SEED + r. The format is classified once and reused by every repetition, as in
the paper's §I.5, so repetitions differ only in extraction.

A rerun skips finished documents and retries failed ones (moved to <file>.failed.jsonl), like the idealens CLI.

Usage:
  python -m envelope.extract data/gate/gate_sample.jsonl --out runs/gate/open --extractor open \
      --base-url http://127.0.0.1:8000/v1 --served-name qwen --reps 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from idealens import prompts
from idealens.classify import classify
from idealens.extract import extract

from .progress import Progress, stage
from .providers import build


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


def _split_done(path: Path, failed) -> set:
    """Keep good records in place, move failed ones aside; return the ids already done."""
    kept = read_jsonl(path)
    bad = [r for r in kept if failed(r)]
    if bad:
        kept = [r for r in kept if not failed(r)]
        with Path(str(path) + ".failed.jsonl").open("a") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in bad)
        with path.open("w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        print(f"   moved {len(bad)} failed record(s) to {path}.failed.jsonl; retrying them", flush=True)
    return {r["id"] for r in kept}


def _append(path: Path, recs) -> None:
    with path.open("a") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)


def _classify_failed(r):   # same rule as idealens.cli._classify_failed
    return r.get("format") is None and r.get("format_error") not in (None, "out_of_scope")


def _extract_failed(r):    # same rule as idealens.cli._extract_failed
    return bool(((r.get("outline") or {}).get("meta") or {}).get("error"))


def _fmt(r):
    from idealens.formats import FormatAssignment
    return FormatAssignment(r.get("format"), r["format_method"], bool(r.get("forced_format")),
                            r.get("original_format"), error=r.get("format_error"))


def run(inp: Path, out: Path, extractor: str, reps: int, base_url=None, served_name=None, workers=8, chunk=50,
        first_rep=0, log=lambda m: print("   " + m, flush=True)):
    out.mkdir(parents=True, exist_ok=True)
    docs = read_jsonl(inp)
    prov = build(extractor, base_url, served_name)
    n_stages = 1 + reps

    stage(1, n_stages, f"format gate: {len(docs)} documents, extractor={extractor}")
    fpath = out / "formats.jsonl"
    done = _split_done(fpath, _classify_failed)
    todo = [d for d in docs if d["id"] not in done]
    prog = Progress(len(docs), "classified", every=60)
    prog.tick(len(done))
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        res = classify([d["text"] for d in part], None, "llm", force_fit=True, provider=prov, workers=workers, log=log)
        _append(fpath, [d | f.to_dict() for d, f in zip(part, res)])
        prog.tick(len(done) + s + len(part))
    formatted = {r["id"]: r for r in read_jsonl(fpath)}
    no_fmt = sum(1 for r in formatted.values() if r.get("format") is None)
    print(f"   formats: {len(formatted)} records, {no_fmt} without a usable format "
          f"(extraction skips them, as idealens does)", flush=True)

    for k, r_ in enumerate(range(first_rep, first_rep + reps), start=2):
        seed = prompts.SEED + r_
        stage(k, n_stages, f"extraction, repetition {r_} (seed {seed})")
        opath = out / f"outlines_r{r_}.jsonl"
        done = _split_done(opath, _extract_failed)
        todo = [formatted[d["id"]] for d in docs if d["id"] not in done and d["id"] in formatted]
        prog = Progress(len(formatted), f"extracted r{r_}", every=60)
        prog.tick(len(done))
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            outs = extract([d["text"] for d in part], [_fmt(d) for d in part], provider=prov, few_shot=True,
                           workers=workers, seed=seed, log=log)
            _append(opath, [d | {"outline": o.to_dict(), "rep": r_} for d, o in zip(part, outs)])
            prog.tick(len(done) + s + len(part))
        recs = read_jsonl(opath)
        errs = sum(1 for r in recs if _extract_failed(r))
        print(f"   repetition {r_}: {len(recs)} outlines, {errs} failed after repairs", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extractor", choices=["open", "gemini"], required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--first-rep", type=int, default=0)
    ap.add_argument("--base-url")
    ap.add_argument("--served-name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=50)
    a = ap.parse_args()
    run(a.input, a.out, a.extractor, a.reps, a.base_url, a.served_name, a.workers, a.chunk, a.first_rep)


if __name__ == "__main__":
    main()
