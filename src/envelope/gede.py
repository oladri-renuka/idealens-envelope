"""Export GEDE (Gehring & Paassen, arXiv 2508.08096) from its SQLite release to JSONL.

The mapping is the one IdeaLens used, copied rule for rule from
upstream/IdeaLens/paper/code/scripts/data/build_evals/build_gede.py @7ac1b2eb, so the paper's GEDE numbers and ours
are computed on the same documents with the same labels:
  - text is the answer with every whitespace run collapsed to one space (as the paper's builder does);
  - empty answers are dropped;
  - arm = prompt_mode, with dipper-<job> -> "dipper", rewrite-<job> -> "rewrite_attack";
  - y = 1 (human ideas) for human, rewrite-human, improve-human; y = 0 for everything else.
Added here: `source_answer_id`, the GEDE answer a rewrite or attack was made from (answers.rewrite_of). E1 pairs each
DIPPER essay with its clean original through it.

The 402 human essays of the Argument Annotated Essays corpus (Stab & Gurevych 2017) are not in GEDE's database
(answers 1-402 are empty there); GEDE's own database/add_aae_to_database.py fills them from the corpus archive.
`--aae` replays that script's rule without modifying the database: essay files are taken in the order of the ESSAY
column of prompts.csv, each file's first two lines (the title) are dropped, trailing whitespace is stripped, and essay
k goes to answer id k. The archive must be downloaded by hand from TU Darmstadt, under its own licence:
https://tudatalib.ulb.tu-darmstadt.de/items/9177c48c-8bd5-4881-9cb4-0632b5941464

Usage: python -m envelope.gede upstream/gede_raw/database.db data/gede/gede.jsonl --aae <ArgumentAnnotatedEssays-2.0.zip>
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
from pathlib import Path

from .progress import Progress, stage

RUNG = {"task": 0, "task+summary": 1, "summary": 2, "rewrite-human": 3, "improve-human": 4}
HUMAN_IDEAS = {"rewrite-human", "improve-human"}

# n per arm in the paper's GEDE table (paper/results/gede.md, "By arm"): documents IdeaLens · outline scored.
PAPER_N = {"human": 915, "improve-human": 1818, "rewrite-human": 1830, "task": 1830, "task+resource": 40,
           "summary": 1775, "task+summary": 1775, "dipper": 1773, "rewrite_attack": 1831}

QUERY = """SELECT a.id, a.answer, a.is_human, a.rewrite_of, j.prompt_mode, j.model, d.name
           FROM answers a
           LEFT JOIN jobs j      ON a.job_id = j.id
           LEFT JOIN questions q ON a.question_id = q.id
           LEFT JOIN datasets d  ON q.dataset_id = d.id
           ORDER BY a.id"""


def classify_row(is_h, mode):
    """(arm, y, rung, attack) under build_gede.py's rules, or None for a row it skips."""
    mode = mode or ""
    if is_h:
        return "human", 1, None, None
    if mode in RUNG:
        return mode, (1 if mode in HUMAN_IDEAS else 0), RUNG[mode], None
    if mode.startswith("dipper-") or mode.startswith("rewrite-"):
        return ("dipper" if mode.startswith("dipper-") else "rewrite_attack"), 0, None, mode.split("-", 1)[0]
    if mode == "task+resource":
        return "task+resource", 0, None, None
    return None


def aae_essays(source: Path) -> dict[int, str]:
    """{GEDE answer id: essay text} from AAE v2, by add_aae_to_database.py's rule.

    source: the downloaded ArgumentAnnotatedEssays-2.0.zip, or the folder a browser unpacks it into.
    prompts.csv uses old-Mac CR line endings; universal-newline reading handles them, as pandas does in GEDE's script.
    """
    import csv
    import io
    import zipfile
    if source.is_dir():
        csv_bytes = (source / "prompts.csv").read_bytes()
        brat_bytes = (source / "brat-project-final.zip").read_bytes()
    else:
        outer = zipfile.ZipFile(source)
        names = outer.namelist()
        csv_bytes = outer.read(next(n for n in names if n.endswith("ArgumentAnnotatedEssays-2.0/prompts.csv")))
        brat_bytes = outer.read(next(n for n in names if n.endswith("ArgumentAnnotatedEssays-2.0/brat-project-final.zip")))
    rows = list(csv.DictReader(io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="ISO-8859-1", newline=None),
                               delimiter=";"))
    inner = zipfile.ZipFile(io.BytesIO(brat_bytes))
    # skip macOS resource forks (__MACOSX/._essayNNN.txt): they are metadata, not essays
    by_base = {n.rsplit("/", 1)[-1]: n for n in inner.namelist()
               if n.endswith(".txt") and not n.startswith("__MACOSX/")}
    out = {}
    for k, r in enumerate(rows, 1):
        # open(..., "r").readlines() in GEDE's script: UTF-8, universal newlines, split on "\n" only
        lines = io.TextIOWrapper(io.BytesIO(inner.read(by_base[r["ESSAY"]])), encoding="utf-8",
                                 newline=None).readlines()
        out[k] = "".join(lines[2:]).rstrip()
    return out


def export(db: Path, out: Path, aae: Path | None = None) -> list[dict]:
    stage(1, 3, f"reading {db}")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    raw = con.execute(QUERY).fetchall()
    con.close()
    if aae is not None:
        fill = aae_essays(aae)
        print(f"   AAE: {len(fill)} essays from {aae}", flush=True)
        raw = [(aid, fill.get(aid, ans) if (not ans or not ans.strip()) else ans, *rest) for aid, ans, *rest in raw]
    else:
        print("   WARNING: no --aae; the 402 AAE human essays stay empty and the human arm is incomplete", flush=True)
    stage(2, 3, f"mapping {len(raw):,} answers")
    rows, skipped = [], collections.Counter()
    prog = Progress(len(raw), "answers", every=5)
    for i, (aid, ans, is_h, rw, mode, model, corpus) in enumerate(raw, 1):
        if not ans or not ans.strip():
            skipped["empty"] += 1
        else:
            got = classify_row(is_h, mode)
            if got is None:
                skipped[f"mode {mode!r}"] += 1
            else:
                arm, y, rung, attack = got
                txt = re.sub(r"\s+", " ", ans).strip()
                rows.append({"id": f"gede_{aid}", "text": txt, "words": len(txt.split()), "y": y, "arm": arm,
                             "rung": rung, "attack": attack, "generator": model, "corpus": corpus,
                             "pair_id": f"gede_src_{rw}" if rw else f"gede_own_{aid}",
                             "source_answer_id": f"gede_{int(rw)}" if rw else None})
        if i % 2000 == 0 or i == len(raw):
            prog.tick(i)
    stage(3, 3, f"writing {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite (delete it to re-export)")
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"   wrote {len(rows):,} documents; skipped {dict(skipped)}", flush=True)
    return rows


def report(rows: list[dict]) -> None:
    by_arm = collections.Counter(r["arm"] for r in rows)
    print(f"\n   {'arm':16s} {'ours':>6s} {'paper':>6s}  (paper n = documents IdeaLens scored; ours = before extraction)")
    for arm, n in sorted(by_arm.items(), key=lambda kv: -kv[1]):
        print(f"   {arm:16s} {n:6,d} {PAPER_N.get(arm, 0):6,d}")
    ids = {r["id"] for r in rows}
    dip = [r for r in rows if r["arm"] == "dipper"]
    linked = sum(1 for r in dip if r["source_answer_id"] in ids)
    src_arm = collections.Counter(next(x["arm"] for x in rows if x["id"] == r["source_answer_id"])
                                  for r in dip if r["source_answer_id"] in ids)
    print(f"\n   dipper essays whose clean original is in the export: {linked:,}/{len(dip):,}; original arms {dict(src_arm)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("db", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--aae", type=Path, help="ArgumentAnnotatedEssays-2.0 archive (downloaded by hand)")
    a = ap.parse_args()
    report(export(a.db, a.out, a.aae))


if __name__ == "__main__":
    main()
