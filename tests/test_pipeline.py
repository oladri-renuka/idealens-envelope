"""End-to-end on synthetic records: e0 select -> collect -> preserve (hashed bag-of-words embedder) -> analyze.
Checks plumbing and the direction of every metric, not numbers from the real run."""
import hashlib
import json
import math
import random

import numpy as np

from envelope import collect, e0, e1, preserve

CUT = 0.13711697951409052


def w(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_embed(texts, label=""):
    out = np.zeros((len(texts), 64), np.float32)
    for i, t in enumerate(texts):
        for tok in t.lower().split():
            out[i, int(hashlib.md5(tok.strip(".,!?\"").encode()).hexdigest(), 16) % 64] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def outline(items, fmt="Academic Writing", error=None):
    return {"format": fmt, "format_method": "llm", "forced_format": False, "original_format": fmt,
            "format_error": None,
            "outline": {"items": [{"role_name": r, "content": c} for r, c in items], "meta": {"error": error}}}


def score(i, p):
    return {"id": i, "p_human": p, "verdict": {"ai": p < CUT, "cut": CUT}}


def test_e0_e1_pipeline(tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    rng = random.Random(0)
    # ---- gate (E0 source): 800 docs spread over the five bins
    gate_docs, gate_scores = [], []
    for k in range(800):
        i = f"gede_{k}"
        gate_docs.append({"id": i, "text": f"doc {k}", "gate_arm": "task"})
        dist = rng.uniform(-4, 4)
        lc = math.log(CUT / (1 - CUT)) + dist
        gate_scores.append(score(i, 1 / (1 + math.exp(-lc))))
    w(data / "gate" / "gate_sample.jsonl", gate_docs)
    w(runs / "gate" / "open" / "scores_r0.jsonl", gate_scores)
    for s in range(3):
        part = gate_docs[s::3]
        w(runs / "gate" / f"open_s{s}" / "formats.jsonl", [d | outline([])  for d in part])
        w(runs / "gate" / f"open_s{s}" / "outlines_r0.jsonl", [d | outline([("Claim", "x")]) for d in part])
    e0.select(runs / "gate" / "open", data / "gate" / "gate_sample.jsonl", data / "e0", runs / "e0" / "open")
    sample = [json.loads(l) for l in (data / "e0" / "e0_sample.jsonl").open()]
    assert [sum(s["e0_bin"] == b for s in sample) for b in range(5)] == e0.QUOTA
    for k in (1, 2, 3):
        w(runs / "e0" / "open" / f"outlines_r{k}.jsonl", [{"id": s["id"]} | outline([("Claim", "x")]) for s in sample])

    # ---- E1: 4 questions x 2 generators
    sent = ("Uniforms reduce bullying in schools. They also save parents money. Critics say they limit expression. "
            "Evidence is mixed across studies. Schools should decide locally. Parents must be consulted first.")
    pairs, clean, dip = [], [], []
    for q in range(4):
        for g in ("llama", "gpt"):
            c, d = f"gede_c{q}{g}", f"gede_d{q}{g}"
            pairs.append({"question_id": q, "corpus": "BAWE", "generator": g, "clean_id": c, "dipper_id": d})
            clean.append({"id": c, "text": sent + f" Topic {q} {g}."})
            dip.append({"id": d, "clean_id": c, "text": f"Totally different words about pancakes {q} {g}."})
    w(data / "e1" / "pairs.jsonl", pairs)
    w(data / "e1" / "clean.jsonl", clean)
    w(data / "e1" / "dipper.jsonl", dip)
    e1.perturb(data / "e1")
    syn = [{"id": f"{c['id']}~synonym", "clean_id": c["id"], "arm": "synonym", "text": c["text"]} for c in clean[:-1]]
    w(data / "e1" / "synonym.jsonl", syn + [{"id": f"{clean[-1]['id']}~synonym", "clean_id": clean[-1]["id"],
                                             "arm": "synonym", "text": None, "op": {}}])
    w(data / "e1" / "S.jsonl", syn)
    def same(cid):   # document-specific items, so the other generator's outline is similar but not identical
        cid = cid.split("~")[0]
        return [("Claim", f"uniforms reduce bullying {cid}"), ("Support", f"they save parents money {cid}"),
                ("Counter", f"critics say they limit expression {cid}")]
    moved = [("Claim", "pancakes are tasty"), ("Claim", "syrup matters")]
    w(runs / "e1" / "clean" / "formats.jsonl", [{"id": c["id"]} | outline([]) for c in clean])
    w(runs / "e1" / "clean" / "outlines_r0.jsonl", [{"id": c["id"]} | outline(same(c["id"])) for c in clean])
    w(runs / "e1" / "clean" / "outlines_r1.jsonl", [{"id": c["id"]} | outline(same(c["id"])) for c in clean])
    b = [{"id": d["id"]} | outline(moved, fmt="Personal Blog") for d in dip]
    b_v1 = [{"id": f"{clean[0]['id']}~synonym"} | outline(moved)]   # a stale v1 synonym outline in B must be ignored
    w(runs / "e1" / "B" / "outlines_r0.jsonl", b + b_v1)
    w(runs / "e1" / "B" / "formats.jsonl", b + b_v1)
    sy = [{"id": s["id"]} | outline(same(s["id"])) for s in syn]
    w(runs / "e1" / "S" / "outlines_r0.jsonl", sy)
    w(runs / "e1" / "S" / "formats.jsonl", sy)
    cc = [json.loads(l) for l in (data / "e1" / "C.jsonl").open()]
    w(runs / "e1" / "C" / "outlines_r0.jsonl", [{"id": r["id"]} | outline(same(r["id"])) for r in cc])
    w(runs / "e1" / "C" / "formats.jsonl", [{"id": r["id"]} | outline(same(r["id"])) for r in cc])

    # ---- collect
    collect.collect(data, runs)
    ide_in = [json.loads(l) for l in (runs / "score" / "idealens_in.jsonl").open()]
    pro_in = [json.loads(l) for l in (runs / "score" / "proselens_in.jsonl").open()]
    assert len(ide_in) == 3 * 150 + 8 * 5 + 7
    assert len(pro_in) == 8 * 4 + 7

    # ---- scores: clean caught, dipper missed, everything else caught; E0 reps jitter around r0
    ide_out = []
    for r in ide_in:
        if r["exp"] == "e0":
            base = next(s for s in gate_scores if s["id"] == r["source_id"])["p_human"]
            lc = math.log(base / (1 - base)) + rng.gauss(0, 0.6)
            ide_out.append(r | score(r["id"], 1 / (1 + math.exp(-lc))))
        else:
            ide_out.append(r | score(r["id"], 0.9 if r["arm"] == "dipper" else 0.01))
    w(runs / "score" / "idealens_out.jsonl", ide_out)
    w(runs / "score" / "proselens_out.jsonl", [r | score(r["id"], 0.02) for r in pro_in])

    # ---- preserve with the fake embedder
    rows, meta = preserve.compute(data / "e1", runs / "e1", fake_embed)
    w(runs / "e1" / "preservation.jsonl", rows)
    (runs / "e1" / "preservation_meta.json").write_text(json.dumps(meta))
    k = {(r["clean_id"], r["arm"]): r for r in rows}
    c0 = clean[0]["id"]
    assert k[(c0, "identity")]["kept"] == 1.0 and k[(c0, "identity")]["role_dist"] == 0
    assert k[(c0, "dipper")]["kept"] == 0.0 and k[(c0, "dipper")]["format_same"] is False
    assert k[(c0, "reorder")]["doc_cos"] > 0.99 > k[(c0, "dipper")]["doc_cos"]

    # ---- analyze
    res = e1.analyze(data / "e1", runs)
    assert res["net"]["dipper"]["kept"]["mean"] == -1.0
    assert res["net"]["dipper"]["idealens_flip"]["mean"] == 1.0
    assert res["arms"]["synonym"]["kept"]["n"] == 7
    assert res["decisions"]["dipper_outline"] == "moves"
    assert res["decisions"]["section5"].startswith("row 1")
    r0 = e0.analyze(data / "e0", runs)
    near, far = r0["bins"][2]["all_same"]["mean"], r0["bins"][0]["all_same"]["mean"]
    assert near < far
    assert 0 <= r0["e0c"]["resubmit_flip"]["rate"] <= r0["e0c"]["any_flip"]["rate"] <= 1


def test_synonym_v2_with_fake_model(tmp_path, monkeypatch):
    """The synonym step end to end with a stand-in model that answers every marked word with 'alt' + word, except
    that it repeats the word on its first attempt for one document (so that document needs a retry)."""
    import re
    import types
    import openai
    calls = []

    class Fake:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        def create(self, model, messages, seed, **kw):
            text = messages[0]["content"]
            calls.append(seed)
            marks = re.findall(r"\[\[(\d+):([a-z]+)\]\]", text)
            same = "stubborn" in text and seed == 20261202
            ans = {n: (w if same else "alt" + w) for n, w in marks}
            msg = types.SimpleNamespace(content="Sure:\n" + json.dumps(ans))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    monkeypatch.setattr(openai, "OpenAI", Fake)
    d = tmp_path / "e1"
    body = "Schools should require uniforms because uniforms reduce visible inequality among students and families. "
    w(d / "clean.jsonl", [{"id": "gede_a", "text": body * 3}, {"id": "gede_b", "text": "A stubborn " + body * 3}])
    w(d / "synonym.jsonl", [{"clean_id": "gede_a", "text": None, "op": {"rejections": []}}])   # a v1 file
    e1.synonym(d, "http://x", "qwen", workers=2)
    assert (d / "synonym_v1.jsonl").exists()
    out = {r["clean_id"]: r for r in map(json.loads, (d / "synonym.jsonl").open())}
    s = [json.loads(l) for l in (d / "S.jsonl").open()]
    assert len(s) == 2 and out["gede_a"]["op"]["attempt"] == 0 and out["gede_b"]["op"]["attempt"] == 1
    assert all(len(r["text"].split()) == len(body.split()) * 3 + 2 * (r["clean_id"] == "gede_b") for r in s)
    assert "altuniforms" in s[0]["text"] and "Schools" in s[0]["text"]


def test_e2_pipeline(tmp_path):
    from envelope import e2
    data, runs = tmp_path / "data", tmp_path / "runs"
    stories = []
    for k in range(20):
        st = "SNA"[k % 3]
        for kind in ("rewrite", "original"):
            stories.append({"id": f"tt_{k:02d}_{kind}", "text": f"story {k}", "kind": kind, "genre": f"g{k}",
                            "stratum": st, "words": 500, "writer": None,
                            "paper_idealens_p_ai": 0.9, "paper_proselens_p_ai": 0.5})
    w(data / "e2" / "twicetold.jsonl", stories)
    w(runs / "e2" / "open" / "formats.jsonl", [{"id": s["id"]} | outline([], fmt="Creative Writing") for s in stories])
    for k in range(4):
        w(runs / "e2" / "open" / f"outlines_r{k}.jsonl", [{"id": s["id"]} | outline([("Event", "x")]) for s in stories])
    collect.collect(data, runs, ["e2"])
    ide_in = [json.loads(l) for l in (runs / "score" / "idealens_in.jsonl").open()]
    pro_in = [json.loads(l) for l in (runs / "score" / "proselens_in.jsonl").open()]
    assert len(ide_in) == 160 and len(pro_in) == 40
    # speculative rewrites are missed on r0 and r1; everything else is caught
    out = []
    for r in ide_in:
        s = next(x for x in stories if x["id"] == r["source_id"])
        miss = s["kind"] == "rewrite" and s["stratum"] == "S" and r["rep"] in (0, 1)
        out.append(r | score(r["id"], 0.6 if miss else 0.01))
    w(runs / "score" / "idealens_out.jsonl", out)
    w(runs / "score" / "proselens_out.jsonl", [r | score(r["id"], 0.9) for r in pro_in])
    res = e2.analyze(data / "e2", runs)
    s = res["rewrites_by_stratum"]["S"]
    assert s["idealens_r0"][0] == 0 and s["all_same"][0] == 0 and abs(s["pairwise_mean"] - 2 / 6) < 1e-9
    assert res["rewrites_by_stratum"]["N"]["idealens_r0"][0] == res["rewrites_by_stratum"]["N"]["n"]
    p = res["sensitivity"]["primary (A apart)"]
    assert p["share_of_errors_in_S"] == 1.0 and p["errors_r0"] == 7
    assert res["sensitivity"]["A -> S"]["base_rate_S"] > p["base_rate_S"]
    from envelope import diag
    dg = diag.e2(data, runs)["rewrite"]
    assert dg["n"] == 20 and sum(dg["table_paper_x_ours"].values()) == 20
    assert dg["table_paper_x_ours"]["paper_only"] == 7 and dg["paper_p_ai_on_paper_only"]["n"] == 7


def test_e3_pipeline(tmp_path, monkeypatch):
    import re
    import types
    import openai
    from envelope import e3
    data, runs = tmp_path / "data", tmp_path / "runs"
    topics = ["uniforms", "homework", "phones", "sport", "music", "travel", "money", "farming", "robots"]
    metas, gate_docs, gate_out, gate_sc = [], [], [], []
    for k in range(40):
        i = f"gede_h{k}"
        n_items = 5 if k == 0 else 7           # gede_h0 has too few items and must not be drawn
        items = [("Claim", f"{topics[j % 9]} point {j} about essay {k}") for j in range(n_items)]
        metas.append({"id": i, "question_id": k, "question": f"Discuss topic {k}.", "corpus": "BAWE" if k % 2 else "persuade",
                      "words": 300})
        gate_docs.append({"id": i, "text": f"human essay {k}"})
        gate_out.append({"id": i} | outline(items))
        gate_sc.append(score(i, 0.9))
    w(data / "e3" / "human_meta.jsonl", metas)
    w(data / "gate" / "gate_sample.jsonl", gate_docs)
    w(runs / "gate" / "open" / "outlines_r0.jsonl", gate_out)
    w(runs / "gate" / "open" / "scores_r0.jsonl", gate_sc)
    monkeypatch.setattr(e3, "N_SOURCES", 10)
    e3.select(data / "e3", runs / "gate" / "open")
    src = {s["id"]: s for s in map(json.loads, (data / "e3" / "sources.jsonl").open())}
    tasks = [json.loads(l) for l in (data / "e3" / "tasks.jsonl").open()]
    assert len(src) == 10 and "gede_h0" not in src and len(tasks) == 60
    t = {(x["source_id"], x["level"]): x for x in tasks}
    s0 = next(iter(src))
    assert set(t[(s0, 0.4)]["handed"]) <= set(t[(s0, 0.6)]["handed"]) and t[(s0, 1.0)]["k"] == 7 and t[(s0, 0.0)]["k"] == 0
    p = e3.prompt(src[s0], t[(s0, 0.6)])
    assert p.count("\n- [") == 4 and "Add about 3 further points" in p
    assert "Make these points and no others" in e3.prompt(src[s0], t[(s0, 1.0)])

    class Fake:   # writes one sentence per handed point plus filler
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

        def create(self, messages, **kw):
            pts = re.findall(r"^- \[\w+\] (.*)$", messages[0]["content"], re.M)
            txt = " ".join(f"{q}." for q in pts) + " filler words here" * 80
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=txt))])
    monkeypatch.setattr(openai, "OpenAI", Fake)
    e3.generate(data / "e3", "http://x", "qwen", workers=4)
    docs = [json.loads(l) for l in (data / "e3" / "E3.jsonl").open()]
    assert len(docs) == 60
    # stand-in extraction: the output outline holds the handed items plus invented ones
    outs = []
    for d in docs:
        tk = t[(d["source_id"], d["level"])]
        its = [(src[d["source_id"]]["items"][j]["role_name"], src[d["source_id"]]["items"][j]["content"]) for j in tk["handed"]]
        its += [("Claim", f"invented zebra {m} {d['id']}") for m in range(tk["n"] - tk["k"])]
        outs.append(d | outline(its))
    w(runs / "e3" / "open" / "outlines_r0.jsonl", outs)
    w(runs / "e3" / "open" / "formats.jsonl", outs)
    collect.collect(data, runs, ["e3"])
    ide_in = [json.loads(l) for l in (runs / "score" / "idealens_in.jsonl").open()]
    pro_in = [json.loads(l) for l in (runs / "score" / "proselens_in.jsonl").open()]
    assert len(ide_in) == 60 and len(pro_in) == 70
    (runs / "e1").mkdir(parents=True)
    (runs / "e1" / "preservation_meta.json").write_text(json.dumps({"tau": 0.9}))
    rows = e3.measure(data / "e3", runs, fake_embed)
    h = {r["id"]: r["h"] for r in rows}
    assert h[f"{s0}~f000"] == 0.0 and h[f"{s0}~f100"] == 1.0
    # IdeaLens fires when most ideas are the model's; ProseLens always fires on model prose, never on the sources
    w(runs / "score" / "idealens_out.jsonl", [r | score(r["id"], 0.01 if h[r["source_id"]] < 0.5 else 0.9) for r in ide_in])
    w(runs / "score" / "proselens_out.jsonl",
      [r | score(r["id"], 0.9 if r["id"].endswith("|source") else 0.01) for r in pro_in])
    res = e3.analyze(data / "e3", runs, n_boot=50)
    lv = {e["level"]: e for e in res["by_level"]}
    assert lv[0.0]["idealens"][0] == lv[0.0]["n"] and lv[1.0]["idealens"][0] == 0
    assert all(e["proselens"][0] == e["n"] for e in res["by_level"])
    assert res["sources"]["proselens"][0] == 0 and res["sources"]["idealens"][0] == 0
    f = res["fits"]["0.500"]
    assert abs(f["idealens_h50"] - 0.5) < 0.15
    # ProseLens fires on all model prose, so with a perfect IdeaLens the curves cross at the label boundary (D21)
    assert f["pattern"].startswith("crossover") and abs(f["crossover_h"] - 0.5) <= 0.06
    from envelope import diag
    dg = diag.e3(runs)
    assert dg["by_level"]["1.0"]["handed_recall"] == 1.0 and dg["by_level"]["0.0"]["handed_recall"] is None
    assert 0.3 < dg["f50_nominal"] < 0.8 and abs(dg["h50"] - f["idealens_h50"]) < 1e-6
