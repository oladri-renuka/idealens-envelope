"""E1 content preservation and outline movement per (document, arm) (preregistration D15, D16). GPU job, ~10 min.

  python -m envelope.preserve data/e1 runs/e1 --model $MODELS/qwen3-embedding-0.6b

Embeddings: Qwen/Qwen3-Embedding-0.6B (open substitute for the paper's text-embedding-3-large), last-token pooling,
no instruction, L2-normalised. Items are embedded by their content; roles are compared separately (role_dist).
tau: the paper's rule (§I.3) on our data: 95th percentile of each clean item's best-match cosine against the other
generator's clean outline on the same question. An original item is kept when its best match among the arm's items
reaches tau.

Writes runs/e1/preservation.jsonl (one row per clean document and arm) and runs/e1/preservation_meta.json.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from .progress import Progress, stage
from .textops import role_distance

EMBED_REPO = "Qwen/Qwen3-Embedding-0.6B"
EMBED_REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()] if Path(p).exists() else []


def items_of(rec) -> list[dict] | None:
    """Outline items of an extraction record, or None if the extraction failed."""
    if not rec:
        return None
    o = rec.get("outline") or {}
    if (o.get("meta") or {}).get("error"):
        return None
    return [i for i in (o.get("items") or []) if (i.get("content") or "").strip()]


def best_match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each row of a, the highest cosine with any row of b (rows are unit vectors)."""
    if len(a) == 0 or len(b) == 0:
        return np.full(len(a), np.nan)
    return (a @ b.T).max(axis=1)


class Embedder:
    def __init__(self, path: str, device: str | None = None, max_len: int = 8192, batch_tokens: int = 65536):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16 if self.device == "cuda" else
                                               torch.float32).to(self.device).eval()
        self.max_len, self.batch_tokens = max_len, batch_tokens
        # last-token pooling needs the end-of-text token last; add it if the tokenizer does not
        self.suffix = "" if self.tok("a")["input_ids"][-1] == self.tok.eos_token_id else self.tok.eos_token
        print(f"   embedder {path} on {self.device}; eos appended by tokenizer: {self.suffix == ''}", flush=True)

    def __call__(self, texts: list[str], label: str = "texts") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), np.float32)
        lens = [len(self.tok(t + self.suffix, truncation=True, max_length=self.max_len)["input_ids"]) for t in texts]
        order = np.argsort(lens)[::-1]
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        prog = Progress(len(texts), f"embedded {label}", every=30)
        i = 0
        while i < len(order):
            n = max(1, min(256, self.batch_tokens // max(1, lens[order[i]])))
            idx = order[i:i + n]
            enc = self.tok([texts[j] + self.suffix for j in idx], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state[:, -1]   # left padding: the last position is the last token
                h = self.torch.nn.functional.normalize(h.float(), p=2, dim=1)
            out[idx] = h.cpu().numpy()
            i += n
            prog.tick(i)
        return out


def compute(data: Path, run: Path, embed) -> tuple[list[dict], dict]:
    pairs = read_jsonl(data / "pairs.jsonl")
    clean_ids = [p["clean_id"] for p in pairs]
    other = {}
    byq = collections.defaultdict(list)
    for p in pairs:
        byq[p["question_id"]].append(p["clean_id"])
    for q, cs in byq.items():
        assert len(cs) == 2, (q, cs)
        other[cs[0]], other[cs[1]] = cs[1], cs[0]
    dip_of = {p["dipper_id"]: p["clean_id"] for p in pairs}

    stage(1, 4, "loading documents, outlines and formats")
    texts = {"clean": {r["id"]: r["text"] for r in read_jsonl(data / "clean.jsonl")},
             "dipper": {r["clean_id"]: r["text"] for r in read_jsonl(data / "dipper.jsonl")}}
    for f in ("S.jsonl", "C.jsonl"):
        for r in read_jsonl(data / f):
            if "~" in r["id"]:
                texts.setdefault(r["arm"], {})[r["clean_id"]] = r["text"]
    outl, fmts = collections.defaultdict(dict), collections.defaultdict(dict)
    for k, arm in ((0, "clean"), (1, "identity")):
        for r in read_jsonl(run / "clean" / f"outlines_r{k}.jsonl"):
            outl[arm][r["id"]] = r
    for r in read_jsonl(run / "clean" / "formats.jsonl"):
        fmts["clean"][r["id"]] = fmts["identity"][r["id"]] = r.get("format")
    for sub in ("B", "C", "S"):   # B's 2 v1 synonym documents are ignored (D19)
        for name, store in (("outlines_r0.jsonl", outl), ("formats.jsonl", fmts)):
            for r in read_jsonl(run / sub / name):
                if sub == "B" and r["id"] not in dip_of:
                    continue
                cid, arm = (dip_of[r["id"]], "dipper") if r["id"] in dip_of else r["id"].split("~", 1)
                store[arm][cid] = r if name.startswith("outlines") else r.get("format")
    arms = ("identity", "dipper", "synonym", "reorder", "format")

    stage(2, 4, "embedding outline items and documents")
    item_keys, item_txt = [], []
    for arm in ("clean",) + arms:
        for c, rec in outl[arm].items():
            for j, it in enumerate(items_of(rec) or []):
                item_keys.append((arm, c, j)); item_txt.append(it["content"].strip())
    iv = embed(item_txt, "outline items")
    item_vec = collections.defaultdict(dict)
    grouped = collections.defaultdict(list)
    for (arm, c, j), v in zip(item_keys, iv):
        grouped[(arm, c)].append(v)
    for (arm, c), vs in grouped.items():
        item_vec[arm][c] = np.stack(vs)
    doc_keys, doc_txt = [], []
    for arm in ("clean", "dipper", "synonym", "reorder", "format"):
        for c, t in texts.get(arm, {}).items():
            doc_keys.append((arm, c)); doc_txt.append(t)
    dv = embed(doc_txt, "documents")
    doc_vec = {k: v for k, v in zip(doc_keys, dv)}

    def vecs(arm, c):
        if items_of(outl[arm].get(c)) is None:
            return None
        return item_vec[arm].get(c, np.zeros((0, iv.shape[1] if len(iv) else 1), np.float32))

    stage(3, 4, "tau and the document-cosine reference from same-question, other-generator pairs")
    ref_best, ref_doc = [], []
    for c in clean_ids:
        a, b = vecs("clean", c), vecs("clean", other[c])
        if a is not None and b is not None:
            ref_best += [x for x in best_match(a, b) if x == x]
        if c < other[c] and ("clean", c) in doc_vec and ("clean", other[c]) in doc_vec:
            ref_doc.append(float(doc_vec[("clean", c)] @ doc_vec[("clean", other[c])]))
    tau = float(np.percentile(ref_best, 95))
    meta = {"embed_repo": EMBED_REPO, "embed_rev": EMBED_REV, "tau": tau, "tau_items": len(ref_best),
            "doc_cos_ref_p95": float(np.percentile(ref_doc, 95)), "doc_cos_ref_mean": float(np.mean(ref_doc)),
            "doc_ref_pairs": len(ref_doc)}
    print(f"   tau = {tau:.4f} from {len(ref_best)} items; document cosine reference mean {meta['doc_cos_ref_mean']:.4f}, "
          f"p95 {meta['doc_cos_ref_p95']:.4f} over {len(ref_doc)} questions", flush=True)

    stage(4, 4, "per-document movement for each arm")
    rows = []
    for c in clean_ids:
        base = vecs("clean", c)
        base_items = items_of(outl["clean"].get(c))
        for arm in arms:
            it, v = items_of(outl[arm].get(c)), vecs(arm, c)
            row = {"clean_id": c, "arm": arm, "present": c in outl[arm]}
            if base is not None and v is not None and len(base):
                bm = best_match(base, v)
                row |= {"kept": float(np.mean(bm >= tau)) if len(v) else 0.0,
                        "items_clean": len(base), "items_arm": len(v),
                        "role_dist": role_distance(base_items, it)}
            if arm != "identity" and ("clean", c) in doc_vec and (arm, c) in doc_vec:
                row["doc_cos"] = float(doc_vec[("clean", c)] @ doc_vec[(arm, c)])
            fa, fb = fmts["clean"].get(c), fmts[arm].get(c)
            row["format_same"] = (fa == fb) if c in fmts[arm] else None
            rows.append(row)
    return rows, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    rows, meta = compute(a.data, a.run, Embedder(a.model))
    with (a.run / "preservation.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    (a.run / "preservation_meta.json").write_text(json.dumps(meta, indent=2))
    by = collections.defaultdict(list)
    for r in rows:
        if "kept" in r:
            by[r["arm"]].append(r["kept"])
    print("   mean items kept: " + ", ".join(f"{k} {np.mean(v):.3f} (n {len(v)})" for k, v in by.items()), flush=True)
    print(f"   wrote {len(rows)} rows to {a.run}/preservation.jsonl", flush=True)


if __name__ == "__main__":
    main()
