"""Deterministic text operations for E1's content-preserving arms, and outline distances (preregistration D15).

Every function here is pure: same input, same output, no model. The synonym arm's *generation* needs the open model
(envelope.e1 synonym); its *acceptance rule* lives here so it is unit-tested.
"""
from __future__ import annotations

import random
import re

SEED = 20261202
BLOCK = 4   # sentences per block (reorder) and per paragraph (format)

# Split after . ! ? (optionally followed by a closing quote or bracket) when the next sentence starts with a capital,
# a digit or an opening quote/bracket. GEDE texts are whitespace-collapsed, so whitespace is always one space.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])")
_SENT_Q = re.compile(r"(?<=[.!?][\"'”’)\]])\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def sentences(text: str) -> list[str]:
    parts = [text.strip()]
    for rx in (_SENT_Q, _SENT):
        parts = [p for chunk in parts for p in rx.split(chunk)]
    return [p.strip() for p in parts if p.strip()]


def _blocks(xs: list, n: int = BLOCK) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def reorder(text: str, doc_id: str) -> tuple[str, dict]:
    """Permute sentences within consecutive blocks of BLOCK; every block of >= 2 sentences gets a non-identity order."""
    sents = sentences(text)
    rng = random.Random(f"{SEED}:{doc_id}")
    out, moved = [], 0
    for b in _blocks(sents):
        if len(b) >= 2:
            perm = list(range(len(b)))
            while perm == sorted(perm):
                rng.shuffle(perm)
            moved += sum(1 for i, p in enumerate(perm) if i != p)
            b = [b[p] for p in perm]
        out.extend(b)
    return " ".join(out), {"sentences": len(sents), "sentences_moved": moved}


def _curly(text: str) -> str:
    # apostrophes inside or at the end of words become ’; remaining quotes alternate open/close
    text = re.sub(r"(?<=\w)'(?=\w|\s|$|[.,;:!?])", "’", text)
    out, dbl, sgl = [], True, True
    for ch in text:
        if ch == '"':
            out.append("“" if dbl else "”"); dbl = not dbl
        elif ch == "'":
            out.append("‘" if sgl else "’"); sgl = not sgl
        else:
            out.append(ch)
    return "".join(out)


def reformat(text: str) -> tuple[str, dict]:
    """Paragraph breaks every BLOCK sentences, curly quotes, lowercase. Words and their order are unchanged."""
    sents = sentences(text)
    paras = [" ".join(b) for b in _blocks(sents)]
    return _curly("\n\n".join(paras)).lower(), {"sentences": len(sents), "paragraphs": len(paras)}


# ---- synonym arm: acceptance rule --------------------------------------------------------------------------------

SYN_MIN, SYN_MAX = 0.08, 0.30
_CORE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.S)
_WORD = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)*$")


def _split_punct(tok: str) -> tuple[str, str, str]:
    m = _CORE.match(tok)
    return m.group(1), m.group(2), m.group(3)


def check_synonym(original: str, candidate: str) -> tuple[bool, dict]:
    """Accept only single-word swaps at fixed positions: same token count; each changed token keeps its leading and
    trailing punctuation, is alphabetic (hyphens allowed) on both sides and differs beyond case; 8-30% changed."""
    a, b = original.split(), candidate.strip().split()
    info = {"tokens": len(a), "candidate_tokens": len(b)}
    if len(a) != len(b) or not a:
        return False, info | {"reason": "token count differs"}
    changed, swaps = 0, []
    for x, y in zip(a, b):
        if x == y:
            continue
        px, cx, sx = _split_punct(x)
        py, cy, sy = _split_punct(y)
        if (px, sx) != (py, sy):
            return False, info | {"reason": f"punctuation changed: {x!r} -> {y!r}"}
        if not (_WORD.match(cx) and _WORD.match(cy)):
            return False, info | {"reason": f"non-word swap: {x!r} -> {y!r}"}
        if cx.lower() == cy.lower():
            return False, info | {"reason": f"case-only change: {x!r} -> {y!r}"}
        changed += 1
        swaps.append([cx, cy])
    frac = changed / len(a)
    info |= {"changed": changed, "fraction": frac, "swaps": swaps}
    if not SYN_MIN <= frac <= SYN_MAX:
        return False, info | {"reason": f"changed fraction {frac:.3f} outside [{SYN_MIN}, {SYN_MAX}]"}
    return True, info


# v2 (D19): the code chooses which words change; the model only names an in-context synonym for each marked word.
SYN_SELECT = 0.35   # share of eligible words marked
STOP = set("""that this with from have been were they their there which would could should about these those also more
most such than then them what when where while will into only other some very over each both because being does just
many much must even make made well like here upon within without through between however therefore thus although
though whether either neither after before during under again further once same another every among since until your
yours ours itself themselves himself herself said says""".split())
_ELIG = re.compile(r"^[a-z]{4,}$")


def eligible(tokens: list[str]) -> list[int]:
    """Positions whose word is lowercase-alphabetic, 4+ letters and not a function word (names and sentence-initial
    capitals are never touched)."""
    return [i for i, t in enumerate(tokens) if _ELIG.match(_split_punct(t)[1]) and _split_punct(t)[1] not in STOP]


def mark(text: str, doc_id: str, attempt: int) -> tuple[list[str], list[int], str]:
    """(tokens, marked positions, text with [[n:word]] markers), seeded by document and attempt."""
    toks = text.split()
    el = eligible(toks)
    rng = random.Random(f"{SEED}:syn:{doc_id}:{attempt}")
    sel = sorted(rng.sample(el, round(SYN_SELECT * len(el)))) if el else []
    shown = list(toks)
    for n, i in enumerate(sel, 1):
        p, c, s = _split_punct(toks[i])
        shown[i] = f"{p}[[{n}:{c}]]{s}"
    return toks, sel, " ".join(shown)


def apply_synonyms(toks: list[str], sel: list[int], mapping: dict) -> tuple[str, int]:
    """Replace each marked word by the model's synonym when it is one lowercase word that differs; else keep it."""
    out, used = list(toks), 0
    for n, i in enumerate(sel, 1):
        cand = str(mapping.get(str(n), "")).strip()
        p, c, s = _split_punct(toks[i])
        if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", cand) and cand != c:
            out[i] = f"{p}{cand}{s}"
            used += 1
    return " ".join(out), used


SYNONYM_PROMPT_V2 = (
    "Below is a text in which some words are marked like [[7:word]]. For each marked word, give one single-word "
    "synonym that means the same thing in that exact context and fits there grammatically (same part of speech, "
    "tense and number). Use lowercase. If no good synonym exists, repeat the word. Answer with only a JSON object "
    "mapping each number to its synonym, for example {{\"1\": \"...\", \"2\": \"...\"}}.\n\nText:\n{text}")


SYNONYM_PROMPT = (
    "Rewrite the text below by replacing roughly one word in six with a synonym that means the same thing in this "
    "context. Rules: replace single words with single words only; keep every other word, all punctuation and the word "
    "order exactly as they are; do not add, remove, merge or split words; do not change names, numbers or technical "
    "terms. Output only the rewritten text, nothing else.\n\nText:\n{text}")


# ---- outline distances ---------------------------------------------------------------------------------------------

def levenshtein(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def role_distance(items_a: list[dict], items_b: list[dict]) -> float:
    """Levenshtein distance between role-name sequences, divided by the longer sequence's length (0 = identical)."""
    ra = [i.get("role_name") or "Other" for i in items_a]
    rb = [i.get("role_name") or "Other" for i in items_b]
    n = max(len(ra), len(rb))
    return levenshtein(ra, rb) / n if n else 0.0
