import collections

from envelope import textops as T
from envelope.stats import cluster_bootstrap_mean

TXT = ("Many people believe that school uniforms help students. However, critics disagree. They say uniforms limit "
       "self-expression! Is that true? \"Uniforms are cheap,\" one parent said. Studies from 2019 show mixed results. "
       "In conclusion, the debate continues.")


def test_sentences():
    s = T.sentences(TXT)
    assert s[0] == "Many people believe that school uniforms help students."
    assert "Is that true?" in s
    assert "\"Uniforms are cheap,\" one parent said." in s
    assert "Studies from 2019 show mixed results." in s
    assert len(s) == 7


def test_reorder_keeps_words_and_moves_sentences():
    out, info = T.reorder(TXT, "gede_1")
    assert sorted(out.split()) == sorted(TXT.split())
    assert out != TXT and info["sentences"] == 7 and info["sentences_moved"] >= 2
    assert T.reorder(TXT, "gede_1")[0] == out          # deterministic per id
    blocks_in = [set(b) for b in T._blocks(T.sentences(TXT))]
    blocks_out = [set(b) for b in T._blocks(T.sentences(out))]
    assert blocks_in == blocks_out                      # sentences only move inside their block of 4


def test_reformat_keeps_words():
    out, info = T.reformat(TXT)
    norm = lambda s: [w.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'") for w in s.split()]
    assert norm(out) == norm(TXT.lower())
    assert out.count("\n\n") == info["paragraphs"] - 1 == 1
    assert "“uniforms are cheap,” one parent said." in out


def test_check_synonym():
    a = "The quick brown fox jumps over the lazy dog, again and again today."
    ok, info = T.check_synonym(a, "The fast brown fox leaps over the lazy dog, again and again today.")
    assert ok and info["changed"] == 2 and info["swaps"] == [["quick", "fast"], ["jumps", "leaps"]]
    assert not T.check_synonym(a, "The fast brown fox jumps over the lazy dog again and again today.")[0]   # comma
    assert not T.check_synonym(a, "The very fast brown fox jumps over the lazy dog, again and again today.")[0]
    assert not T.check_synonym(a, "The Quick brown fox jumps over the lazy dog, again and again today.")[0]  # case
    assert not T.check_synonym(a, a)[0]                                                                    # 0%
    many = "The fast tan wolf leaps above a idle hound, anew plus anew now."
    assert not T.check_synonym(a, many)[0]                                                                 # > 30%


def test_role_distance():
    r = lambda *xs: [{"role_name": x} for x in xs]
    assert T.role_distance(r("A", "B", "C"), r("A", "B", "C")) == 0
    assert T.role_distance(r("A", "B", "C"), r("A", "C")) == 1 / 3
    assert T.role_distance(r("A", "B"), r("B", "A")) == 1.0
    assert T.role_distance([], []) == 0


def test_cluster_bootstrap_mean():
    cl = {i: [float(i % 2)] for i in range(200)}
    m, lo, hi, n = cluster_bootstrap_mean(cl, n=2000)
    assert m == 0.5 and n == 200 and lo < 0.5 < hi and hi - lo < 0.2
    m, lo, hi, n = cluster_bootstrap_mean({1: [1.0, float("nan")], 2: [0.0]}, n=500)
    assert m == 0.5 and n == 2


def test_mark_and_apply_synonyms():
    text = "Many careful students believe uniforms reduce bullying, though Critics disagree strongly."
    toks, sel, shown = T.mark(text, "gede_1", 0)
    assert all(T._split_punct(toks[i])[1].islower() for i in sel)
    assert "Critics" not in [T._split_punct(toks[i])[1] for i in sel] and "though" not in [toks[i] for i in sel]
    assert shown.count("[[") == len(sel) and T.mark(text, "gede_1", 0)[1] == sel
    mapping = {str(n): ("pupils" if T._split_punct(toks[i])[1] == "students" else "X y") for n, i in enumerate(sel, 1)}
    out, used = T.apply_synonyms(toks, sel, mapping)
    assert len(out.split()) == len(toks)
    assert used == ("students" in [T._split_punct(toks[i])[1] for i in sel])
    marked_bully = [n for n, i in enumerate(sel, 1) if toks[i] == "bullying,"]
    if marked_bully:
        out2, _ = T.apply_synonyms(toks, sel, {str(marked_bully[0]): "harassment"})
        assert "harassment," in out2.split()
