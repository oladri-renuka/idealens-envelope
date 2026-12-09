"""The request the open extractor sends, built from idealens's own prompts (preregistration D7, D11)."""
import pytest

prompts = pytest.importorskip("idealens.prompts")
from envelope.providers import NON_THINKING, THINKING, QwenCompatible  # noqa: E402

DOC = "The council approved the pipeline after three dry summers."


@pytest.fixture
def prov():
    return QwenCompatible("http://127.0.0.1:1/v1", "qwen")   # no request is sent; params() only builds the body


def test_extraction_is_sampled_thinking_with_rep_seed(prov):
    kw = prov.params(prompts.extraction_prompt(DOC, "News Article", True, prompts.SEED + 3))
    assert kw["extra_body"] == THINKING
    assert kw["extra_body"]["temperature"] == 1.0          # never greedy
    assert kw["seed"] == prompts.SEED + 3
    assert kw["max_tokens"] == 64000


def test_format_gate_is_non_thinking_at_production_seed(prov):
    kw = prov.params(prompts.classification_prompt(DOC))
    assert kw["extra_body"] == NON_THINKING
    assert kw["seed"] == prompts.SEED
    assert kw["max_tokens"] == 1024


def test_seed_does_not_change_the_prompt():
    a = prompts.extraction_prompt(DOC, "News Article", True, prompts.SEED)
    b = prompts.extraction_prompt(DOC, "News Article", True, prompts.SEED + 1)
    assert (a.system, a.user) == (b.system, b.user)
