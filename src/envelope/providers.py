"""The two extractors this project compares (preregistration D7).

Open: Qwen/Qwen3.8-27B-FP8 served by vLLM behind idealens's "compatible" provider. idealens asks for reasoning only on
extraction prompts (Prompt.reasoning == "high"); classification prompts carry none and allow 1,024 output tokens.
QwenCompatible mirrors that split: thinking mode for extraction, non-thinking mode for classification, each at the
sampling settings Qwen's model card recommends for that mode. It is never greedy: the reference extractor is sampled
(Gemini "at default temperature", paper §I.5), so a greedy extractor would have zero self-noise by construction.

Gemini: idealens's own GeminiAPI, unchanged (gemini-3.7-flash, thinking HIGH, the corpus's request body).

Both receive the same per-request seed: repetition r uses idealens.prompts.SEED + r, and r = 0 is the production request.
"""
from __future__ import annotations

from idealens.providers import make
from idealens.providers.openai_compat import OpenAIChat

QWEN_REPO = "Qwen/Qwen3.8-27B-FP8"
QWEN_REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"

# Qwen3.8-27B model card, "Best Practices", rev c3a462cc.
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
            "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": True}}
NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
                "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": False}}


class QwenCompatible(OpenAIChat):
    def __init__(self, base_url: str, served_name: str, **kw):
        super().__init__(model=served_name, base_url=base_url, kind="compatible", **kw)

    def params(self, p) -> dict:
        kw = super().params(p)
        body = dict(THINKING if p.reasoning else NON_THINKING)
        # the OpenAI client sends extra_body keys at the top level of the request, where vLLM reads sampling fields
        kw["extra_body"] = body | dict(kw.get("extra_body") or {})
        return kw


def build(name: str, base_url: str | None = None, served_name: str | None = None):
    if name == "open":
        if not base_url or not served_name:
            raise SystemExit("--extractor open needs --base-url and --served-name")
        return QwenCompatible(base_url, served_name)
    if name == "gemini":
        return make("gemini")   # GEMINI_API_KEY from the environment; model gemini-3.7-flash
    raise SystemExit(f"unknown extractor {name!r}")
