# An operating envelope for idea-level AI-text detection

A preregistered measurement study of **IdeaLens** (Rajendhran et al., arXiv 2610.06778). IdeaLens detects AI
*ideas* rather than AI *prose*: it extracts a discourse-role outline from a document and classifies the outline.
**ProseLens** is the paper's matched control: the same classifier backbone, trained on the raw text instead of
the outline.

The study asks where the outline abstraction helps, where it costs, and why. It proposes no fix.

- **Preregistration:** [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md), written 2026-11-30, before any data.
  Every later change is in its dated deviation log (D1–D23), each entry written before the data it governs, except
  D23. **D23 is post hoc and labelled so wherever it is used.**
- **Budget:** $0. Open models only, on a university cluster.

---

## Headline: where IdeaLens switches from "AI" to "human" (E3)

![E3 envelope](figures/fig1_e3_envelope.png)

**Setup.** We took 150 human essays from GEDE (BAWE, AAE, PERSUADE). For each, an open model
(Qwen3.8-27B) wrote a new essay on the same assignment, and was handed a share *f* of the human essay's
outline: 0, 20, 40, 60, 80 or 100%. Prose is always the model's, so every output mixes human ideas with AI
prose. The x-axis in the right panel is **measured**, not assumed: *h* is the share of the output's outline
items that match an item of the human source.

| handed over, f | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | human sources |
|---|---|---|---|---|---|---|---|
| measured h (mean) | 0.005 | 0.045 | 0.099 | 0.154 | 0.265 | 0.491 | – |
| **IdeaLens flags** | 99.3% | 98.0% | 84.7% | 54.0% | 31.3% | 8.0% | 0.0% |
| ProseLens flags | 100% | 100% | 100% | 100% | 100% | 98.0% | 0.0% |

*n = 150 per level; Wilson intervals are in [`runs/e3`](#reproducing).*

**Findings.**
- **IdeaLens follows idea provenance smoothly, and ProseLens does not follow it at all.** ProseLens flags every
  output at every level, because the prose is always the model's.
- **The switch point is past the halfway mark.** IdeaLens's fitted fire probability crosses 0.5 at measured
  h50 = **0.23** [0.20, 0.25] (bootstrap over sources). On the nominal scale that is f ≈ **0.66**: an essay
  written from two-thirds human points is still flagged about half the time. At f = 0.6, 54% are flagged.
- **Measured h is capped by the measurement itself.** Re-extracting the same unchanged document keeps only 53% of
  its items (E1, identity arm), and h at f = 1.0 averages 0.49. Rescaled by that ceiling, h50 is 0.43
  *(exploratory, D23)*.
- **The preregistered crossover is uninformative here, as predicted before any data.** Under the primary label
  (human ideas when h ≥ 0.5), IdeaLens's and ProseLens's accuracy curves cross at h = 0.49. Under the 1/3 and 2/3
  sensitivity labels they cross at 0.34 and 0.67. D21 predicted this: ProseLens fires on nearly all model prose,
  so the curves cross at whatever label boundary is chosen. That puts the result in the first row of the
  preregistered E3 table ("a clear crossover") by construction. The informative numbers are h50 and the fire-rate
  table.
- **At f = 1.0, IdeaLens flags 8.0% [4.6, 13.5].** On GEDE's own "human ideas, AI prose" documents, Gate A
  measured 1.0%. The model not using the points it was handed does not explain the gap. When it used more of
  them, IdeaLens flagged more often, not less: 12% against 4%, with overlapping intervals *(exploratory, D23)*.
  A difference between our generation prompt and GEDE's is the likely cause. We report the gap as open.

**Reading for deployment.** IdeaLens's flag means "most of the outline is not traceable to a human source". It
does not mean "any AI-originated idea". A mostly human-ideated essay with AI prose is left alone, which is the
design intent. An essay built on a minority of human points, around 40%, is flagged most of the time.

---

## E1: does paraphrase move the outline, or does any surface edit?

![E1 movement](figures/fig2_e1_movement.png)

**Setup.** 400 AI essays from GEDE's DIPPER condition (200 questions × 2 generators), each in five versions:
- the clean original, re-extracted (the identity arm);
- DIPPER's paraphrase;
- three edits meant to keep the content: synonym swaps, reordering sentences within blocks of 4, and
  reformatting.

Movement is the share of the clean outline's items kept, net of the identity arm. Intervals are a cluster
bootstrap by question. Embeddings come from Qwen3-Embedding-0.6B, with match threshold τ = 0.862 set by the
paper's rule on our data.

| arm | items kept, net | IdeaLens flip | ProseLens flip |
|---|---|---|---|
| DIPPER | **−0.341** [−0.368, −0.315] | **28.6%** net [24.0, 33.6] | 2.0% [0.8, 3.5] |
| synonym | −0.032 [−0.058, −0.007] | 0.0% | 0.0% |
| reorder | −0.020 [−0.047, +0.009] | 0.8% | 0.0% |
| format | +0.045 | 0.0% | 0.0% |

Figure 2 plots raw flip rates. The identity arm flips 0.3%, so DIPPER's raw rate is 28.9%.

**Preregistered reading: row 2** of §5. "DIPPER moves the outline, and so does at least one content-preserving
arm." This is decided mechanically by the D16 rule: the synonym arm's lower bound (−0.058) is past the −0.05
margin. We report row 2 as the outcome, with three facts beside it:
- the synonym effect is a tenth of DIPPER's, and it flips no verdicts;
- the synonym swaps also change the document embedding measurably (cosine 0.952, against 0.977 for reorder and
  0.983 for format), so the arm is not fully content-neutral;
- reading reorder and format alone would give row 1. That reading was **not** preregistered and is not our
  result.

The robust part is that DIPPER moves the outline about ten times as far as any control, and IdeaLens's verdict
follows it.

---

## E0: is the verdict reproducible?

![E0 reproducibility](figures/fig3_e0_reproducibility.png)

We extracted 138 Gate A documents three more times each (4 extractions in all), oversampling the region near
the 1% cut.

- **Near the cut** (|logit distance| < 2, n = 88): 58.0% [47.7, 68.2] get the same verdict in all 4 runs.
  Pairwise agreement is 77.5% [71.8, 83.0]. The paper measured 52.5% and 76.6% with Gemini (§I.5): open and
  closed extractors are similarly noisy.
- **Averaging helps.** Averaging 2 extractions raises agreement between disjoint pairs to 84.8% [78.0, 90.9].
- **In deployment the noise is rare.** Weighted to the gate's distribution, where only 38 of 3,315 documents lie
  within ±0.5 logits of the cut, resubmitting a document flips its verdict **0.82%** [0.58, 1.09] of the time.

---

## E2: is the extractor weaker on speculative fiction?

![E2 genre](figures/fig4_e2_genre.png)

TwiceTold: 50 human rewrites of AI stories, which have AI ideas and human prose, and the 50 AI originals.
Stories are grouped by a genre rule frozen before scoring: speculative S, realist N, ambiguous A. n = 50 is
descriptive, never a test (§4).

| | ours | paper |
|---|---|---|
| AI originals flagged | 96.0% (48/50) | 96.0% |
| **Human rewrites flagged** | **32.0%** (16/50) [20.8, 45.8] | 68.0% |
| rewrites, speculative / realist / ambiguous | 22.7% / 50.0% / 25.0% | 68.2% / 81.2% / 50.0% |

The paper's column for the genre row uses its published per-story scores split by our strata, so no extraction
on our side is involved.

- **The pipeline transfers to originals but not to rewrites** *(exploratory diagnostic, D23)*:
  - We rank the stories much as the paper does: Spearman 0.77 on one extraction, 0.84 on the mean of 4.
  - But our P(AI) on rewrites sits far lower: mean 0.51, against the paper's 0.80.
  - The 19 stories only the paper flags were confident flags (its median P(AI) 0.977, ours 0.33). They are not
    borderline disagreements.
- **Gate A never tested this cell.** It is AI ideas with human prose. The gate covered human documents, human
  ideas with AI prose, task essays and summaries. Passing the gate on GEDE therefore does not guarantee transfer
  to that cell. On the hardest case, IdeaLens's verdict depends on which extractor wrote the outline.
- **Genre.** Both pipelines detect speculative rewrites less often than realist ones (ours 23% vs 50%; the
  paper's own scores 68% vs 81%). The intervals overlap.
- **The paper's "12 of 16 misses are speculative" is mostly base rate.** Of the paper's 16 misses, 13 are
  speculative or ambiguous (81%), but those stories make up 68% of all rewrites. With ambiguous kept apart, 50% of
  our misses are speculative, against a 44% share of stories.

---

## Gate A: does the open pipeline reproduce the paper?

This gate ran before any experiment. Our extractor is the open Qwen3.8-27B-FP8 in place of the paper's Gemini,
feeding the released IdeaLens classifier at the paper's global 1% cut, on GEDE.

| arm | ours | paper |
|---|---|---|
| human | 0/916 flagged | 1/915 |
| human ideas, AI prose | 1.00% | 1.56% |
| task | 99.5% | 99.41% |
| summary | 96.22% | 94.87% |

All four arms fall inside the preregistered equivalence margins: **PASS**.

---

## Limitations
- **One open extractor.** Gemini was dropped to keep the budget at $0 (D13). All Gemini comparisons use the
  paper's published numbers.
- **Item matching.** Qwen3-Embedding-0.6B replaces text-embedding-3-large (D16). The threshold τ was recomputed by
  the paper's rule. Strict matching caps measured provenance at about 0.53.
- **E3 generation.** E3 essays run 1.33× the source length (median). The model is one open model with one
  prompt.
- **Sample sizes.** E2 is 50 + 50 stories and is descriptive only.
- **E0 near-cut sample.** E0's near-cut bin has 38 documents (D18), because the gate sample has few documents
  near the cut.

## Reproducing

```bash
pip install -e .        # Python ≥ 3.11
PYTHONPATH=src:upstream/IdeaLens/src pytest -q tests
python -m envelope.figures runs data figures
```

- **Cluster steps.** The full GPU pipeline (download, extraction, scoring, embedding) is in
  [`docs/RUNBOOK.md`](docs/RUNBOOK.md). Upstream code is fetched at pinned revisions ([`docs/GATES.md`](docs/GATES.md)).
- **Not distributed.** `data/` and `runs/` stay out of the repository: AAE is licensed for research use only, and
  GEDE and TwiceTold are CC BY-NC-SA. Figures are built from the aggregate result files `runs/*/e*_results.json`.
- **Citations.** Cite IdeaLens (arXiv 2610.06778), GEDE, TwiceTold and AAE (Stab & Gurevych) when using this
  work.
