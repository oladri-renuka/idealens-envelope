# Gates

Resolved 2026-11-30. No model downloaded, no document perturbed, no outline extracted. Each answer has the URL it
was checked against and the revision pinned at that time.

## Summary

| Gate | Question | Answer | Consequence |
|---|---|---|---|
| G1 | Does the repo ship the outline extractor and its prompts? | **Yes** | E1 can run as designed. The extractor *model*, however, is proprietary (see "The extractor is not free" below) |
| G2 | Are GEDE and TwiceTold downloadable? | **Yes, both** | E1 and E2 both stay |
| G3 | Are IdeaLens / ProseLens openly licensed on HF, and is DIPPER downloadable? | **Yes** | The free plan is not ended by licences |

All three gates pass. The binding constraint is the **$0 budget**, not a gate: the released pipeline extracts outlines
with a paid model. That is a decision for the project owner, set out at the end.

## G1 — the extractor

- Repo: <https://github.com/RishanthRajendhran/IdeaLens>, pinned at
  `7ac1b2ebcc61dcefdb79fe088f9f67ecb435ee55` (2026-10-21, "idealens 0.1.7"). Licence CC BY-NC-SA 4.0 (README).
- `src/idealens/extract.py` is the extractor: document → role-labelled outline, with JSON validation and up to two
  repair rounds. `src/idealens/prompts.py` builds the prompt; `paper/prompts/extraction/` holds the prompt text
  (`labeled_outline_extraction_en.txt`), its schema, and the six worked examples per format
  (`fewshot/n6_exemplars.json`). The outline paraphrase prompt the training data went through is
  `paper/prompts/deleak/canonical_paraphrasing_v1.txt`.
- Providers: `gemini` (default), several hosted APIs, and `compatible` (any
  OpenAI-compatible endpoint, i.e. a vLLM server on Zaratan).

### The extractor is not free

- The default and the calibrated extractor is **`gemini-3.7-flash`**, 6 exemplars, thinking HIGH. The README:
  "The published thresholds were fitted on `gemini-3.7-flash` outlines. With another extractor every record carries a
  warning".
- The paper's own Limitations (§A, "Dependence on a proprietary extractor"): about **$0.018 per document in bulk**,
  and "we tested only proprietary frontier models".
- Prompt size: 35,000–60,000 tokens with the six exemplars, 15,000–24,000 without (`extract.py` docstring). Most
  of the output is reasoning tokens (`cost.py`). Price table in `cost.py`: $0.75 / M in, $0.075 / M cached in,
  $3.75 / M out; batch mode halves it.
- The eval-set outlines the paper used for GEDE are **not released**. TwiceTold ships only `writer_outline` (the
  outline the human writer worked from), not IdeaLens's extraction of each story. So every condition in E1–E3 needs
  fresh extractions.

## G2 — the data

### GEDE

- Paper: Gehring & Paaßen, arXiv 2508.08096 (v2, 2026-09-11, retitled "Limits of LLM Text Detectors in Education").
- Repo: <https://github.com/lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts>, pinned at
  `fc84dfe33619eefbc3a6014c191ad9a43f8543cc` (2026-02-02). The data ships in the repo as
  `database/database.db.zip`, SHA-256 `56c8327bc3d44d7da285acbe686203e49dd4597d9f7eccac53046eafaba919f0`.
- Licence: the README says CC BY-NC-SA 4.0. The repo has no LICENSE file and the paper names none. Record both.
- **The DIPPER arm is paired.** Every DIPPER row (`jobs.prompt_mode = 'dipper-<job_id>'`, 1,783 rows, 0 empty)
  carries `answers.rewrite_of`, the id of the clean essay it paraphrased. All 1,783 originals are `task`-arm essays
  (the model given only the assignment): 904 Llama-3.3-70B-Instruct and 879 gpt-4o-mini-2024-07-18. E1 can
  therefore use GEDE's own attacked/clean pairs, the exact documents behind the 77.6%, without re-running DIPPER for
  that arm.
- DIPPER's settings (lexical/order diversity, prefix) are **not in the paper or the repo**. The paper says only
  that it used DIPPER [Krishna et al. 2023] and that "The online supplement provides all exact prompts and
  generation parameters". The repo has no DIPPER generation code (searched 2026-11-30). Treat the GEDE DIPPER
  arm as a fixed artefact with unknown knobs.
- An observation, not yet a finding: the first DIPPER row inspected (answer 5136) opens by restating the assignment
  instructions ("You should also indicate the reasons for your opinion…"). If that recurs, DIPPER is adding content,
  which is directly relevant to E1.

### TwiceTold

- <https://huggingface.co/datasets/rishanthrajendhran/TwiceTold>, pinned at
  `4136243dd21cd25918b48f7136ced9986ef55c4a`, not gated, CC BY-NC-SA 4.0.
  `human_rewrite.parquet` SHA-256 `64fb01143a8d1687948a54fe5fabf872f741b3d758ae18ac00e26423ef4d2db7`;
  `ai_original.parquet` SHA-256 `e8e5c265db028e0268c7db2ae2892c9bab45305b06ed1ddf9111516868f06210`.
- 50 rewrites, 50 originals, 15 fields. Includes `genre` (**50 distinct genres, one per story**), `writer_outline`,
  and the paper's own `idealens_p_ai` / `proselens_p_ai` per story.
- Because the paper's per-story scores ship with the data, E2 cannot be blind to them. Its genre strata are
  therefore fixed in `configs/twicetold_genre_strata.json` by a written rule, today, before any per-story score
  was read. Only the summary of `idealens_p_ai` was printed while checking the file (mean 0.798, median 0.96).

## G3 — weights

Checked through the HF API on 2026-11-30. None is gated.

| Model | Revision | Licence | Backbone |
|---|---|---|---|
| `rishanthrajendhran/IdeaLens` | `bade04d48488f0034515daec541dd3cf649c5362` | OpenMDW-1.1 (the base model's) | Nemotron-3.5-Lightning-30B-A3B, needs one 80 GB GPU (59 GiB weights) |
| `rishanthrajendhran/ProseLens` | `b1f0a1cb9b3fd08022f6b78cc40f4d59af591df9` | OpenMDW-1.1 | same |
| `rishanthrajendhran/IdeaLens-NoParaphrase` | `090be87ea6d8c8c187a363f52d7979a8e063633d` | OpenMDW-1.1 | same; trained on raw outlines |
| `rishanthrajendhran/IdeaLens-ModernBERT-L` | `bdb5047ae0073b9c92cc6f633c04478741b3098b` | CC BY-NC-SA 4.0 | ModernBERT-large |
| `rishanthrajendhran/ProseLens-ModernBERT-L` | `c00074fd13f8603d246d2338f79d60498c52b4e8` | CC BY-NC-SA 4.0 | ModernBERT-large |
| `kalpeshk2011/dipper-paraphraser-xxl` | `c1fbf7a958a2aab022e9e6f81f7a3139f9e6ee3c` | Apache-2.0 | T5-XXL, 11B |

The vLLM extra of `idealens` pins `vllm==0.21.*`, `transformers>=5.15`, `xgrammar==0.2.1`. That differs from
the vLLM in other environments on the same cluster, which is one more reason for this project's own venv (§7).

## What the paper's appendix already covers

The preregistration's facts table was built from the paper's HTML, which omits the appendices. The appendices
(PDF §I, and `paper/results/*.md` in the repo) already contain measurements that §1–§4 of the preregistration assumed
were missing. Each is logged in the deviation log. In short:

1. **§I.3 "Do attacks preserve content?"** measures document cosine and outline-item retention between clean and
   attacked documents, for DetectRL-X (11 attacks, including two paraphrasers) and DetectionAI (StealthGPT). On
   DetectRL-X decoder and seq2seq paraphrasing, documents IdeaLens still catches keep 84% / 81% of outline items
   against 34% / 21% for those it misses (Spearman of items kept with P(AI) ≈ +0.63). **GEDE is not in Tables 34–35.**
   The GEDE DIPPER arm, the 77.6% the paper calls "one weakness", has no content-preservation measurement.
2. **§I.4 "Content-preserving transformations"** (in-domain): verdicts survive a raw vs paraphrased outline (98.6%),
   sentence-by-sentence paraphrase of the source before extraction (98.6%) and an extractor swap (98.8%).
   Shuffling outline items costs little (AUC 0.993); the role sequence alone gives AUC 0.601.
3. **§I.5 extraction variance**: verdicts are stable across 5 extractions for 94.0% of random out-of-domain
   documents, but for only 52.5% of documents near the cut. **This is a noise floor that E1 must subtract.**
   Without it, "the outline moved under DIPPER" cannot be told apart from "the outline moves under re-extraction".
4. **MELD, Table 32**: a *synonym* attack lowers IdeaLens from about 86% (other character-level attacks) to 76.3%.
   E1's "synonym substitution" control cannot be assumed neutral.
5. **The clean GEDE number is published**: the `task` arm, the very documents DIPPER attacked, is 99.5% for
   IdeaLens · outline, 99.9% for IdeaLens · document and 100.0% for ProseLens (Table 31; `paper/results/gede.md`).
6. The Limitations section states E1's open question in so many words: some attacks "change content as well as
   style … but we cannot fully separate that from a genuine weakness". That sentence is what E1 is for.

What stays new after reading the appendix: content preservation on **GEDE's DIPPER pairs**; content-preserving
controls applied to **the same** documents, with a **re-extraction noise floor**; **role-sequence** movement (the
appendix measures item content only); and the classifier-vs-abstraction split (row 3 of §5). E3, a continuous
provenance sweep with a crossover, appears nowhere in the paper: IdeaShift has six discrete levels, and "Binary labels
for mixed ideas" is listed as future work.

## The decision this leaves open

E1 at full size on GEDE (1,783 originals + 1,783 DIPPER + 3 controls + one re-extraction arm ≈ 10,700 extractions)
costs about **$190** at $0.018 per document. A preregistered subsample of 400 pairs costs about $45 (6 arms × 400 ×
$0.018), and less in batch mode. The free alternative is to serve an open model on Zaratan behind `--provider
compatible`. That has three costs: (a) the object of study is no longer the released pipeline; (b) the published 1%
cuts no longer hold, so `idealens calibrate` must be run on human documents first; (c) the paper's extractor-swap
evidence (98.8%) covers only GPT-5.6-family extractors, not open models. A hybrid keeps the money small: run the open
extractor everywhere, and validate it against `gemini-3.7-flash` on a small subset.
