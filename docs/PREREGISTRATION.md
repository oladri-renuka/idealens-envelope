# Preregistration: an operating envelope for idea-level AI-text detection

Written 2026-11-30, before any model was downloaded, any document was perturbed, and any
outline was extracted. Changes after this date go in the deviation log at the end, with dates.

**Public copy (2026-12-08).** Personal planning notes that carry no scientific content were removed from
this copy before it was published: the header's notes on who the work is for, the names of the author's unrelated
projects in §7, two administrative items in §8, and all of §9. Every question, gate, experiment, interpretation
rule and deviation-log entry is unchanged, apart from the wording of three cross-references to the removed text
(in §7, D2 and D10). Separately, the deviation log's opening paragraph was corrected on 2026-12-08: it had said
every entry predated all data, which is true only of D1–D12.

**Standalone by construction.** Its own directory, package (`envelope`), cluster venv and data. It uses no paid API
and no LLM judge. See §7.

---

## 1. Question

IdeaLens (Rajendhran, Choi, Russell, Namuduri, Bölöni-Turgut, Karpinska, Wieting, Iyyer;
arXiv 2610.06778, 5 Oct 2026) detects AI **ideas** rather than AI **prose**. It extracts a
paraphrased discourse-role outline from a document and classifies that outline. ProseLens is
its matched control: same backbone, same documents, same labels, raw text instead of an
outline. The paper's own framing is that the outline is the only difference between them.

The tool is in public use at ideadetector.ai as of 2026-10-06, and was covered by *Science*
(10-12), *Nature* (10-13) and BBC World Service (10-16). **There is no published guidance on
where it is the right tool and where it is not.**

**Q.** Across document types and perturbations, when does the outline abstraction help, when
does it cost, and what mechanism explains each boundary?

This is a measurement study. Every experiment below yields an informative result in both
directions; none of them proposes a fix or promises an improvement. That is deliberate — see §5.

## 2. Facts this design rests on

All from arXiv 2610.06778 unless noted. Marked **[v]** where read directly from the paper's
HTML on 2026-11-26, **[u]** where it still needs confirming against the current version.

| fact | value | status |
|---|---|---|
| DIPPER paraphrase on GEDE | IdeaLens 77.6%, ProseLens 97.1%, Pangram 4 95.1% | [v] |
| The paper's explanation for it | "we suspect this attack changes content as well as style" | [v] |
| Clean (unattacked) GEDE number | **not stated in the paper** | [v] |
| TwiceTold (50 human stories written from AI outlines) | IdeaLens 68% (95% CI 54–79), ProseLens 0%, Pangram 4 8% | [v] |
| TwiceTold error concentration | 12 of 16 errors on speculative / fantasy stories | [v] |
| Mixed-provenance accuracy | IdeaLens 81.3%, ProseLens 25.4%, Pangram 4 25.9% | [v] |
| Shared-provenance accuracy | IdeaLens 95.3%, ProseLens 99.1%, Pangram 4 98.5% | [v] |
| Standard 19 benchmarks | IdeaLens 91.1% @ 0.6% FPR, ProseLens 98.9% @ 0.7%, Pangram 4 97.3% @ 0.3% | [v] |
| IdeaShift level 0 → level 5 | 94.9% → 6.8% flagged; ProseLens and Pangram 86–100% throughout | [v] |
| Minor LLM corrections, human essays flagged (GEDE) | IdeaLens 0.5%, Pangram 4 54.6%, ProseLens 45.8% | [v] |
| Content-preserving LLM rewrite, flagged (GEDE) | IdeaLens 2.6%, Pangram 4 94.3%, ProseLens 77.1% | [v] |
| HART paraphrases of human docs, flagged | IdeaLens 4.9%, Pangram 4 42.8%, ProseLens 44.5% | [v] |
| Humanization / adversarial attacks | IdeaLens drops 6.4 pts on average, Pangram 4.9, ProseLens 10.6; sets unnamed | [v] |
| Training labels | silver labels from **Pangram 3.3.2**; evaluated against **Pangram 4** | [v] |
| Benchmark count | stated as 10 in the introduction and 12 in §4 | [v] |
| Aggregate figures 94.7% / 5.6% / 5.3% | not reconciled against each other in the text | [v] |

**The shared-provenance row is the hinge of this project.** IdeaLens is *better* than both
baselines on mixed-provenance documents by ~55 points and *worse* than both on ordinary
single-source documents. That trade-off is reported and never characterised.

## 3. Gates — resolve all three before writing any experiment code

These are go/no-go. Each one can kill or reshape the project, so none is assumed.

- **G1. Does `github.com/RishanthRajendhran/IdeaLens` ship the outline extractor and its
  prompts**, or only the trained classifier? The extractor is the object of study in E1 and E2.
  Classifier only → the project degrades to black-box probing and E1 is **cut**, not adapted.
- **G2. Are GEDE and TwiceTold publicly downloadable?** If TwiceTold is not released (the
  stories are human-written for the paper), E2 is cut.
- **G3. Are the IdeaLens and ProseLens checkpoints openly licensed on HuggingFace,** and does
  DIPPER (Krishna et al.) still have downloadable weights? Any "no" here ends the free plan.

Record each answer with a date and a URL in `docs/GATES.md`. **Do not proceed past a failed
gate by substituting the public demo for the released model** — rate-limited black-box calls
to ideadetector.ai are not a reproducible measurement and would be an abuse of a public service.

## 4. Experiments

Every measurement reports **IdeaLens and ProseLens side by side**, because they differ only in
the outline step; the gap between them *is* the outline's contribution. Pangram 4 is omitted
throughout: it is a commercial API, and including it would make the project cost money.

### E1 — Does the outline move under DIPPER?

Tests the paper's own stated suspicion. Perturb documents four ways and measure how far the
extracted outline moves, as the primary quantity:

| condition | expected to change content? |
|---|---|
| DIPPER paraphrase | the paper suspects yes |
| synonym substitution at fixed propositions | no |
| sentence reordering within sections | no |
| formatting / whitespace / casing | no |

Outline movement is measured three ways, reported together: discourse-role sequence edit
distance, per-role content overlap, and whether the classifier's decision flips. The
content-preserving arms are the control: **a perturbation that leaves content intact should
leave the outline intact.** If it doesn't, the extractor is unstable and the 77.6% needs a
different explanation.

Because the clean GEDE number is not published, E1 establishes its own unattacked baseline on
the same documents before perturbing anything.

### E2 — Is the extractor weaker on speculative fiction?

12 of 16 TwiceTold errors are on speculative or fantasy stories. The hypothesis to test is
whether the outline extractor is less reliable when a document's "ideas" are invented
world-facts rather than argumentative claims. Stratify TwiceTold by genre, compare extractor
stability (re-extract under reseeding) and classifier confidence across strata.

With n = 50 and 16 errors, this is **underpowered by construction** and is reported as a
descriptive stratification with intervals, never as a significance test. Say so in the writeup.

### E3 — The provenance envelope

Sweep the human/AI mixture of a document continuously rather than at the paper's discrete
IdeaShift levels, and plot IdeaLens and ProseLens accuracy against mixture. The deliverable is
the crossover point: the provenance ratio at which the outline stops paying for itself. That
number is what a practitioner needs and what the paper does not give.

## 5. Interpretation, fixed in advance

| E1 outcome | reading |
|---|---|
| Outline moves under DIPPER, stable under content-preserving arms | The paper's suspicion is confirmed. The defense is principled, and the 77.6% is the expected cost of a genuine content change rather than a hole |
| Outline moves under DIPPER **and** under content-preserving arms | The extractor is unstable to surface edits. The 77.6% is not explained by content change, and extractor robustness is the open problem |
| Outline stable under DIPPER, decision still flips | The failure is in the classifier, not the abstraction. The outline is doing its job and the head is not |

| E3 outcome | reading |
|---|---|
| A clear crossover | Deployment guidance: route by estimated provenance. The envelope is the contribution |
| No crossover, IdeaLens dominates past some floor | The shared-provenance cost is smaller than the headline numbers suggest, and the paper undersells itself |
| No crossover, ProseLens dominates except at extremes | Idea-level detection is a narrow-band tool, and saying so precisely is the contribution |

**No outcome here is a failure.** That is the reason this project was chosen over one that
proposes a defense: a defense can come out empty, a measurement cannot. The one real risk is
a failed gate in §3, which is why the gates come first.

## 6. Compute and cost

**$0.** Open weights only, on Zaratan: IdeaLens and ProseLens checkpoints, DIPPER, and an
open paraphraser. Inference only — no training run, no API, no LLM judge, no reward model.
Own venv, built from scratch, pinned in `requirements.txt`.

Zaratan is a scheduling constraint, not a financial one. All runs go through `sbatch`;
nothing runs on a login node. All code prints stage, count, percentage and ETA.

## 7. Independence

Nothing in this project imports from, reads from, or requires any other codebase beyond the pinned upstreams
listed in `docs/GATES.md`. It uses its own venv, not one shared with an unrelated project, so its results cannot
be coupled to anyone else's environment. *(Public copy: the names of the author's other projects were removed.)*

## 8. Deliverables

1. `docs/GATES.md` — the three gate answers with dates and URLs. Written first.
2. Repo with a README leading on the E3 crossover figure.
3. **Figure 1:** outline movement by perturbation type, DIPPER against the three
   content-preserving controls, IdeaLens and ProseLens.
4. **Figure 2:** the provenance envelope, with the crossover marked.
5. A one-page summary.

## 9. (Removed from the public copy)

Personal planning notes; no scientific content.

## Deviation log

Entries are dated. D1–D12 were written before any model was downloaded, any document was perturbed or any outline
was extracted; their evidence is in `docs/GATES.md`. Each later entry states what it was written before (or, for D23,
after). The dates are the author's own record: this repository's history begins on 2026-12-08, after the data, so it
does not independently prove them.

**D1 (2026-11-30). Facts table, "Clean (unattacked) GEDE number: not stated" is wrong.** The DIPPER rows of GEDE
paraphrase the `task` arm (verified through `answers.rewrite_of` in GEDE's database: all 1,783 originals are `task`
essays). The paper reports that arm: IdeaLens · outline 99.5%, IdeaLens · document 99.9%, ProseLens 100.0%
(appendix Table 31, `paper/results/gede.md`). E1 still re-measures its own clean baseline, because it uses its own
extractions, but it no longer claims to supply a missing number.

**D2 (2026-11-30). §1 and §2 understate what the paper already measures.** The facts table was read from the HTML,
which omits the appendices. Appendix §I.3 already measures outline-item retention under attacks on DetectRL-X and
DetectionAI, and finds that paraphrase attacks IdeaLens misses keep far fewer outline items (Spearman ≈ +0.63).
§I.4 already shows verdict invariance under three content-preserving transformations in-domain. The Limitations
section states the open problem: "we cannot fully separate that from a genuine weakness". E1's claim to novelty is
narrowed to what the appendix does not contain: (a) GEDE's own DIPPER pairs, which are absent from Tables 34–35;
(b) content-preserving controls on the *same* documents; (c) a re-extraction noise floor; (d) role-sequence
movement; (e) the abstraction-vs-classifier split. Any summary of this work must acknowledge §I.3 explicitly. The paper's authors wrote it.

**D3 (2026-11-30). E1 gains a fifth arm: identity re-extraction.** Appendix §I.5 shows that only 52.5% of
near-cut documents keep the same verdict across five extractions. Outline movement under a perturbation is
reported **net of** the movement between two extractions of the unchanged document. Without this arm, "unstable
extractor" (row 2 of the E1 table in §5) cannot be distinguished from "unstable under any re-extraction".

**D4 (2026-11-30). Synonym substitution is no longer assumed content-preserving for IdeaLens.** MELD's synonym
attack lowers IdeaLens to 76.3%, against about 86% under the other character-level attacks (appendix Table 32).
The arm stays, but its preservation is now *measured* (document cosine and item retention, as in §I.3), not
assumed. The interpretation table in §5 is applied to an arm only if that arm passes the preservation measurement.

**D5 (2026-11-30). E2's strata are a genre rule, not story labels.** TwiceTold has 50 distinct genres, one per
story, and ships the paper's per-story scores. To stay blind to outcomes, the strata were fixed by a written rule in
`configs/twicetold_genre_strata.json` (S 22, N 16, A 12) before any per-story score was read. With S at 44–68% of
the set (depending on A), the paper's "12 of 16 errors" (75%) is compared against that base rate, not against 50%.

**D6 (2026-11-30). §6 "$0" conflicts with the released pipeline.** The calibrated extractor is `gemini-3.7-flash`,
about $0.018 per document (paper §A). GEDE's and TwiceTold's eval-set extractions are not released. Resolved by D7.

**D7 (2026-11-30). Extractor: open model everywhere, Gemini on a small validation subset. §6 becomes "≈$10".**
- Open extractor: `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` (Apache-2.0, 262k context),
  served by vLLM on Zaratan behind `idealens --provider compatible`. It runs in thinking mode at the card's
  recommended settings: temperature 1.0, top_p 0.95, top_k 20. Never greedy: Gemini's production run is sampled
  (paper §I.5, "default temperature"), and a greedy extractor would have zero self-noise by construction and pass
  E0a vacuously.
- The format gate and the extractor both use the open model (`idealens run`'s own two steps), with the package's
  prompts and six exemplars unchanged.
- Classifier: the released `IdeaLens` (Nemotron) and `ProseLens` with the **published** global 1% cut. They are
  never recalibrated before the acceptance gate runs; recalibrating first would hide exactly the shift the gate
  exists to detect.
- Gemini: `gemini-3.7-flash`, the package defaults, capped at **$12** in total and used only for E0a. The
  project owner runs it with their own key.

**D8 (2026-11-30). Acceptance gate (A): end to end, before any E1–E3 result is computed.** Open extractor →
released IdeaLens → GEDE. The gate compares our fire rate with the paper's (`paper/results/gede.md`, IdeaLens ·
outline, global 1% cut) on four arms. The paper reports no intervals, so 95% Wilson intervals were computed from
its n and rate (k reconstructed by rounding).

| arm (GEDE `prompt_mode`) | paper | Wilson 95% | our n | margin |
|---|---|---|---|---|
| `human` | 0.1% (n 915) | 0.02–0.62 | all 915 | ±1.0 pt |
| `improve-human` + `rewrite-human` (human ideas, AI prose) | 1.6% (n 3,648) | 1.23–2.05 | 900 | ±2.0 pts |
| `task` + `task+resource` | 99.4% (n 1,870) | 98.95–99.67 | 600 | ±1.5 pts |
| `summary` + `task+summary` | 94.8% (n 3,550) | 94.01–95.47 | 900 | ±3.0 pts |

Pass: on **every** arm, the 95% Newcombe (hybrid Wilson) interval of (ours − paper) lies inside ±margin.
Subsamples are drawn uniformly within each arm with seed 20261130, stratified by generator.
The `dipper` and `rewrite_attack` arms are **excluded**: they are E1's outcome.
Why these arms: the `task` arm alone is at ceiling (ProseLens also scores 100%), so it cannot detect a shift between
the two halves of the pipeline. The human-ideas/AI-prose arm is where IdeaLens (1.6%) and ProseLens (61.5%) differ
most, so it is where an extractor shift would show. **Fail** on any arm → E1 runs on Gemini instead, on a
preregistered 400-pair subsample (≈ $45), and the failure is reported with its numbers.

**D9 (2026-11-30). New experiment E0: how reproducible is one verdict? It is reported first and every effect in
E1–E3 is measured against it.** Paper §I.5 reports that 52.5% of near-cut documents keep their verdict across five
Gemini extractions (pairwise agreement 76.6%; 94.0% on random draws). It says "Averaging several extractions would
likely reduce it; we do not test this." This is already in the paper's Limitations, so E0 is not presented as a
discovery. What it adds:
- **E0a, substitution by measurement.** 150 GEDE documents from the gate arms, stratified by logit distance of
  P(human) from the cut under the open pipeline, with the paper's bins (< −2, [−2, −0.5), [−0.5, +0.5),
  [+0.5, +2), > +2): 50 from the middle bin, 25 from each adjacent bin, 25 from each outer bin. Each document is
  extracted 4× by Gemini and 4× by the open model, and every outline is scored by IdeaLens. Three pairwise verdict
  agreements per bin: Gemini–Gemini (6 pairs per document), open–open (6), and Gemini–open (16). The cluster
  bootstrap resamples documents. **Substitution is justified** if, in the pooled near-cut bins ([−2, +2)), open–open
  agreement ≥ Gemini–Gemini − 5 pts and Gemini–open ≥ min(both selfs) − 5 pts, with the lower 95% bound of each
  difference above −5 pts. If not, E1 moves to Gemini, as in D8.
- **E0b, the untested mitigation.** On the same documents, verdict stability when the verdict uses the mean
  logit P(human) over k = 1, 2, 3, 4 extractions, for each extractor.
- **E0c, the deployed rate.** On the full gate sample, the fraction of documents in each distance bin times the
  E0a flip rate per bin. That estimates the chance that a randomly submitted GEDE-like document gets a different
  verdict on resubmission.
- In E1, outline movement and decision flips under each perturbation are reported **net of** the identity
  re-extraction arm (D3) and set against E0a's flip rate in the same distance bin.

**D11 (2026-11-30). Implementation details of D7–D9, fixed before any extraction.**
- *Seeds.* idealens sends the same seed (1865679507) with every request, and vLLM honours per-request seeds. Left
  alone, the open model's repetitions would be identical and E0a vacuous. Repetition r therefore sends seed
  1865679507 + r to **both** extractors; r = 0 is the production request. The seed does not change the prompt text
  (`idealens/prompts.py`).
- *Thinking split.* idealens asks for reasoning only on extraction (thinking HIGH, 64,000 output tokens). The format
  gate asks for none and allows 1,024 tokens. The open model mirrors this: thinking mode for extraction, non-thinking
  mode for the format gate, at the card's settings for each mode (`src/envelope/providers.py`).
- *Format.* Each extractor classifies each document once; its repetitions vary extraction only, as in paper §I.5.
- *Gate draw.* "Stratified by generator" is implemented as proportional allocation over (GEDE arm × generator) cells
  inside each gate arm, by largest remainder, seed 20261130 (`src/envelope/gate.py`).
- *Gate coverage.* An arm also fails if fewer than 98% of its sampled documents get a verdict, because otherwise
  extraction failures could silently decide the rates. The paper's lowest ratio of documents scored to documents
  held in GEDE's database is 1,818 / 1,832 = 99.2% (improve-human).
- *AAE.* GEDE's database leaves the 402 Argument Annotated Essays human texts empty. They are filled by GEDE's own
  rule from the corpus archive, downloaded by hand under its licence (`src/envelope/gede.py --aae`). Without
  them the human arm is 514, not 915, and the gate refuses to draw.

**D12 (2026-11-30). Gate sample frozen, before any extraction.** The GEDE export with AAE has 13,619 documents and
916 human essays (the paper scored 915). It was checked against GEDE's own job table: AAE essay 1 matches the text its
`rewrite-human` job was given. The gate sample has 3,316 documents (916 + 900 + 600 + 900). SHA-256:
`data/gede/gede.jsonl` 5d21777d00f0443e6a479add379636d5adb948f5a591037bb88de34b5d681ba8;
`data/gate/gate_sample.jsonl` 6a2ebd5aec428b393f985e31728f7fd3a591be45463f8cc3d6f9970544527bd0.
AAE licence (TU Darmstadt, v2.0): research use only, no redistribution, cite Stab & Gurevych 2016. Nothing
containing AAE text (data/, runs/) is ever committed.

**D10 (2026-11-30). Framing.** No summary may present extraction variance as unadvertised: it is in the
paper's Limitations. The honest line is that the paper names averaging as a likely fix and does not test it, and
E0b does.

**D13 (2026-12-02). Gate A passed. Gemini is dropped, so E0a's substitution test cannot run.** Written after gate A
and before any E0 or E1 document was selected, perturbed or extracted. Gate A (`runs/gate/gate_A.json`, open extractor
→ released IdeaLens, global 1% cut), ours vs paper: human 0/916 vs 1/915; human ideas, AI prose 9/899 (1.00%) vs
1.56%; task 597/600 (99.50%) vs 99.41%; summary 866/900 (96.22%) vs 94.87%. Every Newcombe interval is inside its
margin, and coverage is ≥ 99.9% (1 of 3,316 extractions returned an empty reply after repairs). The project budget is
$0, firmly, so D7's $12 Gemini subset is cancelled. Consequences:
- E0a cannot compare Gemini–Gemini, open–open and Gemini–open agreement on the same documents. E0a reports
  open–open agreement only, per distance bin, set beside the paper's published Gemini–Gemini numbers
  (`extraction_variance_out_of_domain.md`: 52.5% same verdict in all runs near the cut, 94.0% on random draws). Those
  numbers come from different documents (DetectRL-X, MELD, Saha) and five runs, not four, so the comparison is
  descriptive, not a test.
- The justification for running E1 on the open extractor is gate A alone: end-to-end equivalence of clean fire rates.
  That is weaker than D9's per-document agreement test, and the write-up says so.
- D8's Gemini fail branch is moot.

**D14 (2026-12-02). E0 implementation.**
- *Draw.* From the gate sample's 3,315 scored documents, by logit distance of the r0 P(human) from the published cut
  (0.13711697951409052): 25 below −2, 25 in [−2, −0.5), 50 in [−0.5, +0.5), 25 in [+0.5, +2), 25 above +2. Uniform
  within each bin, seed 20261130. A bin with fewer documents than its quota is taken whole, with no backfill from other
  bins, and the shortfall is reported.
- *Repetitions.* r0 is the gate extraction. r1–r3 are new (seed SEED + r) and reuse the gate's format, as in D11.
- *E0a per bin.* Same verdict in all four runs; pairwise agreement over the 6 pairs; mean per-document SD of P(AI).
- *E0b.* A verdict "from k extractions" fires when the mean of logit P(human) over those k runs is below the logit
  of the cut (strict, as idealens fires on P(human) < cut). Reported: (i) agreement between disjoint k-means, for k = 1 (6 pairs) and k = 2 (3 splits); (ii)
  agreement of every size-k subset's verdict with the four-run verdict, for k = 1, 2, 3. Item (ii) is 100% at k = 4 by
  construction and is reported only up to k = 3.
- *E0c.* (Fraction of the full gate sample in each bin) × (that bin's any-flip rate in E0a), summed. The same
  weighting is also applied to 1 − pairwise agreement, the chance that one resubmission gets a different verdict.
- *Intervals.* Percentile cluster bootstrap over documents: 10,000 resamples, seed 20261202. Bin weights in E0c are
  resampled too.

**D15 (2026-12-02). E1 implementation.**
- *Pairs.* GEDE's own DIPPER pairs. From the 841 questions that have a DIPPER-attacked `task` essay from **both**
  generators, 200 questions are drawn, proportional to corpus by largest remainder, seed 20261130. Each contributes one
  Llama-3.3-70B and one gpt-4o-mini original (uniform when a question has several), giving **400 pairs**, balanced by
  generator. The two originals on one question are each other's same-prompt, different-author reference (as in §I.3).
- *Arms.* All arms start from the same clean original and are extracted by the open pipeline.
  - `identity`: the clean document, extracted again (r1, seed SEED + 1) with the clean document's own format. This is
    the noise floor (D3). Every other arm is classified afresh, as a submitted document would be. Format agreement
    with the clean document is reported per arm.
  - `dipper`: GEDE's DIPPER essay of that original, as released.
  - `synonym`: the open model (non-thinking mode at the card's settings, except presence_penalty 0, because the
    task is to copy the text and a presence penalty punishes copying) is asked to replace about one word in six with
    an in-context synonym and change nothing else. The reply is accepted only if it has the same number of
    whitespace tokens as the original; every changed token keeps its punctuation, is alphabetic (hyphens allowed) and
    differs from the original in more than case; and 8–30% of tokens changed. Up to 4 attempts (seeds 20261202 + a).
    A document with no accepted reply is excluded from this arm, and the count is reported.
  - `reorder`: sentences (split after . ! ? before a capital, digit or opening quote) are grouped into consecutive
    blocks of 4, and each block of 2 or more sentences is permuted by a non-identity permutation, seed
    "20261202:<id>". GEDE's texts are whitespace-collapsed and have no section breaks, so blocks of 4 stand in for
    the preregistration's "sections".
  - `format`: the same sentences, grouped 4 per paragraph with blank lines between; straight quotes become curly; the
    whole text is lowercased.
- *Scoring.* IdeaLens on every outline; ProseLens on every document. Both use the published global 1% cuts.
- *Movement, against the clean r0 outline.* (a) Normalised role-sequence edit distance: Levenshtein over role names,
  divided by the longer length. (b) Items kept, as in paper §I.3, with the open substitution in D16. (c) Verdict flip
  vs the clean verdict. All are reported raw and **net of `identity`** (arm minus identity, paired by document).
- *Intervals.* Percentile cluster bootstrap with the question as cluster (both originals of a question move
  together): 10,000 resamples, seed 20261202.

**D16 (2026-12-02). Content preservation without a paid embedding, and the §5 rules made mechanical.**
- §I.3 uses OpenAI `text-embedding-3-large`, which costs money. Replaced by `Qwen/Qwen3-Embedding-0.6B` @
  `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (Apache-2.0): last-token pooling, no instruction, L2-normalised, cosine.
  Item embeddings use the item's content only; roles are measured separately by (a). tau is recomputed by the paper's
  own rule on our data: the 95th percentile of each clean item's best-match cosine against the other generator's
  clean outline on the same question. The document-cosine reference is the 95th percentile of clean–clean cosines
  across those pairs. Absolute values are **not** comparable to the paper's tau = 0.766.
- *Preservation (D4) passes* for a content-preserving arm when the lower 95% bound of (items kept, arm − identity)
  is above −0.05. The §5 table is applied only with arms that pass.
- *§5 rows, decided mechanically:* DIPPER **moves** the outline if the upper 95% bound of (items kept, dipper −
  identity) is below −0.05. It is **stable** if the whole interval lies inside ±0.05. Otherwise the result is
  indeterminate and reported as that. Row 1: DIPPER moves and every passing control is stable. Row 2: DIPPER moves
  and at least one content-preserving arm fails preservation. Row 3: DIPPER is stable and the lower bound of the net
  IdeaLens flip rate (dipper − identity) is above 0. Any other combination is reported as unmatched, with its numbers.

**D17 (2026-12-02). E1 draw frozen, before any E1 extraction.** 841 questions have both generators' DIPPER pairs;
200 drawn (BAWE 97 of 407, AAE 88 of 372, persuade 15 of 62), giving 400 pairs, 200 per generator. Reorder and
format arms built; no document has fewer than 2 sentences (9–19 per essay; 78% of sentences change position under
reorder). SHA-256: `data/e1/pairs.jsonl` b618af591667b2bfd1911299d6c68c7c662439d95d668d7112af9040e0808ab6;
`data/e1/clean.jsonl` 9ffb5fe22f09741a336935f398737a1153b2b33a5edef0a95b9f31038f362371;
`data/e1/dipper.jsonl` 219b6b645f636bbda32120c4f5d874358e48119f32b6d9ec0455931b8aa628f8;
`data/e1/C.jsonl` 8fb198cb1b33482bb98f24a627e8c4a2fa703769aa0534ca8d79b68a6d56dac7.
The synonym arm is generated on the GPU and its hash is recorded when it exists.

**D18 (2026-12-02). E0 draw, as D14's rule produced it.** Of the 3,315 scored gate documents, 1,211 are below −2,
240 in [−2, −0.5), **38** in [−0.5, +0.5), 49 in [+0.5, +2) and 1,777 above +2. The middle bin is short of its 50 and
was taken whole with no backfill, as D14 requires: E0 has **138** documents (25 + 25 + 38 + 25 + 25). The thin middle
is itself a result for E0c: only 1.1% of gate documents sit within ±0.5 logits of the cut. Extraction jobs submitted:
E0 24397181; E1 clean 24397182, B (dipper + synonym) 24397183, C (reorder + format) 24397184.

**D19 (2026-12-02). The synonym arm's v1 generation failed; replaced by v2 before any synonym outline was scored.**
v1 (D15) asked the model to rewrite the whole text with about one word in six replaced. It mostly copied the text:
of 400 documents, 2 were accepted after 4 attempts each. Nearly every rejection was a changed share between 0% and 5%,
far below the 8% floor (49 attempts changed the token count, 10 swapped a non-word, 3 changed punctuation). The swaps
it did make were sound ("pivotal" → "vital", "subsequent" → "following"). The v1 output is kept as
`data/e1/synonym_v1.jsonl`. Its 2 documents were extracted inside job B (24397183) and are **ignored** downstream.
v2 moves the choice of words from the model to the code:
- *Eligible words:* lowercase, alphabetic, 4+ letters, not in a fixed list of function words. Capitalised words
  (names, sentence starts) are never touched.
- *Marking:* 35% of eligible words, seeded by "20261202:syn:<id>:<attempt>". That marks 13–22% of all words per essay
  (median 18%).
- *Model's role:* it sees the text with `[[n:word]]` markers and returns JSON mapping each number to one lowercase
  single-word synonym that fits the context and grammar, or the word itself if none fits. The code substitutes every
  answer that is one lowercase word and differs from the original. Markers never reach the extracted text.
- *Acceptance:* unchanged (D15): same token count, punctuation kept, 8–30% changed, up to 4 attempts.
- *Settings:* the same non-thinking settings with presence_penalty 0.
It runs as its own extraction job, S, on `data/e1/S.jsonl`. Nothing else in E1 changes.

**D20 (2026-12-02). E2 implementation, before any E2 extraction.**
- *Documents.* All 100 TwiceTold stories (50 human rewrites, 50 model originals) @ `4136243d`, text as released.
  Stratum from the frozen genre rule (D5): S 22, N 16, A 12 of each kind. `data/e2/twicetold.jsonl` SHA-256
  275a593eca96bc288c553fbbb16d8375f05e393a8f9362f137966b977885900e.
- *Pipeline.* Open extractor, one format classification per story, 4 extractions (r0–r3, seeds SEED + r), IdeaLens on
  each outline. ProseLens on each story. Both at the published global 1% cut.
- *Per stratum, on rewrites (primary, S vs N; A alone).*
  - IdeaLens detection at r0, and from the mean logit over the 4 extractions.
  - Extractor stability: same verdict in all 4, mean pairwise agreement, and mean per-story SD of P(AI).
  - Mean P(AI), and the ProseLens rate.
  - Intervals: Wilson for the proportions. No test is run (§4, n = 50).
- *The paper's "12 of 16 errors".* Our r0 misses on S, as a share of all r0 misses, set against S's share of rewrites.
  This is repeated with A moved into S, then into N (D5).
- *The paper's per-story scores* (`idealens_p_ai`, shipped with the data) are used only for a descriptive agreement
  rate between our r0 verdict and theirs. They feed no other quantity.

**D21 (2026-12-02). E3, specified before any source was drawn or any essay generated.** §4 says to sweep the
mixture "continuously rather than at the paper's discrete IdeaShift levels" but does not say how a mixed document is
built. Chosen construction: **a continuous IdeaShift.** In IdeaShift a model rewrites a human source while being
handed more and more of it (level 0: type and topic; level 5: the whole outline); prose is always the model's. Here:
- *Sources.* 150 GEDE human essays (all are in the gate sample, so each has a gate outline). Eligible: an outline of
  at least 6 items. Drawn proportional to corpus by largest remainder, seed 20261130. Each essay's assignment comes
  from GEDE's database; the 402 AAE assignments are empty there and are filled by GEDE's own
  `add_aae_to_database.py` rule from AAE's `prompts.csv` (`data/e3/human_meta.jsonl`, SHA-256
  57c85160bb0b1303a76b492261de9358c7b65dcef9f441f59056a6a7dd65c3a6).
- *Levels.* f ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}. The model is handed round(f · n) of the source's n outline items, in
  source order. Subsets are nested across levels: one random order per source, seeded "20261130:e3:<id>".
- *Generation.* The open model in non-thinking mode at the card's settings, seed 20261202 + attempt, one prompt
  template (`envelope.e3.prompt`). It gets the assignment, a target length equal to the source's word count, and the
  handed items.
  - At f = 0: "use your own ideas, about n points".
  - At 0 < f < 1: make these points, and add about n − k of your own.
  - At f = 1: make these points and no others.
  - An output shorter than half the source's length is retried, up to 3 times, then excluded. Whitespace is
    collapsed, as GEDE's texts are.
- *Pipeline.* Each output goes through the open pipeline (format classified afresh, one extraction), IdeaLens on the
  outline, ProseLens on the text. The 150 sources are scored too: IdeaLens from the gate, ProseLens new. They are the
  human-ideas, human-prose anchor.
- *The x-axis is measured, not assumed.* h = the share of an output's outline items whose best match among the
  source's items reaches tau. Embedder and tau are E1's (D16), because the same domain is a same-prompt reference.
  Also reported: recall of the source's items, and recall of the handed items only (did the model realise what it
  was given?).
- *Analysis.*
  - Fire rates by level f (Wilson).
  - A logistic fit of each detector's fire probability on h.
  - Accuracy curves against an idea-provenance label: human ideas when h ≥ 0.5 (primary); 1/3 and 2/3 as
    sensitivity analyses.
  - The crossover h: the first sign change of (IdeaLens − ProseLens) accuracy, with differences under 0.01 counted
    as ties.
  - IdeaLens's switch point h50, where its fitted fire probability is 0.5.
  - Intervals: percentile bootstrap over sources (all 6 levels of a source move together), 2,000 resamples, seed
    20261202.
- *Caveat, written before data.* Prose is model-written at every level, so ProseLens is expected to fire on nearly
  every output. Its accuracy is then ≈ 1 below the label boundary and ≈ 0 above it, so any crossover will sit near
  the boundary by construction. The informative E3 numbers are therefore:
  - IdeaLens's switch point h50 and its interval, against the boundary;
  - IdeaLens's accuracy on each side of the boundary;
  - how far measured h falls short of nominal f.
  The §5 E3 table is applied to the crossover as written, with this caveat printed beside it.

**D22 (2026-12-03). Run record: synonym v2, E1 coverage and the E3 draw. Written before any E1, E2 or E3 score
was read.**
- *Synonym v2* (job 24397781): 400 of 400 documents accepted, 0 excluded. The mean share of words swapped is 0.161,
  and the model gave a new word for 89% of marked words.
- *E1 extraction:* jobs 24397182, 24397183, 24397184 and 24397781. Failures after repairs: clean 1/400, identity
  0, dipper 1, synonym 0, reorder 0, format 1/400.
- *E3 draw:* 882 of 916 human essays have at least 6 outline items (BAWE 415, AAE 395, persuade 72). Drawn: BAWE 71,
  AAE 67, persuade 12, giving 150 sources and 900 generation tasks.
- *Jobs:* E2 24403924 (an accidental duplicate submission was cancelled before it started); E3 24403926. Scoring of
  E0 and E1 and the E1 embedding job (24403899) ran in parallel.

**D23 (2026-12-03). Post hoc, written AFTER the E2 and E3 results were read. Nothing below changes a preregistered
number; every item is labelled exploratory wherever it is reported.**
- *E3 run record:* extraction job 24403926 (900/900, 0 failed); embedding job 24405758; scoring of E2 and E3 in one
  IdeaLens and one ProseLens allocation (4,114 and 3,150 records in total; records scored earlier were skipped).
- *E3, exploratory:* measured h at f = 1.0 averages 0.491, close to E1's identity ceiling (0.531: the share of items
  an unchanged document keeps on re-extraction). Reported as extra readings, beside the preregistered ones:
  - fire rates against nominal f;
  - IdeaLens's h50 rescaled by that ceiling (h / 0.531);
  - recall of the handed items at each level.
- *E2, exploratory:* IdeaLens r0 flags 32% of TwiceTold rewrites against the paper's 68%, while originals match
  (96% vs 96%). A diagnostic is added to locate the gap. It cross-tabulates our per-story verdicts against the
  paper's, compares the paper's P(AI) on the stories where we disagree, and breaks down the format our pipeline
  assigned. This diagnostic is descriptive only. It does not replace the preregistered E2 result.
- *E2, added after the diagnostic was read:* the paper's own published per-story IdeaLens scores, split by our
  frozen strata at the same cut. These involve no extraction on our side. Rewrites flagged: S 15/22 (68%),
  N 13/16 (81%), A 6/12 (50%). Of the paper's 16 misses, 7 are S, 6 are A and 3 are N.
