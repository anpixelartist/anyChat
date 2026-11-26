# Stage 7: Critic Review

*   **Target:** `docs/designs/local-rag-system.md`, FeatureRange lines 1–283
*   **Context given to reviewers:** `ROADMAP.md`
*   **Reviewers:** `egm-design` (feature-spec-standard), `egm-structural` (feature-spec-standard), `egm-style`
*   **Mode:** uninterrupted, single pass
*   **Date:** 2026-11-26

**Combined verdict: does not pass yet.** Both the design and structural reviewers block on the missing Risks & Mitigations section. Totals: design 1 Blocker / 12 Major / 8 Nit; structural 1 Blocker / 5 Major / 7 Nit; style 0 Blocker / 10 Major / 17 Nit.

**Notes from the coordinator:**

*   **Disputed:** structural finding S2 and style finding Y27 object to the "Rejected by author:" wording. The EGM template requires that wording for author decisions; its rule only forbids crediting a *maintainer* without a link. Those parts are recorded but not counted as defects.
*   **Already covered in the implementation section:** design finding D-M5's point about embedding prefixes is already handled at L294 and L443. The reviewer only saw lines 1–283. The real defect is that the feature section's interface (L119) doesn't show it.

--------------------------------------------------------------------------------

## Part A: Design Critic

**Verdict: does not pass yet.** The evaluation approach is strong: quote-based evidence, closed-book filtering, paired bootstrap, grader validation. The failures are the missing risks section, claims that later phases plug in unchanged, serving assumptions, and cache identity.

### D-B1. Blocker: No Risks & Mitigations section

The standard requires failure modes, security implications, scalability limits and mitigations to be stated. These risks are missing entirely:

*   **Prompt injection from PDFs.** arXiv PDFs are untrusted, and their text goes straight into the answer and grader prompts. The roadmap only handles this in Phase 9.
*   **Grader self-preference.** Qwen-family models generate, filter and grade.
*   **Free tiers disappearing.**
*   **Thermal throttling** stretching overnight jobs.
*   **Differences between Ollama and vLLM.**
*   **arXiv paper revisions.**

Fix: add the section, with likelihood, impact, mitigation and owning phase for each, and a poisoned-PDF test fixture early on.

### D-M1. Major: Multi-hop generation contradicts the anti-chunk-bias rule

L143 says "pairs of chunks". Use pairs of random passages, and update ROADMAP L115.

### D-M2. Major: Evidence matching biases results against small chunks; cases undefined

*   Quotes that cross a chunk boundary miss at small sizes.
*   The behaviour of recall, MRR and nDCG is undefined for questions with several evidence quotes.
*   Unanswerable questions in retrieval metrics are undefined.
*   Quotes that stop matching after a parser change are undefined.

Fix: measure coverage by the union of the top-k chunks, define how multiple quotes combine, exclude unanswerable questions, store a character-offset anchor, and re-validate quotes when the parser version changes.

### D-M3. Major: "Retrieval metrics need no model" is wrong, and retrieval evaluation depends on answer generation

*   Dense retrieval needs the embedder.
*   `rag eval retrieval` reads `answers.jsonl`, so every retrieval experiment pays for a full 4B answer run.
*   A Phase 9 CI gate can't run without an embedding server.

Fix: a standalone retrieve-and-score command, cached question embeddings, and either a CPU embedder or committed embeddings for CI.

### D-M4. Major: One `LLM_BASE_URL` doesn't work with vLLM

vLLM serves one model per server, and embedders run as a separate server; model names also differ. Fix: a base URL and model setting per role (answer, judge, embed) defaulting to a shared value; document how names map; restate G4.

### D-M5. Major: Unchecked assumptions about Ollama

*   **Context length.** Ollama's default context can silently cut off long prompts. Set `num_ctx` per role, log it, and fail on truncation.
*   **Embedding prefixes.** The feature-section interface `embed(texts)` can't distinguish queries from documents. This is already handled in the implementation section; the architecture section needs to match it.
*   **Model swapping.** The one-model limit forces a swap on every question. Batch-embed the questions, or let the small embedder stay loaded.

### D-M6. Major: Cache identity is incomplete

Cache keys leave out prompt-file contents, model digests, parser/chunker code versions, the grader and the test-set version. Fix: per-stage keys from config, prompt hash, model digest and code version; key judge outputs by (run, grader digest, judge-prompt hash, test-set hash).

### D-M7. Major: Sample sizes are too small for the promised comparisons

*   About 40 questions per type gives about ±15 points at 95% confidence.
*   50 labels at 80% agreement gives about ±11 points.
*   Raw agreement is gamed by class imbalance.

Fix: define 200 as surviving questions with per-type minimums; add a power estimate; gate on kappa or a lower confidence bound; label with balanced classes; move toward 100 labels.

### D-M8. Major: Order and circularity among question generation, the closed-book filter and the grader

*   The filter uses a grader that hasn't been validated yet.
*   The "strongest model" may not be the chosen grader.
*   Filtering on a single sample is noisy.
*   Qwen-family self-preference carries into Phase 6 distillation.

Fix: validate the grader on a pilot set first; use fixed sampling or majority votes; prefer a grader from a different model family; fix temperature and seed for grader calls.

### D-M9. Major: Pinned papers can still change

Fix: store versioned arXiv ids and PDF SHA-256 hashes in the lock file, download the pinned version, and verify the hash.

### D-M10. Major: "Later phases plug in unchanged" isn't backed up

*   `answer()` is synchronous, single-turn and non-streaming. Phase 9 needs async and SSE streaming; Phase 7 needs memory and interrupts.
*   `retrieve` has no metadata filters.
*   The index has no `delete` or `upsert`.

Fix: add cheap extension points now, or say which phases will break the interface and confirm the eval harness depends only on a stable subset.

### D-M11. Major: Roadmap phases contradict the non-goals and the frozen corpus

*   Phase 7 web search conflicts with Non-Goal L61.
*   Phase 9 uploads conflict with the frozen eval corpus.

Fix: make web search a separate mode that is never scored, and put uploads in a separate collection.

### D-M12. Major: No time budget for experiments

Grading is about 600 calls of the 8–9B model per run, roughly 2–3 hours. Fix: measure tokens per second in Phase 0, estimate time per eval, screen Phase 3 candidates on retrieval metrics alone, and give only finalists a full grader run.

### Nits

*   **D-N1.** Lead each rejection rationale with the technical reason; B and C mostly restate preference.
*   **D-N2.** Alternative I is a different project, not a design alternative.
*   **D-N3.** Missing alternatives: another model server (llama.cpp or LM Studio), chunk-id vs quote evidence, Ragas vs hand-written graders, plain files vs MLflow.
*   **D-N4.** Batch-resume edge cases: the skip key, a half-written last JSONL line, give-up rules.
*   **D-N5.** Citation pages: PDF index or printed page number? Chunks that span two pages? arXiv ids with dots or version suffixes?
*   **D-N6.** The 10 GB memory limit should include the KV cache and MLflow, with a measurement.
*   **D-N7.** CI downloads the embedder's tokenizer from Hugging Face; cache it or vendor it.
*   **D-N8.** Name the similarity method and model used for corpus selection.

--------------------------------------------------------------------------------

## Part B: Structural

**Verdict: does not conform to the standard** (S1 blocks). Headings are well formed, with no skipped levels. Problem, Goals/Non-Goals, Architecture and Alternatives are present; Risks & Mitigations is missing.

*   **S1. Blocker: No Risks & Mitigations section.** Risk content is scattered (L31–35, L59, L68, L223, L279). PDF prompt injection, parser failures, arXiv and Ollama outages, the closed-book filter shrinking the set below 200, lock-file drift and an unreliable evidence threshold are not addressed. (Same as D-B1.)
*   **S2. Major (disputed, see note above):** "Rejected by author" with no links; some rationales (A, C, I) rest on preference.
*   **S3. Major: Alternative I is a different project.** Move it to background or remove it.
*   **S4. Major: Layout tree missing files.** The layout leaves out `corpus/papers.lock.jsonl`, `corpus/topic.txt` and the `corpus/` folder. The move from the roadmap's `scripts/download_corpus.py` to `src/rag/corpus/download.py` isn't noted.
*   **S5. Major: NFRs placed like an appendix and repeating other sections.** They sit after Alternatives between horizontal rules, have no IDs, and restate G5 / principle 5 / "Running on the Mac" / Tracking. Move them near Goals or cross-reference the originals.
*   **S6. Major: L143 contradiction.** Chunks vs passages. (Same as D-M1.)
*   **S7. Nit.** L68's cross-reference doesn't match the real heading and isn't a link.
*   **S8. Nit.** Rename "The Problem" → "Problem Statement" and "Technical Plan (Architecture)" → "Proposed Architecture".
*   **S9. Nit.** Goals uses bold pseudo-headings; use H3s.
*   **S10. Nit.** Move Open Questions to the end of the spec.
*   **S11. Nit.** Horizontal rules are used inconsistently.
*   **S12. Nit.** Alternative G's "because of cost." differs from the colon form used elsewhere.
*   **S13. Nit.** Add one sentence naming the end user and the problem the system solves for them.

--------------------------------------------------------------------------------

## Part C: Style

**Summary: 0 Blocker, 10 Major, 17 Nit.** The prose is mostly plain. The problems are absolute claims that later sections contradict, untestable goals, inconsistent terms, and one off-topic alternative.

### Major

*   **Y1 (L23–29).** The problem is stated as a personal aim and can't be measured. Items 2 and 3 aren't "ways of learning". Restate it as an engineering problem.
*   **Y2 (L75).** "Without touching the code around them" is contradicted by L176 (query-transform step) and L177 (Phase 4 outside the interfaces). Narrow the claim.
*   **Y3 (L77).** "Never imported" is contradicted by L178 (in-process sentence-transformers). Limit the principle to the answer and grader models.
*   **Y4 (L143).** Chunks vs passages. (Same as D-M1.)
*   **Y5 (L53, L68, L145–149, L157).** "Grader" vs "judge" used inconsistently; unclear whether the closed-book model is the grader.
*   **Y6 (L53, L68, L149).** The 80% target applies to the grader as a whole in one place and per criterion in another; kappa is reported but not a gate; "error rate" vs "agreement".
*   **Y7 (L45).** "Leaves the Mac responsive" can't be tested; state a mechanism or a bound.
*   **Y8 (L277).** "Under about 10 GB" isn't testable; give a hard ceiling.
*   **Y9 (L69 vs ROADMAP L88).** The Python 3.12 check for PyTorch and MLX is "in Phase 0", but those packages are installed in Phase 4.
*   **Y10 (L267–271).** Alternative I: move it or drop it.

### Nits

*   **Y11 (L13).** "11 phases" lists 10 items.
*   **Y12 (L25, L27, L228, L257).** Unsupported generalisations about interviewers, projects and job postings.
*   **Y13 (L31).** Drop "that a typical tutorial ignores".
*   **Y14 (L33).** Say "any grader score", since retrieval scores need no grader.
*   **Y15 (L35).** "Clearly faster" has no criterion; name the cases.
*   **Y16 (L52).** "Can't game" should be "requires retrieval"; the sentence is long; before or after filtering?
*   **Y17 (L53).** "A grader you can trust" → "A validated grader".
*   **Y18 (L59).** "Real" is filler.
*   **Y19 (L17, L64).** Duplicate statements that later plans wait for Phase 2.
*   **Y20 (L11 vs L113).** "About 150" vs "150".
*   **Y21 (L113).** Categories, dates and the similarity method aren't named.
*   **Y22 (L122, L168, L240).** "Fast" isn't quantified.
*   **Y23 (L141).** "Constantly" → "each Phase 3 chunking experiment".
*   **Y24 (L143).** "Every … worse than it is" overstates.
*   **Y25 (L147).** The narrow-prompt reliability claim is presented as fact; frame it as the assumption G10 checks.
*   **Y26 (L170).** "Anything that only works on a Mac fails" → "any tested code path".
*   **Y27 (L221–223, L235, L258, L264).** Overclaims and unsourced cost figures; "where they add value". (The point about "Rejected by author" repetition is disputed; see the note above.)
*   **Y28 (L279).** Commit `eval/` because it can't be regenerated, not because it's "most valuable".
