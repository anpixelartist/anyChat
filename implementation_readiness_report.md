# Stage 9: Implementation Readiness Test

*   **Target:** `docs/designs/local-rag-system.md`, DetailedRange lines 284–594
*   **Context given to reviewers:** `ROADMAP.md`
*   **Reviewers:** `egm-implementation-readiness` and `egm-codebase-details` (implementation-readiness-standard), `egm-style`
*   **Mode:** uninterrupted, single pass
*   **Date:** 2026-11-26

**Combined verdict: NOT READY.** The plan's structure is sound (file by file, fixed parameters, verification plan), but the Zero-Decision Rule fails. The Phase 2 order is circular, several schemas, cache keys and interfaces are left to the implementer, and the claim at L286 ("without further design choices") doesn't hold. Totals: readiness 1 Blocker / 15 Major / 9 Nit; codebase details 1 Blocker / 15 Major / 12 Nit; style 0 Blocker / 11 Major / 21 Nit.

--------------------------------------------------------------------------------

## Part A: Implementation Readiness (IR)

### IR-B1. Blocker: The Phase 2 judge workflow is circular, and the question-generation model is never named

*   **The loop:** the closed-book filter (2.7) needs the judge. The judge is chosen (2.9) from human labels (2.10). The labels are on baseline answers, which only cover scoreable questions, which need the closed-book result.
*   **No setting for question generation:** 2.5 uses "the 8–9B model", but there's no setting for it, and `JUDGE_MODEL` stays empty until 2.9.
*   **Null not handled:** 2.2 doesn't say whether `closed_book_correct: null` counts as scoreable.
*   **Grades collide:** candidate judges would collide in `grades.jsonl`, and the second candidate silently reuses the first's grades.
*   **Fix:** state the exact order with a fixed provisional model; put the judge model and judge prompt version in the grades path; add a `--judge-model` override.

### Major

*   **IR-M1. The file list is incomplete.** It's missing the sub-package `__init__.py` files, `eval/questions.jsonl`, `tests/fixtures/questions.jsonl`, the owner of `chunk_store`, a module and on-disk paths for building the indexes (`rag index`), and an owner for `rag ingest`.
*   **IR-M2. Phase 0 can't reach its checkpoint.** `rag ask` needs Phase 1 code, and `select_papers` needs the embedding prefix logic, which is created in 1.3. Fix: add a `rag chat` smoke command, and have `download.py` add the prefixes itself.
*   **IR-M3. Paper selection has undecided edge cases.** The 40-page filter needs the PDF downloaded first, so a download-and-backfill loop is needed. Categories aren't named, the versioned URL isn't specified, and it's unclear whether the published or submitted date is filtered.
*   **IR-M4. The tokenizer isn't specified.** No repo id is given, and `ChunkerConfig` has no tokenizer field. Chunk text must be sliced from the original text using character offsets, because a lowercasing WordPiece decode would mangle it. The offset unit isn't stated, and a `tokenizer.json` should be vendored for CI.
*   **IR-M5. Config schema and precedence are undefined.** `kind` values and the baseline YAML aren't given. `GeneratorConfig.model` and `ANSWER_MODEL` can disagree; if the environment wins, the hash doesn't change and stale answers are reused. Set k = 20 for retrieval and top_n = 5 for generation.
*   **IR-M6. Embedder interface and model swapping.** The interface is inconsistent, and `FakeEmbedder`'s interface isn't stated. With `MAX_LOADED_MODELS=1` the answer model reloads on every question. Embed all queries in one batch.
*   **IR-M7. Qwen thinking output isn't handled.** Qwen's `<think>` blocks break citation, refusal and verdict parsing and the 200-word limit. The Modelfile's conditional template is left open, and its user-specific path contradicts "nothing machine-specific".
*   **IR-M8. Batch runner format is missing.** Give the line schema, a "last line per key wins" rule, `max_tokens` and the backoff values.
*   **IR-M9. CLI signatures and owners are unspecified.** No arguments or options are defined for any command. No command is named as the one that builds the per-type score card or calls `log_eval_run`. The score card's format isn't defined, "greyed out" needs a library, and `ragas_check` has no CLI entry.
*   **IR-M10. Schemas aren't concrete.**
    *   `HumanLabel` has no listed fields; it must be keyed by qid and config hash.
    *   The question schema has no source-passage field, and there's no qid scheme.
    *   Paths for sampled passages and staged questions aren't given.
    *   "Similar abstracts" has no similarity rule.
    *   The 60-label sample has no seed or split.
*   **IR-M11. Grading rules are undecided.**
    *   No numeric value for `partially`.
    *   Unclear whether `partially` counts as answered closed-book.
    *   No verdict regex.
    *   Unclear how `unparsed` is treated.
    *   Faithfulness and correctness aren't defined for refusals and unanswerable questions.
    *   Citation accuracy isn't defined for no citations or citations to unretrieved passages.
    *   Kappa variant and bootstrap method aren't stated.
*   **IR-M12. Retrieval metrics and matching are ambiguous.**
    *   The "normalised token recall" tokenizer isn't named.
    *   MRR and nDCG aren't defined for multi-evidence questions.
    *   Overlapping chunks double-count hits.
    *   Long or boundary-crossing quotes can't pass the threshold; cap quote length.
*   **IR-M13. Ragas is underspecified.** No LLM or embeddings wrappers for Ollama, no version pin, no thresholds for continuous scores, and the dependency tree is heavy; make it optional.
*   **IR-M14. Tests and coverage gaps.**
    *   `pytest-cov` is missing, and CI doesn't enforce the threshold.
    *   No tests for download, the LLM client, the embedding cache, the generator, passages, write, closed-book, validate-judge, tracking, compare, or parse heading detection.
    *   The interactive tools make the 80% coverage target unrealistic.
*   **IR-M15. Step 2.17 claims ROADMAP is updated, but it still contradicts the design** (L89, L115, L96). List the edits.

### Nits

*   **IR-N1.** README links to `design_draft.md`.
*   **IR-N2.** Required vs defaulted settings aren't stated; an empty `JUDGE_MODEL` breaks Phases 0–1 if it's required.
*   **IR-N3.** Name the pre-commit hooks.
*   **IR-N4.** Parser details:
    *   footers with page numbers: normalise digits first;
    *   two-column extraction order;
    *   `documents.jsonl` has no parser version.
*   **IR-N5.** Citations:
    *   `paper_id` version suffix;
    *   1-based PDF page index vs printed page;
    *   multi-citation brackets.
*   **IR-N6.** MLflow run names and per-type metric names.
*   **IR-N7.** No fallback if a question type ends up under its target.
*   **IR-N8.** `rag ask` output format.
*   **IR-N9.** What `DATA_DIR`/`RUNS_DIR` resolve against.

--------------------------------------------------------------------------------

## Part B: Codebase Details (CD): technical accuracy

Verified as accurate: nomic prefixes; Ollama `/v1` with a dummy key; Ollama environment variables; `ollama create` copying weights; `ollama ps`; AirPlay on port 5000; MLflow SQLite backend; arXiv endpoint, rate limit and Atom feed; uv lock/sync/.python-version; Typer console script; `caffeinate`/`taskpolicy` syntax; PyMuPDF font sizes and PDF generation. Hand-written BM25, NumPy search, metrics and bootstrap are deliberate learning choices, not duplication.

### CD-B1. Blocker: Step 2.17's "already applied" is false

ROADMAP still says:

*   L89: `scripts/download_corpus.py`
*   L115: generate "from specific chunks"
*   L30: "Largest Qwen" as judge, while 2.9 requires a non-Qwen candidate
*   L70: "don't duplicate GGUFs", while `ollama create` copies the file (about 2.5–3 GB more)

### Major

*   **CD-M1. `MAX_LOADED_MODELS=1` reloads models every question** (high confidence). The embedder counts toward the limit. Fix: use 2, or batch-embed. The L593 memory check also misreads this.
*   **CD-M2. Judge prompts can be silently cut off** (high confidence on the mechanism). The OpenAI-compatible endpoint can't set `num_ctx`; pulled judge models run at Ollama's default (2048–4096), and the faithfulness prompt is about 2,600+ tokens. Fix: set `OLLAMA_CONTEXT_LENGTH` or per-judge Modelfiles.
*   **CD-M3. Qwen3.5 thinking mode is unhandled** (medium-high confidence). It corrupts parsing, can use up `max_tokens`, and temperature 0 is discouraged in thinking mode. Fix: specify how thinking is turned off or stripped, and which component owns it.
*   **CD-M4. Importing the GGUF is unconfirmed** (low-medium confidence). Qwen3.5 is a new hybrid-attention, multimodal architecture. Give a minimum Ollama version and an `ollama pull qwen3.5:4b` fallback.
*   **CD-M5. Closed-book and judge-selection loop.** Same as IR-B1; also the `null` case.
*   **CD-M6. Tokenizer details.** The tokenizer is `nomic-ai/nomic-embed-text-v1.5` (medium-high confidence). Slice text by `Encoding.offsets`, call `no_truncation()`, and vendor `tokenizer.json` for offline CI.
*   **CD-M7. The 2,000-candidate cap depends on an unspecified sort.** The page filter only works after download, so it needs download, filter and refill. "Withdrawn" has no API flag.
*   **CD-M8. PDF downloads aren't pinned to a version.** Fetch `arxiv.org/pdf/<id>v<N>`.
*   **CD-M9. MRR and nDCG are undefined for multi-evidence questions.**
*   **CD-M10. The BM25 IDF variant and stop-word source are unspecified.**
*   **CD-M11. Ragas API churn across 0.1–0.4.** No wrapper given; `AnswerCorrectness` needs embeddings; continuous scores need cut-offs; small models produce NaN.
*   **CD-M12. Kappa is undefined for 3-class correctness** (weighted or unweighted?) **and for continuous citation accuracy.** `validate_judge` is untested.
*   **CD-M13. `taskpolicy -b` throttles the client, not the Ollama server** (high confidence). The CPU-heavy `ingest`/`index` steps aren't wrapped.
*   **CD-M14. `pytest-cov` isn't a dependency** (high confidence).
*   **CD-M15. Heavy dependencies.** `ragas` should be an optional group; use `mlflow-skinny` for the client; the e2e test needs a temporary MLflow store.

### Nits

*   **CD-N1.** The OpenAI SDK has built-in retries and timeouts; use them.
*   **CD-N2.** PyMuPDF has `TEXT_DEHYPHENATE` and `find_tables()` (hand-writing is fine for learning, but say so).
*   **CD-N3.** The `arxiv` package already does paging, delays and retries. Use https. The end date 2026-11-30 is after today.
*   **CD-N4.** Standard pre-commit hooks cover the size limit and blocking `.env`.
*   **CD-N5.** Add `mlartifacts/` to `.gitignore`.
*   **CD-N6.** MLflow already records the git commit.
*   **CD-N7.** `launchctl setenv` is lost on reboot; choose Ollama cask vs formula.
*   **CD-N8.** `caffeinate -i` doesn't prevent sleep with the lid closed.
*   **CD-N9.** `argpartition` needs a follow-up sort and fails when k ≥ number of rows.
*   **CD-N10.** Use `hashlib`, not `hash()`; sort keys in the config JSON.
*   **CD-N11.** The committed Modelfile has a machine-specific path; the README link is wrong.
*   **CD-N12.** Small gaps:
    *   Embedder interface mismatch;
    *   Phase 0 `rag ask`;
    *   `uv run ruff` in CI;
    *   build backend and `requires-python = ">=3.12,<3.13"`;
    *   bootstrap method.

--------------------------------------------------------------------------------

## Part C: Style (Y9)

### Major

*   **Y9-1.** L286's "build order" and "no further design choices" are contradicted by 2.7/2.9/2.10, L356 and L542.
*   **Y9-2.** "Judge" vs "grader" is undefined; define judge = model, grader = per-criterion prompt.
*   **Y9-3.** "Passage" means both retrieved chunks and the 2.3 sampled windows; keep "passage" for the sampled windows only.
*   **Y9-4.** "The 8–9B model" (L516) is undefined.
*   **Y9-5.** "Scoreable" is ambiguous; define it as `reviewed` AND (unanswerable OR `closed_book_correct == false`).
*   **Y9-6.** "Standard BM25" is imprecise.
*   **Y9-7.** The evidence-threshold check has no pass criterion or action on failure, and L299 uses the past tense.
*   **Y9-8.** How kappa is combined across three criteria isn't stated.
*   **Y9-9.** The 2.17 "Already applied" note is inaccurate.
*   **Y9-10.** The Phase 0 done check uses a Phase 1 command.
*   **Y9-11.** The README link is wrong.

### Nits (Y9-12 to Y9-32)

*   Temperature 0 isn't fully deterministic; add a seed.
*   Cite the nomic model card for the prefix claim.
*   Name PyTorch/MLX at L316.
*   L351: "exact", "the notes", no pass criterion for the template check.
*   "Clear error" → "fails with the variable's name".
*   Define "Ctrl-C stops cleanly".
*   "Everything" → "every command's logic".
*   Put categories, dates and keywords in the Fixed parameters table.
*   Write the chunk step in terms of `size − overlap`.
*   "Top 5" vs "top-n" vs `top_n`.
*   "Fixed chunking" clashes with "Fixed parameters".
*   Drop "really"/"truly".
*   Renumber 2.3b.
*   State the assumed ~50% rejection rate.
*   Define "greyed out".
*   Define "no clear difference"; drop the repeated sentence.
*   Vague test specs at L572.
*   A selection rule for "instructive failures".
*   "Corrupt every later result" → "distort every reported metric".
*   Define "full score card" (per-type intervals).
*   Contractions are informal for a spec (optional).
