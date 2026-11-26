# Consolidated Review: Local Research-Paper RAG System

*   **Target:** `docs/designs/local-rag-system.md` (Status: Proposed)
*   **Mode:** consolidated, uninterrupted (Stages 5 → 6 → 7 → 8 → 9)
*   **Context given to reviewers:** `ROADMAP.md`
*   **Date:** 2026-11-26
*   **Stage reports:** [zoom_out_report.md](zoom_out_report.md) · [comprehension_report.md](comprehension_report.md) · [critic_report.md](critic_report.md) · [intermediate_zoom_out_report.md](intermediate_zoom_out_report.md) · [implementation_readiness_report.md](implementation_readiness_report.md)
*   **Failed reviewers:** none (12 reviewers ran)

## Verdict

**Not ready to build yet; the architecture is sound.** No reviewer challenged the core design: small interfaces, config hashing, quote-based evidence, closed-book filtering, grader validation, bootstrap intervals, and one large model at a time. The problems are in the details:

*   The Phase 2 steps depend on each other in a circle, so the plan can't be followed as written.
*   There is no Risks & Mitigations section.
*   Three facts about Ollama and Qwen would silently corrupt results: thinking output, context truncation, and model swapping.
*   Model names are set in two places, which lets stale results be reused.

Most fixes are one to three sentences each. Stage 8 warned that adopting every proposed fix as written would make the document about a third longer, so the fixes below are the **smallest versions** it recommended.

## Prioritised action items

### 🔴 Blockers

| # | Problem | Smallest fix |
|---|---|---|
| R1 | **Phase 2 order is circular:** the closed-book filter needs the judge; the judge needs labels; the labels need scoreable answers; scoreable answers need the closed-book filter. The question-generation model is never named. | Write out the order: (1) generate questions with a `qgen_model` named in the config, (2) review and write questions, (3) answer **all reviewed** questions with both baselines, (4) label 60, (5) choose the judge, (6) closed-book filter with the chosen judge, (7) compute the scoreable set and re-score. Define scoreable = `reviewed` AND (unanswerable OR `closed_book_correct == false`); `null` = not yet scoreable. |
| R2 | **No Risks & Mitigations section.** | Add a 5–7 row table for Phase 0–2 risks: grader self-preference, the filter shrinking the set below 200, the evidence threshold, thermal slowdown, arXiv revisions, Ollama context truncation, and Qwen thinking output. Add one row saying later-phase risks (prompt injection, free tiers, vLLM parity) belong to those phases' designs. |
| R3 | **Qwen3.5 "thinking" output is unhandled.** `<think>` text breaks citation, refusal and verdict parsing, uses up `max_tokens`, and Qwen advises against temperature 0 in thinking mode. | Turn thinking off per request (Ollama's `think: false` option, or `/no_think`), and also strip any `<think>…</think>` in `llm.py` as a safety net. Owner: `LLMClient.chat`. |
| R4 | **Step 2.17 says ROADMAP is already updated, but it isn't.** It still has `scripts/download_corpus.py` (L89), questions "from specific chunks" (L115), "Largest Qwen" as judge (L30), "don't duplicate GGUFs" (L70) and "both local models" in Phase 0 (L96). | Make these edits to ROADMAP and turn 2.17 into a check. |

### 🟡 Major

| # | Problem | Smallest fix |
|---|---|---|
| R5 | **Model names in two places; stale results reused.** Models in `.env` aren't in the config hash, and grades from different judges collide. | Model names live **only** in the YAML (answer, embedder, qgen); `.env` keeps only endpoints and paths. The judge is a `rag eval judge --judge-model` argument; grades go to `grades-<judge>-<prompt>.jsonl`; the answer resume key = qid + hash of the question text. No model digests or code-version keys. |
| R6 | **Embedder and answer model swap on every question** under `OLLAMA_MAX_LOADED_MODELS=1`. | Embed all questions in one batch before generation and retrieval eval. Accept the swap for `rag ask`. Reword the rule and the L593 check to "at most one model of 4B or more". |
| R7 | **Judge prompts silently cut off** at Ollama's default context length. | Set `OLLAMA_CONTEXT_LENGTH=8192` server-wide in setup; warn in the client when `prompt_tokens` nears it. |
| R8 | **Evidence matching penalises small chunks; MRR/nDCG undefined for multi-evidence questions.** | Cap evidence quotes at about 60 tokens in the question prompts and review checklist. A hit at k = the union of the top-k chunks from the evidence paper covers ≥ 80% of the quote, normalised with the BM25 tokenizer. Each evidence item is credited once, at its first hit: MRR uses the rank at which all items are covered; nDCG uses binary gain per item. |
| R9 | **Retrieval eval requires a full answer-generation run.** | `rag eval retrieval CONFIG` retrieves and scores directly, with no generator. "No model needed" → "no generator or grader needed". Use retrieval metrics to screen Phase 3 candidates; only finalists get graded (D-M12). |
| R10 | **Tokenizer unspecified.** | `nomic-ai/nomic-embed-text-v1.5`; add a `tokenizer` field to `ChunkerConfig`; slice the original text by character offsets; `no_truncation()`; chunk ids use character offsets; vendor `tokenizer.json` in `tests/fixtures/`. |
| R11 | **Paper selection gaps.** | Name `cs.CL`, `cs.IR`, `cs.LG`; date range ends on the day the lock file is built; sort by relevance with a stated cap; download in rank order and refill until 150 PDFs pass the 40-page filter; download the versioned `…v<N>` URL; store the PDF SHA-256 in the lock file. |
| R12 | **Grading rules undecided.** | Scores: correct = 1, partially = 0.5, incorrect = 0; `partially` counts as answered closed-book. `unparsed` counts as wrong and its rate is reported. Correctness on unanswerable questions = refused. Citation accuracy is binary per answer (all citations supported) and 0 with no citations. **Single gate: Cohen's kappa ≥ 0.6 per criterion** (unweighted, on binarised verdicts). Choose the judge by mean kappa, ties broken by minimum kappa. Labels: 60, balanced across verdicts, seed 0. Note the ~±15-point intervals per type, so per-type results are indicative only. Percentile bootstrap. Optional: JSON structured output for answers and verdicts (B7). |
| R13 | **Ragas is heavy, unpinned and duplicates human-label validation.** | Remove it from runtime dependencies. Either drop it, or make it an optional `ragas` group used once in late Phase 2, with a pinned version. Record "Ragas vs own graders" as Alternative J. Use `mlflow-skinny` for the client library. |
| R14 | **Phase 0's done check needs Phase 1 code.** | Add a `rag chat "<prompt>"` smoke command calling `LLMClient.chat`; `download.py` adds the nomic prefixes itself; measure tokens per second here. |
| R15 | **Architecture overclaims; interface mismatch.** | One Embedder protocol: `embed_documents`, `embed_query`, with batching, normalisation and prefixes inside it. Narrow L75: the eval harness depends only on `answer(question)` and `retrieve(query, k)`; Phases 7/9 may extend them. Narrow L77 to the answer and grader models. Don't add later-phase methods now. |
| R16 | **`taskpolicy -b` throttles the wrong process.** | Restate G5 and the NFR: background priority applies to CPU-heavy local steps (`ingest`, `index`), and model jobs are paced by running one request at a time. Thermal-aware throttling is deferred. Lid open for overnight runs. |
| R17 | **The plan is too code-level in places and too vague in others.** | Soften L286 to "approximately in build order; mechanics are left to the implementer". Add what's missing: every `__init__.py`, `eval/questions.jsonl`, an `index/build.py` owning `rag index` with paths `data/processed/<chunk-hash>/<embedder>/dense/` and `bm25.pkl`, the owner of `chunk_store`, field-by-field `Question` and `HumanLabel` schemas (labels keyed by qid + config hash), the qid format, staging paths, the batch line schema with "last line per key wins", and a CLI table. Remove mechanics: batch size 64, progress output, key bindings, `argpartition`. |
| R18 | **Tests and coverage.** | Add `pytest-cov` with `--cov-fail-under=80` in CI; exclude the interactive I/O layers; add tests for download (ranking, refill, lock reuse), the embedding cache, passages (chunker independence), the evidence check, validate-judge (kappa against a hand calculation) and parse (headings). |
| R19 | **Terminology.** | "Judge" = model; "grader" = per-criterion prompt. "Passage" = 2.3 sampled windows only; "retrieved chunk" = model context. Fix L143's "pairs of chunks" → "pairs of passages". |
| R20 | **BM25 formula is imprecise.** | Lucene IDF `log(1 + (N − n + 0.5)/(n + 0.5))`; stop-word list committed as `src/rag/index/stopwords.txt`. |
| R21 | **The GGUF import may fail; the Modelfile is machine-specific; a fresh Mac has no OpenWhispr.** | Minimum Ollama version; fall back to `ollama pull qwen3.5:4b`; the Modelfile becomes a template whose path is filled in by setup; explain that the GGUF came from OpenWhispr, and that `ollama create` copies it (about 3 GB). |
| R22 | **Too many interactive tools; no single eval command; unneeded MLflow server.** | Drop `write.py`: hand questions go straight into `questions.jsonl`, and `rag eval check` validates the schema and quotes. Merge `review` and `label` into one step-through tool. Add `rag eval run CONFIG`, which runs generate → retrieval → judge → stats → MLflow. MLflow writes to `sqlite:///mlflow.db` with no server; `mlflow ui` when wanted (removes the port-5001 workaround). |
| R23 | **Roadmap phases conflict with the non-goals.** | One Non-Goals line: Phase 7 web search and Phase 9 uploads are separate modes and never scored. |
| R24 | **NFRs placed like an appendix and repeating other sections.** | Move them under Goals as N1–N4 and cross-reference G5 and Tracking instead of repeating them. |
| R25 | **Alternative I isn't a design alternative.** | Drop it (the decision already lives in this session's history and in memory). |

### 🟢 Nits

| # | Fix |
|---|---|
| R26 | Layout tree: add `corpus/`, `docs/`, `types.py`, `embedding/cache.py` and the Phase 2 files; fix the data-flow diagram paths; README link → `docs/designs/local-rag-system.md`; "11 phases" → list Phase 0; renumber 2.3b. |
| R27 | Move `device.py` and the PyTorch/MLX Python-3.12 check to Phase 4. |
| R28 | Query rewriting, multi-query and HyDE as wrapping retrievers, not a separate pipeline stage. |
| R29 | Use the OpenAI SDK's `max_retries` and `timeout`; PyMuPDF `TEXT_DEHYPHENATE` (or say hand-written on purpose); https for arXiv; standard pre-commit hooks; `mlartifacts/` in `.gitignore`; `hashlib` and sorted-key JSON for hashes; `argpartition` follow-up sort and the k ≥ rows guard; `uv run ruff`; build backend and `requires-python = ">=3.12,<3.13"`. |
| R30 | `launchctl setenv` doesn't survive a reboot (use the Ollama cask and re-apply, or a LaunchAgent); `caffeinate` doesn't stop sleep with the lid closed. |
| R31 | Citations: 1-based PDF page index; `paper_id` with version; allow multiple citations per bracket. Parser: normalise digits when detecting repeated footers; record a parser version in `documents.jsonl`. |
| R32 | Style: calibrate unsupported generalisations and "fast"/"clearly"/"real"/"truly"; "can't game" → "requires retrieval"; "a validated grader"; exact 150; name categories at L113; hard 10 GB ceiling; define "no clear difference", "full score card" and "greyed out"; state the ~50% rejection assumption; temperature 0 plus a seed. |
| R33 | Structure: rename H2s to "Problem Statement" / "Proposed Architecture"; H3s under Goals; Open Questions at the end; consistent horizontal rules; Alternative G's colon form; one sentence naming the system's user and task. |

### Considered and not adopted

| Finding | Reason |
|---|---|
| S2, Y27: "Rejected by author" needs links / is repetitive | The EGM template requires this wording for author decisions; links are only needed when crediting a maintainer. |
| D-M10: add async/streaming, memory, filters, `delete`/`upsert` interfaces now | Speculative for undesigned Phases 7/9 (Stage 8 Z1). Narrowing the claim (R15) fixes the real defect. |
| D-M4: per-role base URLs now | A Phase 10 problem that contradicts R5 (Z4). One sentence in G4 instead. |
| D-M6: model digests, code-version cache keys, pruning command | Redundant given immutable prompts and the logged git commit (Z2). R5 covers the real collisions. |
| D-M7: power analysis, 100 labels | Bootstrap intervals already expose underpowered comparisons (Z5). |
| B2/D-M8: majority-vote judges, closed-book union across all models | Multiplies overnight time 2–3x (Z7). |
| B4: canonical-answer exact-match scoring | Worth doing, but optional; add to Future Improvements. |
| B6: thermal-aware duty cycle | Platform-specific complexity; deferred (R16). |
| D-B1 / B8: poisoned-PDF fixture and CI embeddings now | Phase 9 concerns, already in the roadmap (Z3, Z8). |
| Y1: restate the problem as an engineering problem | The learning goal is what justifies the from-scratch choices (Z13). |
| D-M2 (partly): multi-evidence and unanswerable cases "undefined" | Recall and the unanswerable exclusion are already defined at L536; only MRR/nDCG were missing (now R8). |

## Traceability matrix

| Raw finding(s) | Action |
|---|---|
| A2, B2, C1, D-M8, IR-B1, CD-M5, Y9-1, Y9-4, Y9-5, Z7 | R1 |
| D-B1, S1, Z3 | R2 |
| IR-M7, CD-M3 | R3 |
| CD-B1, IR-M15, Y9-9, C11 | R4 |
| A1, B5, D-M6, IR-M5, X1, Z2 | R5 |
| B1, C3, D-M5 (swap), IR-M6, CD-M1, Z9 | R6 |
| D-M5 (context), CD-M2, Z10 | R7 |
| B3, D-M2, IR-M12, CD-M9, Z6 | R8 |
| D-M3, D-M12, Z8 | R9 |
| IR-M4, CD-M6, C15 (offset unit) | R10 |
| C4, D-M9, IR-M3, CD-M7, CD-M8, Y21, D-N8, CD-N3 (date) | R11 |
| C8, Y6, D-M7, IR-M11, CD-M12, Y9-8, Z5, B7 | R12 |
| A3, IR-M13, CD-M11, CD-M15, D-N3, Z11 | R13 |
| C6, IR-M2, Y9-10 | R14 |
| A8, C5, Y2, Y3, B8, D-M10, Z1 | R15 |
| B6, CD-M13, Y7, CD-N8 | R16 |
| A5, X2, IR-M1, IR-M8, IR-M9, IR-M10, D-N4, Y9 nits | R17 |
| IR-M14, CD-M14 | R18 |
| C7, D-M1, S6, Y4, Y5, Y9-2, Y9-3 | R19 |
| Y9-6, CD-M10 | R20 |
| C2, C9, CD-M4, CD-N11 | R21 |
| A4, A9, A10, X5 | R22 |
| D-M11 | R23 |
| S5, Y8 | R24 |
| S3, Y10, D-N2 | R25 |
| A11, C10, C12, C13, S4, IR-N1, Y11 | R26 |
| A6, Y9 | R27 |
| A7 | R28 |
| CD-N1, CD-N2, CD-N4, CD-N5, CD-N6, CD-N9, CD-N10, CD-N12 | R29 |
| CD-N7, CD-N8 | R30 |
| D-N5, IR-N4, IR-N5 | R31 |
| Y12–Y26, Y28, Y9-12 to Y9-32 | R32 |
| S7–S13 | R33 |

## Next step

Apply R1–R25 to the design (the R26–R33 nits can be done in the same pass), update `ROADMAP.md` for R4, and then re-run Stage 9 (implementation readiness) once to confirm the Zero-Decision Rule holds.
