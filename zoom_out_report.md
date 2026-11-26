# Stage 5: Initial Zoom Out Review

*   **Target:** `docs/designs/local-rag-system.md` (full file)
*   **Context given to reviewers:** `ROADMAP.md`
*   **Reviewers:** `egm-zoom-out` (standard: zoom-out-standard), `egm-inventive-catalyst` (Mode: REVIEW)
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Part A: Zoom Out (Simplicity and Scope)

**Verdict: approve with changes.** The problem and goals are clear (L21–54) and match the roadmap. The architecture is the right size: its small interfaces (L75) support later phases that are already concrete. The NumPy and Chroma decisions (L231–241) are well argued. The main problems are two sources of truth for model names, a circular step order in Phase 2, and a few speculative or duplicated parts.

### A1. Major: Model names are set in two places, which breaks config-hash traceability

*   **Where:** L76, L157, L179, L331, L381; also `runs/<config-hash>/grades.jsonl` (L541).
*   `ANSWER_MODEL`, `EMBED_MODEL` and `JUDGE_MODEL` are environment settings, but the experiment YAML also names the generator and embedder models.
*   L179 says Phase 6 changes "only `ANSWER_MODEL`". If the environment decides the model, the config hash doesn't change, two different models write to the same `answers.jsonl`, and the resumable runner silently reuses the old model's answers.
*   `JUDGE_MODEL` isn't in the hash either, so re-grading with another judge collides with earlier grades.
*   **Fix:** models live only in the YAML (and so in the hash). The environment keeps only machine-specific values: `LLM_BASE_URL`, paths, the MLflow URI. Judge outputs go under a key that includes the judge (`grades-<judge>.jsonl`). Reword L179.

### A2. Major: The Phase 2 steps depend on each other in a circle

*   **Where:** L502 (2.2), L531 (2.7), L536 (2.8), L542 (2.9), L547 (2.10); L286 says steps are in build order.
*   The closed-book filter needs the chosen grader. The grader is chosen from human labels. The labels are on baseline answers. Baseline answers cover only scoreable questions. Scoreable means already closed-book filtered. The order can't be carried out.
*   **Fix:** generate the answers for labelling from all reviewed questions, ignoring closed-book results; then label, choose the judge, and only then run the closed-book filter and scored runs. Also say which model generates questions (2.4, 2.5), since no judge exists yet.

### A3. Major: Ragas is a heavy, speculative addition that duplicates the human-label check

*   **Where:** L311 (`ragas` as a Phase 0 runtime dependency), 2.14 (L564–567).
*   The custom grader is already checked against human labels, the ground truth. Comparing Ragas with the grader, using the same local model, is a weaker second check.
*   Ragas pulls in LangChain-family packages, against G8 (no RAG framework) and against deferring heavy dependencies (L311, ROADMAP L88).
*   **Fix:** remove it from runtime dependencies. Either make it an optional dependency group for one late-Phase-2 script, or drop it and update the roadmap.

### A4. Major: Three interactive terminal tools where one checker and one review tool would do

*   **Where:** 2.3b `write.py`, 2.6 `review.py`, 2.10 `label.py`; eleven `rag eval` subcommands (L401).
*   Hand-written questions can be typed straight into `questions.jsonl`. A `rag eval check` command or a pytest test then validates the schema and confirms each quote appears in the parsed page. That check is needed anyway, because nothing validates edits made outside `write.py`.
*   Reviewing questions and labelling answers are the same loop: show an item, take a verdict, save. One tool configured for either covers both.

### A5. Major: Parts of the implementation plan drop to code level

*   **Where:** L286 ("without further design choices"), 0.18 (progress output, time estimates), 0.17 (batches of 64), 1.4 (`argpartition`, pickle), 2.6 (key bindings, `$EDITOR`), 0.10 (GGUF path), 1.11 / 2.15 (test-case lists).
*   This is a learning project whose Phase 1 done-condition is "explain every line". Fixing these mechanics in the design removes the decisions the author is meant to learn from.
*   **Fix:** keep contracts (interfaces, resume behaviour, evidence rule, hash scope, result-affecting numbers); drop mechanics; soften L286.

### A6. Nit: `device.py` is built before anything uses it

*   **Where:** 0.16 (L383–386), layout (L196), ROADMAP L92. The document says it's unused until Phase 4; create it then.

### A7. Nit: Query transforms add a second extension point

*   **Where:** L176 compared with L125. Rewriting, multi-query and HyDE can be retrievers that wrap another retriever, keeping Phase 3 to one extension point.

### A8. Nit: The Embedder interface is described two ways, and embedding logic is split across layers

*   **Where:** L119 (`embed(texts)`) compared with L443 (`embed_documents`, `embed_query`); batching and normalisation in `LLMClient.embed` (L391), prefixes in `OllamaEmbedder`.
*   **Fix:** one interface; put batching, normalisation and prefixes in the Embedder, since the Phase 5 sentence-transformers embedder doesn't go through `LLMClient`.

### A9. Nit: No single evaluation command, and nothing calls MLflow logging

*   **Where:** G11 (L54) and ROADMAP L125 promise one `rag eval` that prints a score card; `log_eval_run` (L562) isn't attached to any command.
*   **Fix:** one command that runs generate → retrieval metrics → judge → statistics → MLflow; keep the step commands for running parts alone.

### A10. Nit: The MLflow server isn't needed

*   **Where:** L163, L303, L336. MLflow can write to `sqlite:///mlflow.db` directly; `mlflow ui` gives the web view when wanted. This removes a background process and the port-5001 workaround.

### A11. Nit: Repository layout and links don't match the plan

*   The layout (L187–215) leaves out `types.py`, `embedding/cache.py`, several `eval/` files and the top-level `corpus/` folder.
*   README step 0.11 links to `design_draft.md`, while the design lives at `docs/designs/local-rag-system.md` and a separate root `design_draft.md` exists. Pick one authoritative document.

### Noted, not flagged

*   Phase 9's Redis queue, semantic cache, pgvector alongside Qdrant, and Langfuse would be premature at demo scale, but they're deliberate learning goals and only placed, not designed, here.
*   The embedding cache, the separate chunk-config hash and the resumable runner are each justified by stated constraints.

--------------------------------------------------------------------------------

## Part B: Inventive Catalyst (False Compromises)

The core choices hold up: small interfaces, config hashing, the resumable runner, one large model at a time, and the $0 budget. The 16 GB / fanless / $0 limits are treated as fixed bounds. **False compromises were detected:** 6 Major, 2 Nit.

### B1. Major: The embedder and answer model swap in and out of memory on every question

*   **Where:** L162, L351, L119/L443, L593, G5 (L45).
*   `OLLAMA_MAX_LOADED_MODELS=1` applies to every model. Each question embeds the query with `nomic-embed-text` (about 0.3 GB), then calls the 4B model, so Ollama unloads and reloads twice per question. "One large model" (L79) was implemented as "one model". That costs speed and heat for a memory saving that isn't needed.
*   **Resolution:** embed all questions in one batch before `eval generate` and cache them by embedder and question-text hash. For interactive use, set the limit to 2 or run the embedder in-process. Change the rule and the L593 check to "at most one model of 4B or more".
*   **Costs:** one more cache to invalidate; slightly higher idle memory; a size-aware check of `ollama ps`.

### B2. Major: One "judge model" holds three conflicting roles, and the build order is circular

*   **Where:** L145, 2.7 (L531), L542, L547, L536, L502.
*   L145 says the closed-book filter uses the "strongest local model", but 2.7 uses "the judge model", which is chosen for agreement with labels, not knowledge. The 4B answer model, whose memory matters most, is never tested closed-book. Question generation (2.5) names "the 8–9B model" before any is chosen. The order also loops (same loop as A2).
*   **Resolution:** separate settings (`QGEN_MODEL`, `CLOSED_BOOK_MODELS`, `JUDGE_MODEL`) and an explicit order: questions → answers over all reviewed questions → label 60 → choose judge → closed-book pass with the answer model plus every candidate, dropping a question if any answers it → compute scoreable questions.
*   **Costs:** more overnight passes; the union filter removes more questions, so generation must overproduce more than 2x; more settings.

### B3. Major: Evidence matching still depends on chunk size

*   **Where:** L141, L299, L516, L521, L536, L176.
*   A hit needs one chunk to contain at least 80% of the quote, and quotes have no length limit. Quotes longer than about 1.25 chunks can never be hits, so small chunk sizes in Phase 3 are penalised by the test, not by retrieval. A quote that crosses a 512/64 window edge can miss in both chunks.
*   **Resolution:** store evidence as (paper id, character span in the parsed document), found automatically from the quote. A hit at k is the share of the span covered by the union of the top-k chunks. Cap quote length in question prompts (for example 60 tokens or less).
*   **Costs:** evidence depends on parser output, so a parser change needs automatic re-anchoring; union coverage changes recall@k's meaning and must be documented.

### B4. Major: A weak grader is accepted instead of reducing how much needs grading

*   **Where:** L33, L68, L147–149, L223, L541.
*   If no grader passes G10, the fallback drops answer-quality comparison entirely, leaving Phases 3, 6 and 7 without that signal. But 100 of 200 questions (single-fact and table/number) can be checked by code.
*   **Resolution:** add a `canonical_answer` field (number with unit, or entity name) for those types and score them by normalised exact match or numeric tolerance. Keep the LLM grader for multi-hop and comparison. Optionally, a majority vote across the 2–3 candidate judges, run one after another, and a small NLI model as a second opinion on faithfulness.
*   **Costs:** writing and reviewing canonical answers; unit and number normalisation rules; voting multiplies grading time by 2–3.

### B5. Major: Resuming by key silently reuses stale results

*   **Where:** batch.py (L396), L101, L536, L541, L526, L153.
*   The run folder is keyed only by config hash, not by test-set version, judge model, judge prompt version or model weights. An edited question keeps its old answer; changing the judge mixes verdicts from two graders in one file; MLflow records results that mix several versions.
*   **Resolution:** content-addressed keys. Answer key = hash(qid, question text, reference, config hash, answer model digest). Grade key = hash(answer key, judge model digest, judge prompt version). Judge identity in the grades path. `run_batch` warns about orphaned keys.
*   **Costs:** a trivial typo fix regenerates an answer; old outputs build up and need a pruning command; model digests come from Ollama's `/api/show`.

### B6. Major: Background priority is applied to the wrong process

*   **Where:** L164, L278, L336, G5 (L45).
*   `taskpolicy -b` lowers the priority of the Python client, but almost all the load and heat come from the Ollama server, which runs at normal priority. G5's responsiveness is assumed, not achieved. Latency figures are also measured while the fanless machine may be throttling.
*   **Resolution:** a duty cycle in `run_batch`: one request at a time, with pauses that grow with macOS thermal state or memory pressure; daytime runs capped, overnight runs unthrottled. Log thermal state with every latency sample.
*   **Costs:** less predictable daytime throughput; platform-specific code needing a no-op on Linux CI.

### B7. Nit: Refusals and verdicts are parsed from free text

*   **Where:** L127, L458, L463, L541.
*   Refusal accuracy depends on a 4B model writing one exact sentence; a paraphrased refusal is scored wrong twice. Unparseable verdicts become `unparsed` gaps.
*   **Resolution:** structured output with a JSON schema through the OpenAI-compatible `response_format` (supported by Ollama and vLLM): answers as `{answer, citations[], refused}`, verdicts as `{reason, verdict}`. Report the unparsed rate as a gate.
*   **Costs:** constrained output can lower small-model answer quality, which must be measured; schemas need versioning.

### B8. Nit (Major by Phase 9): "Models are reached over the network, never imported" is broken by later phases

*   **Where:** L77, L178, L168–170, ROADMAP L211.
*   Phase 5's sentence-transformers embedder and cross-encoder run in-process. The roadmap's Phase 9 CI gate on retrieval metrics needs dense retrieval without a model server, which this principle forbids.
*   **Resolution:** make the Embedder and Retriever interfaces the boundary, allowing remote and in-process backends. For CI, cache corpus and question embeddings for a pinned eval subset, keyed by content hash.
*   **Costs:** a parity test between backends; the embedding artifact needs refreshing when corpus, chunker or embedder changes.
