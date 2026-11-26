# Stage 6: Comprehension Test

*   **Target:** `docs/designs/local-rag-system.md`; FeatureRange lines 1–283, DetailedRange lines 284–end
*   **Reviewer:** `egm-comprehension` (naive reader, no document standard, no extra context)
*   **Date:** 2026-11-26

## Paraphrase of the FeatureRange (lines 1–283)

The design is a local question-answering system over about 150 arXiv AI papers from September–November 2026. Answers cite `[paper, page]`. When the papers don't hold the answer, the system refuses with a fixed sentence. It runs on a 16 GB fanless MacBook Air using only local models through Ollama (an OpenAI-compatible API, so vLLM can replace it on Linux by changing `LLM_BASE_URL`), with a $0 budget.

It is also a learning project with 11 phases (0–10) defined in ROADMAP.md. This document gives the architecture for all phases but file-level plans only for Phases 0–2: setup, retrieval written from scratch (NumPy vector search plus hand-written BM25, no frameworks), and an evaluation harness. Every component sits behind a small interface so later phases (Qdrant, hybrid search, fine-tuned models, LangGraph agents, a FastAPI/pgvector service, Oracle Cloud deployment) can swap in without changing the harness. Experiments are YAML configs identified by a hash. Long model jobs are resumable JSONL batches, and only one large model is loaded at a time.

Evaluation uses at least 200 author-reviewed questions of five types. Evidence is stored as quoted text, so the test set survives chunking changes. Questions are generated from random raw-text passages so they don't favour Phase 1's chunk boundaries. Any question an 8–9B model answers without documents is dropped. The local grader is trusted only after it matches at least 50 hand labels at 80% or better. Metrics carry bootstrap 95% intervals, a change counts as an improvement only if the paired interval excludes zero, and everything is logged to MLflow. The alternatives section rejects paid APIs, an MLX-only stack, early frameworks or vector databases, older papers, a 300-paper corpus, AWS, Docker Desktop, and a different project idea.

## Paraphrase of the DetailedRange (lines 284–end)

A file-by-file build plan with fixed parameters:

*   **Models:** Qwen3.5 4B answer model imported into Ollama from an existing GGUF; nomic-embed-text with `search_document:` / `search_query:` prefixes.
*   **Retrieval:** 512-token chunks with 64-token overlap, top-5 passages, BM25 k1 = 1.5 and b = 0.75.
*   **Evaluation:** an evidence hit needs at least 80% token overlap with the quote; the grader needs at least 80% agreement and kappa of at least 0.6; bootstrap uses 1,000 resamples.
*   **Infrastructure:** MLflow on port 5001.

**Phase 0** sets up the repo: uv/pyproject, CI on Ubuntu, pre-commit, Makefile targets wrapped in `taskpolicy` or `caffeinate`, Mac setup docs, the Modelfile, Settings, Pydantic types, a config model with hashing, an LLM client with retries, a resumable batch runner, a Typer CLI, and fakes for tests. It also builds the corpus downloader: arXiv keyword and date query, capped at 2,000 candidates, ranked by embedding similarity to `corpus/topic.txt`, top 150 written to a committed lock file.

**Phase 1** builds:

*   a PyMuPDF parser that removes headers and footers, joins hyphenated words, detects sections and cuts off references
*   a fixed-token chunker
*   an Ollama embedder with a disk cache
*   a NumPy index and a BM25 index
*   dense and BM25 retrievers
*   a versioned answer prompt, a generator with citation and refusal parsing, and a retrieve-then-generate pipeline
*   two baseline configs, generated fixture PDFs, and tests

**Phase 2** builds the test-set tooling:

*   the schema and review checklist
*   raw-passage sampling
*   a terminal tool for entering the 50 hand-written questions
*   per-type generation prompts with evidence matching
*   an interactive review tool and the closed-book filter
*   the eval runner and retrieval metrics
*   per-criterion judge prompts, with the judge picked from 2–3 candidates by kappa on 60 human labels
*   validate-judge, bootstrap stats, MLflow tracking, config compare, a Ragas cross-check, tests and a phase report

It ends with a verification plan covering coverage targets and per-phase "done" criteria.

## Findings

### 1. Blocker: The Phase 2 build order is circular and depends on a model that hasn't been chosen yet

*   **Where:** L143–145, L286, L516, L521, L531, L542, L547; also L68.
*   Question generation (2.4/2.5) and the closed-book filter (2.7) use "the 8–9B model" / "the judge model", and 2.7 relies on the correctness grader from 2.9.
*   The judge is only chosen in 2.9, by kappa on human labels (2.10). Those labels are on answers over "scoreable" questions (2.8), which per 2.2 means already closed-book filtered.
*   So the judge needs labelled answers, the answers need the filtered test set, and the filtered test set needs the judge. A fresh reader can't tell which model generates questions before the judge exists, or whether the generator and judge are the same model. L145 calls it "the strongest local model", but the judge is picked by kappa, not strength.

### 2. Major: G7's "fresh Mac" promise conflicts with the answer-model source

*   **Where:** L50, L293, L356. The answer model comes from "the existing GGUF" under `~/.cache/openwhispr/`, and OpenWhispr is never explained. A fresh Mac doesn't have the file, and no download fallback (`ollama pull` or a Hugging Face URL) is given.

### 3. Major: Ollama's one-model limit versus dense retrieval needing two models per question

*   **Where:** L79, L162, L351, L593. `OLLAMA_MAX_LOADED_MODELS=1` includes the embedder, so every dense question swaps models twice. Principle 5 speaks only of "one large model". The memory check at L593 would pass while the slowdown goes unnoticed.

### 4. Major: The arXiv categories are never named

*   **Where:** L113 ("the chosen categories"), L411 ("the three categories"). This contradicts L286's claim that no further choices are needed. The 2026-11-30 end date is after the document date, and the doc doesn't say what happens if download runs earlier.

### 5. Major: The interfaces in the feature section don't match the detailed plan

*   **Where:** L75, L119, L122 compared with L443, L448. The Embedder is `embed(texts)` in one place and `embed_documents` / `embed_query` in the other. VectorIndex gains `save` and `load`, so it is no longer "one or two methods".

### 6. Major: Phase 0's "done" check needs Phase 1 code

*   **Where:** L590. `rag ask "hello"` is a Phase 0 exit check, but `ask` needs the pipeline from steps 1.2–1.8. It's unclear whether Phase 0 has a stub or means a raw model call.

### 7. Major: The feature section contradicts its own rule on where questions come from

*   **Where:** L143. It says passages are "not taken from the Phase 1 chunks", then says multi-hop and comparison questions come "from pairs of chunks". L506 says pairs of passages. "Chunks" should be "passages".

### 8. Major: The grader acceptance bar differs between sections

*   **Where:** L53, L149 compared with L301, L551. The feature section says ≥ 80% agreement only; the detailed plan adds kappa ≥ 0.6 and picks the judge by kappa.

### 9. Major: The "existing GGUF" and "Qwen family" assumptions aren't explained

*   **Where:** L293, L542. The non-Qwen judge rule only makes sense once the reader connects it to the Qwen answer model. It's also in tension with the closed-book filter, where the judge grades its own replies (2.7).

### 10. Nit: An unexplained file reference

*   **Where:** L361. The README links to `design_draft.md`, which is never introduced.

### 11. Nit: Step 2.17 is marked "Modify" but described as "Already applied"

*   **Where:** L582. Unclear whether it's a remaining step.

### 12. Nit: The repository layout is out of date with the detailed plan

*   **Where:** L187–215. Missing `corpus/`, `docs/`, `src/rag/types.py`, `embedding/cache.py` and several Phase 2 files. The data-flow diagram (L87) puts `papers.jsonl` in `data/raw/`, while the plan writes `corpus/papers.lock.jsonl` and `data/processed/documents.jsonl`.

### 13. Nit: Phase count

*   **Where:** L13. "11 phases" is followed by 10 listed layers; Phase 0 is only implied.

### 14. Nit: Concepts used before they're explained

*   **Where:** L78, L176, L252, L27. "Chunk context", "contextual chunk text", "contextual chunk enrichment" and "contextual retrieval" are never defined. MCP could be expanded once.

### 15. Nit: Smaller details left unstated

*   L376: unit of the chunk id's start offset (tokens or characters).
*   L536 vs L296: whether `Answer.retrieved` holds the 5 passages sent to the model or the 20 stored for metrics.
*   L506: how "similar abstracts" is measured.
*   L541: how `partially` maps to agreement and scores.
*   L336: `ask Q=…` has no CONFIG, so it's unclear which baseline `rag ask` uses.
*   L592: says `compare` prints "a full score card", but 2.14 says paired differences.
*   L553: where the score card is rendered ("greyed out").
*   L511: step "2.3b" breaks the numbering.

## Overall

Both ranges could be paraphrased, and the overall shape is clear and mostly self-contained. The main gap is Finding 1: the Phase 2 order of generator, closed-book filter, judge selection and human labels can't be followed as written. Findings 2–8 are contradictions or omissions that would lead an implementer to build the wrong thing or stall.
