# Local Research-Paper RAG System

*   **Author:** anpixelartist
*   **Status:** Proposed (revised after review, see [consolidated_review_report.md](../../consolidated_review_report.md))
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

A question-answering system over 150 recent AI research papers. A user asks a question, the system finds the relevant text, and a language model writes an answer that cites the paper and page it came from. If the papers don't contain the answer, the system says so.

The system is also a learning project. It is built in 11 phases, described in [ROADMAP.md](../../ROADMAP.md): setup (Phase 0), then one layer per phase: retrieval from first principles, evaluation, retrieval research, model internals, training retrieval models, fine-tuning the answer model, agents, multiple agents with MCP (Model Context Protocol, a standard way to expose tools to AI clients), a production service, and deployment.

This document covers:

*   the architecture of the whole system across all 11 phases, so that early choices don't block later ones, and
*   the file-by-file implementation plan for **Phases 0–2 only** (setup, RAG from scratch, evaluation harness). Later phases get their own implementation section once Phase 2's results exist.

Everything runs on one 16 GB fanless MacBook Air (Apple M5) and free services, with a budget of $0 (hard limit $10). No paid model APIs are used.

## Problem Statement

**The user and the task.** The user is the author, who needs to find and verify claims in a fast-moving body of recent research papers: "which paper proposes X", "what score did Y report on Z", "how do A and B differ". The system answers these with citations a reader can check.

**The learning problem behind it.** The author wants to become a strong AI engineer, able to build, measure, train and ship retrieval and agent systems. This project is how. Three gaps shape the design:

1.  **Library calls without understanding.** A RAG app built from framework one-liners works until retrieval returns the wrong text, and then the builder can't see why. So the first version is written from scratch.
2.  **No measurement.** Without a fixed test set, scores and error margins, every change is judged by "it seems better". This project's later phases (hybrid search, reranking, contextual retrieval, fine-tuning, agents) are only worth doing if their effect can be measured.
3.  **Measurements that can be fooled.** Language models were trained on older research papers, so they can answer questions about those papers from memory without using retrieval at all. A system tested on well-known papers can score well while its retrieval is broken. This project uses recent papers and removes any test question a model can answer without the documents.

**Hard constraints:**

*   **No paid APIs, $0 budget.** Answer generation, grading, synthetic data and training all use local or free resources. A local judge model is weaker than a frontier model, so its verdicts are checked against human labels before any judge-based score is used.
*   **Limited hardware.** 16 GB of shared memory and no fan. Only one large model can be loaded at a time, and long jobs make the machine slow down to stay cool.
*   **Industry-standard and portable.** The code uses tools production teams use (OpenAI-compatible model APIs, PyTorch, Hugging Face, Linux containers) and runs unchanged on Linux. Mac-specific tools are used in named places only: Ollama (uses the Apple GPU) for running models, and MLX for comparison runs in Phases 4 and 6.

## Goals

### System goals (all phases)

*   **G1. Cited answers from local models.** Given a question, return an answer with `[paper, page]` citations, using only models running on the Mac or on free services.
*   **G2. Correct refusals.** For questions the papers can't answer, the system says the answer isn't in the documents instead of guessing.
*   **G3. Every change is measured.** Any change to the system (chunking, retrieval, models, agent steps) is evaluated against the same test set, with 95% confidence intervals, and logged with its full configuration.
*   **G4. One codebase for Mac and Linux.** The same code runs on the Mac and on Linux. Model servers are reached through the OpenAI-compatible API at a configured address (`LLM_BASE_URL`), so moving from Ollama to vLLM changes settings and model names in config files, not code. Phase 10 may split the address per role, because vLLM serves one model per server. Every test passes on Ubuntu in CI.
*   **G5. Fits the machine.** No step loads more than one model of 4B parameters or larger at a time. Model jobs send one request at a time. Any job longer than about an hour can be stopped and resumed.
*   **G6. $0 spend.** Total spend stays under $10, with an expected spend of $0.

### Goals for Phases 0–2 (designed in detail here)

*   **G7. Reproducible setup.** On a fresh Mac, cloning the repo and running the documented setup commands downloads the same 150 papers (verified by hash), installs the models and passes all tests.
*   **G8. Working baseline.** `rag ask` answers using retrieval code written from scratch (NumPy vector search and a hand-written BM25), with no vector database and no RAG framework.
*   **G9. A test set that requires retrieval.** At least 200 **scoreable** questions (reviewed, and not answerable from memory), with per-type minimums: single fact 70, multi-hop 40, table/number 30, cross-paper comparison 30, unanswerable 30. 50 of them are written by the author.
*   **G10. A validated judge.** Each grading criterion is used to compare configurations only if the judge's verdicts reach Cohen's kappa ≥ 0.6 against the author's labels on 60 answers. Agreement rate and kappa are both reported.
*   **G11. A baseline score card.** `rag eval run` produces retrieval scores (recall@k, MRR, nDCG) and answer scores (correctness, faithfulness, citation accuracy, refusal accuracy), overall and per question type, with 95% confidence intervals, logged to MLflow.

### Non-functional requirements

*   **N1. Memory.** Peak memory of any Phase 0–2 command ≤ 10 GB: one 8–9B model at 4-bit (about 6 GB including its context cache at 8,192 tokens) plus Python and the index. Checked by watching `ollama ps` and Activity Monitor during `rag eval run`.
*   **N2. Responsiveness.** CPU-heavy local steps (`ingest`, `index`) run at background priority (`taskpolicy -b`). Model jobs send one request at a time. Overnight jobs run under `caffeinate -i`, on power, with the lid open.
*   **N3. Data handling.** No API keys are needed. `.env`, `data/` and `runs/` are git-ignored. `eval/` and `corpus/` are committed because they hold hand-made data that can't be regenerated.
*   **N4. Reproducibility.** Every score is tied to a config hash, git commit, test-set version (hash of `questions.jsonl`), judge model and prompt versions, all logged to MLflow (see Tracking).

## Non-Goals

*   **Paid or cloud model APIs.** No Claude, OpenAI or other paid model API at any stage, including for grading or generating training data.
*   **Many users or high traffic.** The production phases build a service with a queue, caching and load tests, sized for a demo, not for thousands of users.
*   **Training a large language model from scratch.** Phase 4 trains a tiny model (10–20 million parameters) to learn how transformers work. Fine-tuning (Phase 6) adapts existing 2–4B models.
*   **Documents beyond the paper collection.** The system doesn't answer general-knowledge questions. A question outside the papers gets a refusal. Two later features are separate modes that `rag eval` never scores: Phase 7's web search and Phase 9's uploaded documents (kept in their own collection, never mixed into the evaluation corpus).
*   **Native Windows support.** Mac for development, Linux for CI and production. Windows users can use WSL, but it isn't tested.
*   **A polished product.** The web interface (Phase 9) exists to demonstrate and test the system.
*   **Detailed plans for Phases 3–10 in this document.** Their architecture is placed here; their implementation plans are written when Phase 2's results exist.

## Proposed Architecture

### Design principles

1.  **Core parts sit behind small interfaces.** Chunker, embedder, vector index, retriever and pipeline each have a small interface. The evaluation harness depends only on `Pipeline.answer(question)` and `Retriever.retrieve(query, k)`, so Phase 3's new retrievers, Phase 5's trained models and Phase 7's agent are evaluated without changing the harness. Phases 7 and 9 may extend these interfaces (for example with streaming or metadata filters) when those phases are designed.
2.  **Experiments are configuration, not code edits.** A YAML file in `configs/` describes one complete pipeline, **including every model name**: chunker and tokenizer, embedder model, retriever chain, number of chunks, prompt version, answer model. Its contents produce a short hash. The hash names cached outputs and MLflow runs, so any score traces back to the setup that produced it. Environment settings hold only machine-specific values: server address and file paths.
3.  **The answer model and judge are reached over the network.** They are called through the OpenAI-compatible API that Ollama serves now and vLLM serves later. Phase 1's embedder uses the same API. From Phase 5, embedders and rerankers may also run in-process (sentence-transformers) behind the same interfaces.
4.  **Long jobs are resumable batches.** Anything that calls a model over many items writes each finished item to a JSONL file as it goes. A restart skips finished items. Item keys include everything that changes the result (see Implementation 0.18).
5.  **At most one model of 4B or more in memory.** Evaluation runs in separate steps: embed all questions in one batch, generate all answers, then grade all answers. Ollama unloads each model when the next is loaded.

### Data flow

```text
 arXiv API (versioned PDFs)
    │  rag download            → corpus/papers.lock.jsonl (committed), data/raw/<id>v<N>.pdf
    ▼
 rag ingest (PyMuPDF)          → data/processed/documents-p<parser-version>.jsonl
    ▼
 rag index CONFIG
    Chunker ───────────────────► data/processed/<chunk-hash>/chunks.parquet
    ├──► Embedder ─────────────► data/processed/<chunk-hash>/<embedder>/dense/   (NumPy; Phase 3 Qdrant; Phase 9 pgvector)
    └──► BM25 (hand-written) ──► data/processed/<chunk-hash>/bm25.pkl
                         │
 question ──► Retriever ─┴─► top 20 chunks ──► top 5 ──► Generator ──► Answer
                                                          (answer model, thinking off)

 Evaluation (one large model loaded at a time):
 eval/questions.jsonl
    ├─► rag eval retrieval CONFIG ─► rankings + recall@k, MRR, nDCG    (embedder only; no generator or judge)
    └─► rag eval generate CONFIG ──► runs/<config-hash>/answers.jsonl  (embed all questions, then answer model)
                                        │
        rag eval judge CONFIG ──────────┘► runs/<config-hash>/grades-<judge>-<prompt>.jsonl  (judge model)
                                        │
        score card with 95% intervals ──► runs/<config-hash>/scorecard.md + MLflow
 rag eval run CONFIG = retrieval → generate → judge → score card → MLflow
```

### Components

**Corpus downloader.** Selects 150 papers from arXiv categories `cs.CL`, `cs.IR` and `cs.LG`, submitted between 2026-09-01 and the day the lock file is built, matching topic keywords. Candidates are ranked by cosine similarity between their title-plus-abstract embedding and the embedding of a written topic description (`corpus/topic.txt`), using the Phase 1 embedder. PDFs are downloaded in rank order, and papers over 40 pages or withdrawn are skipped, until 150 pass. Each paper is pinned to its exact arXiv version and PDF SHA-256 in `corpus/papers.lock.jsonl`, so every machine gets identical files.

**Parser.** PyMuPDF turns each PDF into pages of text in reading order and detects section headings from font size and numbering. It removes repeated headers and footers and drops the references section. Output: a `Document` with paper id, title, and pages, each tagged with its section. Tables are left as plain text until Phase 3. The parser has a version number. Changing the parser changes the output file name, and `rag eval check` re-validates every evidence quote against the new output.

**Chunker.** Interface: `chunk(document) -> list[Chunk]`. Phase 1: fixed token windows with overlap, counted with the embedding model's tokenizer. Chunk text is cut from the original text by character offsets, not decoded from tokens, so it keeps its original case and spacing. Each chunk records the pages it spans. Phase 3 adds section-aware, parent-child and contextual chunkers. A contextual chunker prepends a short model-written description of where the chunk sits in its paper before embedding, which is the "contextual retrieval" technique.

**Embedder.** Interface: `embed_documents(texts) -> array[n, dim]` and `embed_queries(texts) -> array[n, dim]`, returning vectors normalised to length 1. The embedder owns batching, normalisation and any prefixes the model needs (`nomic-embed-text` expects `search_document: ` and `search_query: `). Document embeddings are cached on disk. Question embeddings are computed in one batch per evaluation run and held in memory.

**Indexes.** Vector index: `add(ids, vectors)`, `search(vector, k) -> [(id, score)]`, `save(dir)`, `load(dir)`. Phase 1 uses a NumPy matrix searched exactly with one matrix product; 150 papers give roughly 5,000 chunks, and 5,000 × 768 dimensions is about 15 MB (record the real count in the Phase 1 report). BM25: hand-written inverted index, with the IDF and tokenisation given in the fixed parameters.

**Retriever.** Interface: `retrieve(query, k) -> list[ScoredChunk]`. Phase 1: dense and BM25 retrievers. Retrievers wrap each other: Phase 3's hybrid search merges two retrievers' lists, reranking re-orders another retriever's list, and query rewriting, multi-query and HyDE are retrievers that change the query before calling an inner retriever. Retrieval is the only extension point Phase 3 needs.

**Generator.** Fills a versioned prompt template from `prompts/` with the top 5 retrieved chunks, calls the answer model with thinking turned off, and parses the reply into answer text, citations and a refusal flag. Citations use a fixed form (`[2610.01234v1, p. 3]`, where `p.` is the 1-based PDF page; several may share one bracket, separated by `;`). Refusals use one fixed sentence. Both are checked by code, not by the judge.

**Pipeline.** Interface: `answer(question) -> Answer`. Phase 1 is retrieve-then-generate. Phase 7's agent implements the same interface. `Answer.retrieved` holds the top 20 chunks for metrics, and `Answer.context_ids` holds the 5 sent to the model.

### Evaluation design

**Terms.** The *judge* is the model that grades. A *grader* is one per-criterion prompt run on the judge. A *passage* is a randomly cut window of page text used to write questions. A *chunk* is what the chunker produces and retrieval returns.

**Test questions** live in `eval/questions.jsonl`, committed to git so every change is visible. Each question has a type, a reference answer and one or more evidence items `{paper_id, page, quote}`.

**Evidence is stored as short quotes, not chunk ids.** Chunk ids change with every chunking experiment. Quotes are capped at 50 words, so they fit inside the smallest chunk size Phase 3 will try. An evidence item counts as found at rank k when the top-k chunks from its paper together contain at least 80% of the quote's words (after the same normalisation BM25 uses). Taking the top-k chunks together means a quote split across two neighbouring chunks still counts.

**Paper split.** Before any question is written, the 150 papers are split at random (seed 0) into **100 evaluation papers** and **50 training papers**, saved as `eval/splits.json` and never changed. Every test question, hand-written or generated, takes its evidence and source passages only from evaluation papers. Retrieval always searches all 150 papers, so training papers still act as distractors. Phases 5 and 6 build their training data only from training papers, so trained models never see test evidence.

**Question sources.** 50 questions are written by the author first, 10 per type, before any generated question is seen. The rest are generated by a question-generation model from random passages cut from raw page text, never from chunks, so the test set doesn't favour any chunking. Multi-hop and comparison questions use pairs of passages. Every generated question is reviewed by the author before it can be scored.

**Order of the Phase 2 steps.** The judge must be chosen from human labels, and the labels need answers, so the steps run in this order:

1.  Write the 50 hand questions; generate, review and accept the rest.
2.  Run both baseline pipelines over **all reviewed** questions.
3.  The author labels 60 of those answers.
4.  Each candidate judge grades the same 60 answers; the one with the best kappa becomes the judge.
5.  **Closed-book filter:** the answer model and the question-generation model each answer every answerable question with no documents; the chosen judge grades those replies. A question is dropped if either model gets it correct or partially correct.
6.  The remaining questions form the scoreable set. Scores are computed on it from the answers already generated in step 2; nothing is regenerated.

If a question type ends up below its minimum, more questions of that type are generated, reviewed and filtered, using the judge already chosen.

**Grading.** One grader per criterion, each returning JSON `{reason, verdict}` through the API's structured-output option, so the reason comes before the verdict and parsing doesn't depend on free text. Scoring rules are in the fixed parameters (Implementation, 2.9). Refusal accuracy is computed by code.

**Judge validation.** 60 answers are labelled by the author before seeing any judge output, sampled with seed 0: 30 from each baseline, half with the evidence retrieved in the top 5 and half without, so the labels include both good and bad answers. For each criterion the report gives agreement, Cohen's kappa and a confusion table. A criterion with kappa below 0.6 is shown on the score card but marked "not validated", and is not used to choose between configurations.

**Statistics.** Each metric gets a 95% percentile bootstrap interval (1,000 resamples of questions, seed 0). Two configurations are compared with a paired bootstrap on the same questions. A difference counts as an improvement or regression only if its 95% interval excludes zero; otherwise it is reported as "no clear difference". With about 40 questions per type, per-type intervals are roughly ±15 points, so per-type results are read as indicative; decisions use the overall scores.

**Time budget.** Phase 0 measures tokens per second for each model on this Mac. The Phase 2 report states the hours for one full `rag eval run`. From Phase 3 on, candidates are screened with `rag eval retrieval` (minutes, no judge), and only the best two or three configurations get a full judged run.

**Tracking.** Each run logs its config, config hash, git commit (recorded automatically by MLflow), test-set version, judge model, prompt versions and every metric to MLflow, using a local SQLite file (`mlflow.db`) with no server. Per-question results are attached as a CSV.

### Running on the Mac

*   Ollama runs natively (so it can use the Apple GPU) with `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m` and `OLLAMA_CONTEXT_LENGTH=8192`. The client warns when a prompt uses more than 90% of the context length.
*   No containers are needed in Phases 0–2; OrbStack arrives with Qdrant in Phase 3.
*   `make` targets apply the N2 rules: `taskpolicy -b` for `ingest` and `index`, `caffeinate -i` for overnight model jobs.

### Testing and portability

*   **Unit tests never call a real model.** `FakeLLM` returns scripted replies, and `FakeEmbedder` returns deterministic vectors derived from a SHA-256 of each text.
*   **A tiny fixture corpus** (3 generated PDFs and 10 questions) lets CI run ingest → index → retrieve → retrieval metrics end to end with no model server. The tokenizer file is committed to the repo, so CI needs no network.
*   **GitHub Actions on Ubuntu** runs lint, format check and tests with coverage on every push. Any tested code path that depends on macOS fails there.

### How later phases fit

| Phase | What it adds | Where it plugs in |
|---|---|---|
| 3. Retrieval research | Qdrant, hybrid search (RRF), reranker, new chunkers, contextual chunks, query rewriting / HyDE, table chunks; PyTorch and `device.py` (cuda → mps → cpu) arrive for the in-process reranker, as optional dependency groups so CI stays light | New Chunker, Vector index and Retriever implementations; screened with `rag eval retrieval` |
| 4. Model internals | BPE tokenizer, tiny GPT, contrastive loss; MLX | Separate package `llm_from_scratch/`, sharing nothing with the RAG code on purpose (it keeps its own copy of the device helper) |
| 5. Train retrieval models | Fine-tuned embedder and reranker, trained only on the 50 training papers (`eval/splits.json`) | In-process Embedder and a reranking Retriever |
| 6. Fine-tune the answer model | LoRA (PEFT and MLX), DPO | A new model name in a new config; served by Ollama or vLLM |
| 7. Agentic RAG | Agent loop, then LangGraph | Implements `answer(question)`; may extend the interface for memory |
| 8. Multi-agent + MCP | Research team, MCP server | MCP server exposes the Retriever and paper lookup as tools |
| 9. Production | FastAPI, Postgres/pgvector, Redis, Next.js, Langfuse; poisoned-PDF test; CI retrieval gate with cached embeddings | Wraps the Pipeline; pgvector is another Vector index; may add streaming and filters |
| 10. Deploy | Terraform, Oracle VM, vLLM | Per-role server addresses if needed |

### Repository layout

```text
rag-project/
├── pyproject.toml, uv.lock, .python-version (3.12), .env.example, Makefile, README.md
├── .github/workflows/ci.yml
├── .pre-commit-config.yaml
├── assets/tokenizers/nomic-embed-text-v1.5.json      committed tokenizer
├── configs/   baseline_dense.yaml, baseline_bm25.yaml, eval.yaml
├── corpus/    topic.txt, papers.lock.jsonl           committed
├── docs/      setup-mac.md, Modelfile.qwen4b.template, designs/
├── prompts/   answer_v1.txt, qgen_*_v1.txt, closed_book_v1.txt, judge_*_v1.txt
├── eval/      README.md, splits.json, questions.jsonl, staging/generated.jsonl, human_labels.jsonl   committed
├── src/rag/
│   ├── __init__.py, settings.py, types.py, config.py, llm.py, batch.py, pipeline.py, cli.py
│   ├── corpus/      __init__.py, download.py, parse.py
│   ├── chunking/    __init__.py, base.py, fixed.py
│   ├── embedding/   __init__.py, base.py, ollama.py, cache.py
│   ├── index/       __init__.py, base.py, numpy_index.py, bm25.py, stopwords.txt, chunk_store.py, build.py
│   ├── retrieval/   __init__.py, base.py, dense.py, sparse.py
│   ├── generation/  __init__.py, generator.py, citations.py
│   └── eval/        __init__.py, dataset.py, check.py, passages.py, generate_questions.py,
│                    review.py, review_tui.py, matching.py, run.py, retrieval_metrics.py,
│                    closed_book.py, judge.py, scoring.py, select_judge.py, stats.py,
│                    scorecard.py, tracking.py, compare.py, ragas_check.py
├── data/  runs/  mlflow.db  mlruns/                  git-ignored
├── reports/  notes/
└── tests/     conftest.py, test_*.py, fixtures/
```

## Risks & Mitigations

| Risk | Effect | Mitigation | Where |
|---|---|---|---|
| **Qwen "thinking" output.** Qwen3.5 writes `<think>…</think>` reasoning before its answer by default. | Breaks citation, refusal and verdict parsing; uses up the token limit. | Thinking is turned off in every request, and `LLMClient.chat` also strips any reasoning text. The Phase 0 smoke test fails if reasoning text appears. | 0.17, 0.25 |
| **Silent prompt truncation.** Ollama cuts prompts longer than its context length without an error. | The judge grades partial evidence. | `OLLAMA_CONTEXT_LENGTH=8192` server-wide; the client warns above 90% use. | 0.9, 0.17 |
| **Judge self-preference.** Qwen-family judges may favour answers from the Qwen answer model. | Inflated answer scores. | At least one non-Qwen judge candidate; the kappa gate against human labels (G10). | 2.11 |
| **The test set shrinks below target** after review and the closed-book filter. | G9 not met. | About 2× over-generation; `rag eval check` reports per-type counts; top-up generation per type (Evaluation design). | 2.5, 2.4 |
| **Wrong evidence threshold.** 80% word coverage may be too loose or too strict. | Retrieval metrics are wrong. | Hand-check on 30 question-chunk pairs: pass if the rule agrees with the author on at least 27; otherwise move the threshold by 5 points and re-check. | 2.6 |
| **Heat and run time** on a fanless laptop. | Evaluation takes many nights; slower runs when hot. | Tokens per second measured in Phase 0; retrieval-only screening; full judged runs only for finalists. | Time budget |
| **arXiv revisions.** A new paper version changes text and page numbers. | Evidence and citations break. | Versioned PDF URLs and SHA-256 in the lock file. | 0.21 |
| **The GGUF import fails** (Qwen3.5 is a new architecture), or a fresh Mac doesn't have the OpenWhispr file. | No answer model. | Fall back to `ollama pull qwen3.5:4b`. | 0.9 |
| **Poor PDF text** (two-column layouts, tables). | Retrieval misses text that was extracted badly. | Reading-order extraction; a 10-paper spot check in the Phase 1 report; table handling in Phase 3. | 1.1, 1.13 |
| **Paraphrased refusals.** The 4B model says "not found" in its own words. | Refusal accuracy is understated. | The score card counts uncited, non-standard answers; the Phase 2 report reviews them. | 2.13 |
| **Later-phase risks:** prompt injection from PDF text, free tiers disappearing, Ollama/vLLM differences. | — | Owned by the Phase 9 and 10 designs; the roadmap's Phase 9 includes a poisoned-PDF test. | ROADMAP |

## Alternatives Considered

### Alternative A: Use a paid frontier model API (Claude) for grading, synthetic data and distillation

*   **Pros**: A stronger judge needing less validation. Faster test-set and training-data generation. Larger distillation gains for the small model.
*   **Cons**: About $30–60 over the project, above the budget. A strong model can hide weak retrieval.
*   **Reason for Rejection**: Rejected by author: the cost exceeds the $10 limit, and the project's purpose is to get good results from small local models. The weaker judge is handled by the kappa gate (G10) and by relying on retrieval metrics, which need no judge, wherever possible.

### Alternative B: Build on MLX only (Mac-native stack)

*   **Pros**: Often the fastest way to run and fine-tune models on Apple Silicon.
*   **Cons**: Runs only on Apple Silicon, so nothing transfers to Linux servers or NVIDIA GPUs, where PyTorch, Transformers, PEFT, TRL and vLLM are used.
*   **Reason for Rejection**: Rejected by author: the code must run unchanged on Linux. MLX is kept as a comparison path in Phases 4 and 6.

### Alternative C: Start with LangChain or LlamaIndex from Phase 1

*   **Pros**: A working RAG app in far fewer lines.
*   **Cons**: The framework hides chunking, scoring and prompt assembly, so when retrieval fails the cause isn't visible.
*   **Reason for Rejection**: Rejected by author: hidden retrieval logic defeats the learning goal. Frameworks arrive once their internals are understood: a time-boxed LangChain/LlamaIndex rebuild of the best Phase 3 pipeline at the start of Phase 7, then LangGraph after a hand-written agent loop.

### Alternative D: Use a vector database (Chroma) from Phase 1

*   **Pros**: Persistence and filtering out of the box.
*   **Cons**: Hides how vector search works. At roughly 5,000 chunks, exact search with one NumPy matrix product needs no database.
*   **Reason for Rejection**: Rejected by author: Qdrant arrives in Phase 3 and pgvector in Phase 9, compared against the NumPy baseline.

### Alternative E: Use well-known, older research papers as the corpus

*   **Pros**: Easy to write and check questions.
*   **Cons**: Models can answer from memory, which hides retrieval failures and makes comparisons unreliable.
*   **Reason for Rejection**: Rejected by author: the corpus is September–November 2026 papers, plus the closed-book filter.

### Alternative F: A 300-paper corpus

*   **Pros**: More near-duplicate papers, so retrieval is harder and gains are easier to see.
*   **Cons**: Every overnight model job (contextual chunks, question generation) and every re-index takes twice as long on a fanless laptop.
*   **Reason for Rejection**: Rejected by author: 150 papers keeps run times manageable. The corpus can grow if results show it's too easy.

### Alternative G: Deploy to AWS

*   **Pros**: The cloud the author already knows (from AWS CDK work).
*   **Cons**: Free credits are only for new customers, and the author has had an account; running costs about $20–60 a month.
*   **Reason for Rejection**: Rejected by author: cost. Phase 10 uses an Oracle Cloud Always Free VM provisioned with Terraform, a skill that carries over to AWS.

### Alternative H: Docker Desktop for containers

*   **Pros**: The default, most widely documented option.
*   **Cons**: Uses more memory and battery than lighter options on a 16 GB laptop.
*   **Reason for Rejection**: Rejected by author: OrbStack or Colima, with container memory capped at about 4 GB, run the same Linux images.

### Alternative J: Ragas as the main grading tool

*   **Pros**: Standard, documented metrics (faithfulness, answer correctness), familiar to other engineers.
*   **Cons**: Its prompts are written for strong models and often fail to parse with small local ones. Its scores are continuous and hard to compare with human labels. It pulls in a large dependency tree (LangChain-family packages) against G8 and fast CI installs. Validating against human labels already measures judge quality directly.
*   **Reason for Rejection**: Rejected by author: the project uses its own single-criterion graders, validated by kappa. Ragas is an optional dependency group used once in Phase 2 as a cross-check.

## Open Questions

*   **Which judge model?** Decided by measurement in Phase 2 (Evaluation design, step 4). If no candidate reaches kappa 0.6 on a criterion, that criterion is reported but not used for decisions, and comparisons rely on the validated criteria and retrieval metrics.
*   **Python 3.12 support for PyTorch (Phase 3) and MLX (Phase 4) on this Mac.** Checked when each is installed.

## Future Improvements

*   **Exact-match scoring** for single-fact and table/number questions through a short `canonical_answer` field, reducing reliance on the judge for half the test set.
*   **Majority vote across judges**, if no single judge passes the kappa gate.
*   **Structured JSON output for answers**, if paraphrased refusals turn out to be common (measure its effect on answer quality first).
*   **Thermal-aware pacing** of batch jobs.
*   **Per-role server addresses** (Phase 10) and **cached embeddings for a CI retrieval gate** (Phase 9).

--------------------------------------------------------------------------------

## Detailed Implementation Plan (Phases 0–2)

Steps are listed approximately in build order; the Phase 2 run order is fixed in the Evaluation design. The plan fixes interfaces, data formats and every number that affects results. Mechanics that don't affect results (batch sizes, progress output, key bindings, algorithms for exact top-k) are left to the implementer.

### Fixed parameters

| Parameter | Value | Where it's set |
|---|---|---|
| Python | 3.12 (`requires-python = ">=3.12,<3.13"`) | `.python-version`, `pyproject.toml` |
| Answer model | Qwen3.5 4B Q4_K_M: imported from the existing GGUF as `qwen3.5-4b`, or `ollama pull qwen3.5:4b` | `configs/baseline_*.yaml` |
| Thinking | Off in every request; reasoning text stripped from replies | `src/rag/llm.py` |
| Sampling | temperature 0, seed 0 | `src/rag/llm.py` defaults |
| Context length | 8,192 tokens (`OLLAMA_CONTEXT_LENGTH`) | `docs/setup-mac.md`, `.env` `LLM_CONTEXT_LENGTH` |
| Embedding model | `nomic-embed-text` via Ollama, with prefixes `search_document: ` / `search_query: ` (per its model card) | `configs/baseline_*.yaml`, `embedding/ollama.py` |
| Tokenizer | `nomic-ai/nomic-embed-text-v1.5`, committed as `assets/tokenizers/nomic-embed-text-v1.5.json`, truncation off | `configs/baseline_*.yaml` |
| Chunking (baseline) | 512-token windows, 64 overlap (each window starts 448 tokens after the last) | `configs/baseline_*.yaml` |
| Chunks retrieved / sent | k = 20 retrieved (stored for metrics); top_n = 5 sent to the answer model | `configs/baseline_*.yaml` |
| BM25 | k1 = 1.5, b = 0.75; IDF = ln(1 + (N − n + 0.5)/(n + 0.5)); tokens = lowercase runs of letters and digits; stop words from `index/stopwords.txt` | `src/rag/index/bm25.py` |
| Corpus query | `cs.CL OR cs.IR OR cs.LG`; submitted 2026-09-01 to lock-build date; keywords in title or abstract: retrieval, retrieval-augmented, RAG, rerank, embedding, agent, tool use, evaluation; sorted by relevance; at most 2,000 candidates | `src/rag/corpus/download.py` |
| Corpus filter | ≤ 40 PDF pages; not withdrawn (comment contains "withdrawn" or no PDF); 150 papers | `src/rag/corpus/download.py` |
| arXiv | `https://export.arxiv.org/api/query`, 100 results per page, 3 seconds between requests; PDFs from `https://arxiv.org/pdf/<id>v<N>` | `src/rag/corpus/download.py` |
| Evidence quotes | ≤ 50 words; found at rank k when the top-k chunks from the evidence paper together contain ≥ 80% of the quote's words | `src/rag/eval/matching.py` |
| Retrieval metrics | full recall@1/5/10/20; MRR@10; nDCG@10 (definitions in 2.8) | `src/rag/eval/retrieval_metrics.py` |
| Test set | ≥ 200 scoreable: single 70, multi-hop 40, table 30, comparison 30, unanswerable 30; 50 hand-written (10 per type) | `eval/README.md` |
| Judge gate | Cohen's kappa ≥ 0.6 per criterion, unweighted, on binary verdicts; 60 labels, seed 0 | `src/rag/eval/select_judge.py` |
| Bootstrap | percentile, 1,000 resamples, seed 0, 95% | `src/rag/eval/stats.py` |
| MLflow | tracking URI `sqlite:///mlflow.db`; UI on port 5001 (macOS uses 5000 for AirPlay) | `.env`, `Makefile` |

### CLI

| Command | Does | Library function | Reads → writes |
|---|---|---|---|
| `rag chat PROMPT [--model M]` | Phase 0 smoke test: one reply, tokens per second, check for thinking text | `llm.LLMClient.chat` | — |
| `rag download [--rebuild-lock]` | Select (only if no lock or `--rebuild-lock`), download, verify | `corpus.download.run` | lock → `data/raw/` |
| `rag ingest` | Parse all PDFs | `corpus.parse.parse_all` | `data/raw/` → `documents-p<v>.jsonl` |
| `rag index CONFIG` | Chunk, embed, build both indexes | `index.build.build_indexes` | documents → `data/processed/<chunk-hash>/…` |
| `rag ask [--config C] QUESTION` | Answer one question (default `configs/baseline_dense.yaml`); prints answer, citations, the 5 chunk ids, latency | `pipeline.build_pipeline(...).answer` | indexes → stdout |
| `rag eval sample-passages --n N --seed S` | Cut random passages | `eval.passages.sample_passages` | documents → `runs/eval/passages.jsonl` |
| `rag eval generate-questions --type T --n N` | Generate candidate questions | `eval.generate_questions.run` | passages → `eval/staging/generated.jsonl` |
| `rag eval check` | Validate schemas, qid uniqueness, quotes against current parse, quote length; per-type counts | `eval.check.run` | `eval/*.jsonl` → stdout (non-zero exit on error) |
| `rag eval review questions` / `answers --config C` | Step through items, record verdicts | `eval.review_tui.run` | staging → `questions.jsonl`; answers → `human_labels.jsonl` |
| `rag eval retrieval CONFIG` | Retrieve and score; no generator | `eval.run.retrieval_eval` | questions → `runs/<hash>/rankings.jsonl` + metrics |
| `rag eval generate CONFIG` | Answer all reviewed questions | `eval.run.generate_answers` | → `runs/<hash>/answers.jsonl` |
| `rag eval select-judge` | Grade the 60 labelled answers with each candidate; report kappa; print the winner | `eval.select_judge.run` | labels → `runs/eval/judge_selection.md` |
| `rag eval closed-book` | Closed-book replies from both models, graded by the judge | `eval.closed_book.run` | → `questions.jsonl` (`closed_book_correct`) |
| `rag eval judge CONFIG [--judge-model M]` | Grade a run (default: `judge_model` in `configs/eval.yaml`) | `eval.judge.grade_run` | answers → `grades-<judge>-<prompt>.jsonl` |
| `rag eval run CONFIG` | retrieval → generate → judge → score card → MLflow | `eval.run.full_run` | all of the above + `scorecard.md` |
| `rag eval compare A B` | Paired differences with intervals | `eval.compare.compare` | two runs → stdout |
| `rag eval ragas CONFIG` | Optional Ragas cross-check | `eval.ragas_check.run` | one run → `runs/<hash>/ragas.md` |

### Phase 0: Setup

#### 0.1 `pyproject.toml` (Create)

*   **Type / Scope**: Project and dependency configuration (uv).
*   **Proposed Changes**:
    *   Build backend `hatchling`; package `rag` from `src/`; console script `rag = rag.cli:app`; `requires-python = ">=3.12,<3.13"`.
    *   Runtime: `openai`, `pydantic`, `pydantic-settings`, `typer`, `pyyaml`, `numpy`, `pandas`, `pyarrow`, `pymupdf`, `tokenizers`, `mlflow-skinny`, `httpx`, `feedparser`.
    *   Dev group: `pytest`, `pytest-cov`, `ruff`, `pre-commit`, `scikit-learn` (reference kappa in tests only).
    *   Optional group `ragas`: `ragas`, pinned in `uv.lock` when first installed in Phase 2. Not installed in CI.
    *   Ruff: defaults plus import sorting, line length 100. PyTorch is not added until Phase 3 (an optional dependency group, with `device.py`, for the in-process reranker); MLX not until Phase 4.

#### 0.2 `.python-version` (Create)

*   **Type / Scope**: uv Python pin.
*   **Proposed Changes**: `3.12`. The system Python is 3.15, which PyTorch and MLX don't support yet.

#### 0.3 `uv.lock` (Create, generated)

*   **Type / Scope**: Lock file.
*   **Proposed Changes**: Generated by `uv lock`, committed, so the Mac and CI install identical versions.

#### 0.4 `.gitignore` (Create)

*   **Type / Scope**: Git configuration.
*   **Proposed Changes**: Ignore `.env`, `.venv/`, `data/`, `runs/`, `mlruns/`, `mlartifacts/`, `mlflow.db`, `docs/Modelfile.qwen4b` (the filled-in copy), `__pycache__/`, `.coverage`, `.DS_Store`. Keep `eval/`, `corpus/`, `configs/`, `prompts/`, `assets/`.

#### 0.5 `.env.example` (Create)

*   **Type / Scope**: Settings template.
*   **Proposed Changes**: Machine-specific values only: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama` (the client requires a value; Ollama ignores it), `LLM_CONTEXT_LENGTH=8192`, `DATA_DIR=data`, `RUNS_DIR=runs`, `MLFLOW_TRACKING_URI=sqlite:///mlflow.db`. Paths are relative to the repository root. No model names.

#### 0.6 `Makefile` (Create)

*   **Type / Scope**: Task runner.
*   **Proposed Changes**:
    *   `setup` (uv sync, pre-commit install).
    *   `ollama-env` (installs `docs/ollama/com.rag.ollama.plist.template` as a user LaunchAgent with the Ollama settings built in, replacing Homebrew's `brew services` agent, and restarts the server; settings survive reboots). `ollama-status` shows the running server's settings.
    *   `ollama-import GGUF=<path>` (fills the Modelfile template and runs `ollama create`).
    *   `lint`, `test`, `mlflow-ui` (`uvx mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`).
    *   `download`.
    *   `ingest` and `index CONFIG=…` (both under `taskpolicy -b`).
    *   `ask Q=… [CONFIG=…]`.
    *   `eval-run CONFIG=…`, `qgen TYPE=… N=…` and `closed-book` (all under `caffeinate -i`).

#### 0.7 `.pre-commit-config.yaml` (Create)

*   **Type / Scope**: Git hooks.
*   **Proposed Changes**: `ruff` and `ruff-format`; `check-added-large-files --maxkb=5120` from `pre-commit-hooks`; a local `language: fail` hook matching `^\.env$` to block committing `.env`.

#### 0.8 `.github/workflows/ci.yml` (Create)

*   **Type / Scope**: CI on Ubuntu.
*   **Proposed Changes**: On push and pull request: install uv; `uv sync --locked` (without the `ragas` group; fails the build if `uv.lock` is out of date with `pyproject.toml`); `uv run ruff check`; `uv run ruff format --check`; `uv run pytest --cov=src/rag --cov-fail-under=80`. No model server. Timeout 15 minutes.

#### 0.9 `docs/setup-mac.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: Setup steps:
    1.  `brew install ollama` (the command-line formula, not the app). Do not use `brew services` for it.
    2.  `make ollama-env` installs a LaunchAgent that runs `ollama serve` at login with `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m`, `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`. The settings live in the plist, so they survive reboots; re-run only after changing the template. (Chosen over `launchctl setenv`, which is lost on reboot while Homebrew's agent silently restarts Ollama on defaults.)
    3.  Answer model: if OpenWhispr's GGUF is present (`~/.cache/openwhispr/models/Qwen_Qwen3.5-4B-Q4_K_M.gguf`, downloaded by the OpenWhispr dictation app), run `make ollama-import GGUF=<that path>`. Ollama copies it (about 3 GB more disk) and OpenWhispr's file is untouched. Otherwise, or if the import fails, run `ollama pull qwen3.5:4b` and use that name in the configs.
    4.  `ollama pull nomic-embed-text`.
    5.  `make setup && make test`.
    6.  `rag chat "Say hello in five words."`: it passes if the reply is non-empty and contains no reasoning text. It also prints tokens per second; record that in `reports/phase0.md`.
    7.  Notes on N2: what `taskpolicy` and `caffeinate` each do, and to keep the lid open and the charger connected overnight.

#### 0.10 `docs/Modelfile.qwen4b.template` (Create)

*   **Type / Scope**: Ollama model definition template.
*   **Proposed Changes**: `FROM {{GGUF_PATH}}`, `PARAMETER num_ctx 8192`, `PARAMETER temperature 0`. The GGUF's built-in chat template is used. `make ollama-import` writes the filled copy (git-ignored). If the smoke test fails, the fallback is `ollama pull`, not a hand-written template.

#### 0.11 `README.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: What the project is; links to `ROADMAP.md` and `docs/designs/local-rag-system.md`; quick start pointing to `docs/setup-mac.md`; the CLI table.

#### 0.12 `src/rag/__init__.py` and each sub-package's `__init__.py` (Create)

*   **Type / Scope**: Package markers for `rag`, `rag.corpus`, `rag.chunking`, `rag.embedding`, `rag.index`, `rag.retrieval`, `rag.generation`, `rag.eval`.
*   **Proposed Changes**: Version string in the top-level package; the others are empty.

#### 0.13 `src/rag/settings.py` (Create)

*   **Type / Scope**: Environment settings.
*   **Proposed Changes**: `Settings` (pydantic-settings) with the `.env.example` fields. All have the defaults shown there, so nothing is required. Paths are resolved against the repository root. `get_settings()` is a cached accessor. An invalid value fails at startup, naming the variable.

#### 0.14 `src/rag/types.py` (Create)

*   **Type / Scope**: Shared data models (Pydantic).
*   **Proposed Changes**:
    *   `Paper`: `id` (versioned, e.g. `2610.01234v1`), `title`, `authors`, `submitted`, `categories`, `abstract`, `pdf_path`, `sha256`.
    *   `Page`: `number` (1-based), `text`, `section`.
    *   `Document`: `paper`, `pages`, `parser_version`.
    *   `Chunk`: `id`, `paper_id`, `text`, `char_start`, `char_end`, `page_start`, `page_end`, `section`, `n_tokens`. Chunk id = first 16 hex characters of SHA-256 over `paper_id`, `char_start` and the chunk-config hash.
    *   `ScoredChunk`: `chunk`, `score`, `retriever`.
    *   `Citation`: `paper_id`, `page`.
    *   `ChatResult`: `text`, `prompt_tokens`, `completion_tokens`, `latency_ms`.
    *   `Answer`: `question`, `text`, `citations`, `refused`, `retrieved` (top k), `context_ids` (top_n), `latency_ms`, `prompt_tokens`, `completion_tokens`, `config_hash`.

#### 0.15 `src/rag/config.py` (Create)

*   **Type / Scope**: Experiment config models.
*   **Proposed Changes**:
    *   `PipelineConfig` with:
        *   `ChunkerConfig`: `kind: "fixed"`, `size`, `overlap`, `tokenizer` (path to the tokenizer file).
        *   `EmbedderConfig`: `kind: "ollama"`, `model`.
        *   `RetrieverConfig`: `kind: "dense" | "bm25"`, `k`.
        *   `GeneratorConfig`: `prompt`, `model`, `top_n`, `max_tokens`.
    *   `EvalConfig`: `qgen_model`, `judge_candidates: list[str]`, `judge_model: str | None`, `qgen_prompt_version`, `judge_prompt_version`, `seed`.
    *   Both reject unknown keys.
    *   `load_config(path)`.
    *   `config_hash(cfg)` = first 10 hex characters of SHA-256 over `json.dumps(cfg.model_dump(), sort_keys=True)`.
    *   `chunk_config_hash(cfg)` covers the chunker section plus `PARSER_VERSION` (from `corpus/parse.py`), so a parser change never reuses old chunks or embeddings.

#### 0.16 `src/rag/llm.py` (Create)

*   **Type / Scope**: Model client.
*   **Proposed Changes**:
    *   `LLMClient(settings)` wraps `openai.OpenAI(base_url, api_key, max_retries=3, timeout=600)` and uses the SDK's built-in retries.
    *   `chat(messages, model, temperature=0, seed=0, max_tokens=1024, json_schema=None) -> ChatResult`:
        *   Turns thinking off with the option Ollama supports through its OpenAI-compatible API, confirmed by the Phase 0 smoke test.
        *   Strips any `<think>…</think>` block and ignores any separate reasoning field.
        *   When `json_schema` is given, passes it as `response_format`.
        *   Logs a warning when `prompt_tokens` > 0.9 × `LLM_CONTEXT_LENGTH`.
    *   `embed(texts, model) -> np.ndarray` returns raw vectors; batching and normalisation belong to the Embedder.
    *   A `ChatClient` protocol lets tests substitute `FakeLLM`.

#### 0.17 `src/rag/embedding/base.py` and `src/rag/embedding/ollama.py` (Create)

*   **Type / Scope**: Embedder interface and Ollama implementation. These are built in Phase 0 because corpus selection needs them.
*   **Proposed Changes**: `Embedder` protocol: `embed_documents(texts)`, `embed_queries(texts)`, `name`. `OllamaEmbedder(client, model)` adds the nomic prefixes, sends batches, and normalises vectors to length 1.

#### 0.18 `src/rag/batch.py` (Create)

*   **Type / Scope**: Resumable batch runner.
*   **Proposed Changes**:
    *   `run_batch(items, key_fn, work_fn, out_path)`.
    *   Line format: `{"key": str, "ok": bool, "result": object | null, "error": str | null, "ts": ISO-8601}`.
    *   On start, read `out_path`. If the last line is incomplete or invalid JSON, ignore it with a warning. The last line per key wins. Skip keys whose last line has `ok: true`; retry the rest.
    *   One item at a time. A failing item writes `ok: false` and the run continues.
    *   Ctrl-C finishes the current item, flushes, and exits with code 130.
    *   Warn when the file contains keys that aren't in the current item set.
    *   Callers build keys that include everything that changes the result:
        *   answers: SHA-256 of qid + question text + config hash;
        *   grades: answer key + judge model + judge prompt version;
        *   closed-book: qid + question text + model.

#### 0.19 `src/rag/cli.py` (Create)

*   **Type / Scope**: Typer CLI.
*   **Proposed Changes**: The commands in the CLI table, each a thin wrapper around the listed library function. Phase 0 adds `chat` and `download`; later steps add the rest.

#### 0.20 `corpus/topic.txt` (Create)

*   **Type / Scope**: Corpus selection input.
*   **Proposed Changes**: One paragraph describing the topic: retrieval-augmented generation, dense and sparse retrieval, reranking, embedding models, LLM agents and tool use, evaluation of LLM systems.

#### 0.21 `src/rag/corpus/download.py` (Create)

*   **Type / Scope**: arXiv client and selection.
*   **Proposed Changes**:
    *   `fetch_candidates()`: pages through the API using the query, sort, page size, delay and cap in Fixed parameters. Retries an empty or failed page up to 3 times.
    *   `rank_candidates(candidates, topic_text, embedder)`: embeds title + abstract as documents and the topic as a query, then sorts by cosine similarity.
    *   `select_and_download(ranked, n=150)`: in rank order, skips withdrawn papers and downloads the versioned PDF. It counts pages with PyMuPDF and deletes and skips PDFs over 40 pages, recording SHA-256, until 150 pass.
    *   Writes `corpus/papers.lock.jsonl`.
    *   `run(rebuild_lock=False)`: if the lock exists and `rebuild_lock` is false, it only downloads missing PDFs and verifies every SHA-256, failing on a mismatch.

#### 0.22 `corpus/papers.lock.jsonl` (Create, generated)

*   **Type / Scope**: Committed paper list.
*   **Proposed Changes**: One line per paper: versioned id, title, authors, categories, abstract, submitted date, pages, similarity score, SHA-256. The abstract is needed later to pair similar papers for comparison questions (2.4).

#### 0.23 `assets/tokenizers/nomic-embed-text-v1.5.json` (Create)

*   **Type / Scope**: Committed tokenizer (Apache-2.0).
*   **Proposed Changes**: `tokenizer.json` from `nomic-ai/nomic-embed-text-v1.5`, downloaded once and committed, so chunking and CI need no network.

#### 0.24 `tests/conftest.py` (Create)

*   **Type / Scope**: Test fixtures.
*   **Proposed Changes**:
    *   `FakeLLM`: scripted replies matched by a prompt substring; records calls; can emit reasoning text to test stripping.
    *   `FakeEmbedder`: unit vectors from a generator seeded by the SHA-256 of each text.
    *   `tmp_settings`: all paths and the MLflow URI point to a temporary folder.

#### 0.25 `tests/test_config.py`, `test_batch.py`, `test_settings.py`, `test_llm.py`, `test_download.py`, `test_embedding.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   **Config:** unknown keys rejected; hash unchanged by key order; changing the retriever leaves the chunk hash unchanged.
    *   **Batch:**
        *   resumes without redoing finished items;
        *   retries failed ones;
        *   ignores a truncated last line;
        *   the last line per key wins;
        *   warns about orphaned keys.
    *   **Settings:** an invalid value names the variable.
    *   **LLM:** reasoning text is stripped; a warning fires near the context limit (using a fake transport).
    *   **Download:** ranking order; refill past rejected papers; lock-file reuse; SHA-256 mismatch fails (HTTP mocked).
    *   **Embedding:** prefixes applied; vectors normalised.

### Phase 1: RAG from first principles

#### 1.1 `src/rag/corpus/parse.py` (Create)

*   **Type / Scope**: PDF parsing.
*   **Proposed Changes**:
    *   `PARSER_VERSION = 1`. `parse_pdf(path, paper) -> Document`.
    *   Page text in reading order (`sort=True`), with PyMuPDF's de-hyphenation flag.
    *   Drops repeated headers and footers: lines that appear, after replacing digits with `#`, on more than half the pages.
    *   Detects headings: a larger font than the page's body text, or a numbered pattern (`1 Introduction`, `3.2 Results`).
    *   Stops at a `References` or `Bibliography` heading.
    *   `parse_all()` writes `data/processed/documents-p<PARSER_VERSION>.jsonl`.

#### 1.2 `src/rag/chunking/base.py` and `src/rag/chunking/fixed.py` (Create)

*   **Type / Scope**: Chunker interface and baseline.
*   **Proposed Changes**:
    *   `Chunker` protocol.
    *   `FixedTokenChunker(size, overlap, tokenizer_path)`:
        *   loads the tokenizer with truncation off;
        *   tokenises each document's joined page text with character offsets;
        *   makes windows of `size` tokens, each starting `size − overlap` tokens after the previous;
        *   cuts the chunk text from the original string using the window's first and last character offsets;
        *   maps offsets to page and section.
    *   Writes `data/processed/<chunk-hash>/chunks.parquet`.

#### 1.3 `src/rag/embedding/cache.py` (Create)

*   **Type / Scope**: Document-embedding cache.
*   **Proposed Changes**: Stores `vectors.npy` and `ids.json` under `data/processed/<chunk-hash>/<embedder-name>/dense/`, and reuses them only when the ids match exactly. `QueryBatch`: embeds a list of questions once and serves them from memory during a run.

#### 1.4 `src/rag/index/base.py`, `numpy_index.py`, `bm25.py`, `stopwords.txt` (Create)

*   **Type / Scope**: Search indexes written from scratch.
*   **Proposed Changes**: `VectorIndex` protocol (`add`, `search`, `save`, `load`). `NumpyIndex` does exact cosine search on normalised vectors; k is capped at the number of rows. `BM25Index` uses the formula, tokeniser and stop words from Fixed parameters, saved with pickle. `stopwords.txt` is a committed English stop-word list.

#### 1.5 `src/rag/index/chunk_store.py` and `src/rag/index/build.py` (Create)

*   **Type / Scope**: Chunk lookup and index building.
*   **Proposed Changes**: `ChunkStore` loads `chunks.parquet` once and looks chunks up by id. `build_indexes(config)`: loads documents, chunks them (skipped if the chunk file exists), embeds the chunks through the cache, then builds and saves the NumPy index and BM25 (`data/processed/<chunk-hash>/bm25.pkl`).

#### 1.6 `src/rag/retrieval/base.py`, `dense.py`, `sparse.py` (Create)

*   **Type / Scope**: Retrievers.
*   **Proposed Changes**: `Retriever` protocol. `DenseRetriever(embedder, index, store)` uses `embed_queries`. `BM25Retriever(index, store)`. `build_retriever(config)` factory.

#### 1.7 `prompts/answer_v1.txt` (Create)

*   **Type / Scope**: Prompt template.
*   **Proposed Changes**:
    *   Answer only from the numbered chunks.
    *   Cite every claim as `[<paper_id>, p. <page>]`; several citations may be combined as `[a, p. 3; b, p. 5]`.
    *   If the chunks don't contain the answer, reply exactly `The provided papers do not contain the answer.`
    *   Keep the answer under 200 words.
    *   Chunks are listed with paper id, title, section and pages.
    *   Prompts are never edited in place: changes go into `answer_v2.txt`.

#### 1.8 `src/rag/generation/generator.py` and `citations.py` (Create)

*   **Type / Scope**: Answer generation and parsing.
*   **Proposed Changes**: `Generator(client, prompt, model, top_n, max_tokens)`. `parse_citations(text)` handles versioned ids and `;`-separated groups. `is_refusal(text)`: the fixed sentence, ignoring case and punctuation.

#### 1.9 `src/rag/pipeline.py` (Create)

*   **Type / Scope**: Pipeline.
*   **Proposed Changes**: `Pipeline` protocol. `RetrieveThenGenerate` retrieves k, sends the top_n, and fills every `Answer` field. `build_pipeline(config_path)`.

#### 1.10 `configs/baseline_dense.yaml`, `configs/baseline_bm25.yaml`, `configs/eval.yaml` (Create)

*   **Type / Scope**: Experiment configs.
*   **Proposed Changes**:
    *   Both baselines: `chunker: {kind: fixed, size: 512, overlap: 64, tokenizer: assets/tokenizers/nomic-embed-text-v1.5.json}`, `embedder: {kind: ollama, model: nomic-embed-text}`, `retriever: {kind: dense|bm25, k: 20}`, `generator: {prompt: answer_v1, model: qwen3.5-4b, top_n: 5, max_tokens: 1024}`.
    *   `eval.yaml`: `qgen_model` (the 8–9B candidate pulled first), `judge_candidates` (2–3 models of ≤ 9B at 4-bit, at least one not from the Qwen family), `judge_model: null` until `select-judge` runs, `qgen_prompt_version: v1`, `judge_prompt_version: v1`, `seed: 0`.

#### 1.11 `tests/fixtures/make_fixtures.py`, `tests/fixtures/*.pdf`, `tests/fixtures/questions.jsonl` (Create)

*   **Type / Scope**: Test data.
*   **Proposed Changes**: The script generates `paper_a.pdf`, `paper_b.pdf` and `paper_c.pdf` with PyMuPDF (2–3 pages, numbered sections, one table, a references section, a footer with page numbers), plus 10 questions with evidence, in the real schema. The PDFs are generated, not copied, to avoid licence questions.

#### 1.12 `tests/test_parse.py`, `test_chunking.py`, `test_bm25.py`, `test_numpy_index.py`, `test_citations.py`, `test_pipeline.py`, `test_build.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   **Parse:** footers with changing page numbers removed; references dropped; headings found by font size and by numbering.
    *   **Chunking:** text preserves the original case; windows step by `size − overlap`; page ranges are right across page breaks.
    *   **BM25:** scores match a hand calculation on a three-document corpus.
    *   **NumPy index:** results match a brute-force sort; k larger than the number of rows works.
    *   **Citations:** grouped, versioned, malformed; refusal detection.
    *   **Pipeline:** all `Answer` fields filled (with fakes).
    *   **Build:** a second run reuses the cache.

#### 1.13 `reports/phase1.md` (Create)

*   **Type / Scope**: Phase report.
*   **Proposed Changes**: What was built, 10 example answers, failure cases, a parse-quality spot check on 10 papers (two-column layout, tables), and index build times.

### Phase 2: Evaluation

#### 2.1 `eval/README.md` (Create)

*   **Type / Scope**: Test-set documentation.
*   **Proposed Changes**:
    *   Schemas from 2.2.
    *   The qid format: `<type>-<hand|gen>-<4-digit number>`, for example `multihop-gen-0042`.
    *   Per-type targets.
    *   The test-set version is the SHA-256 of `questions.jsonl`.
    *   The run order (Evaluation design).
    *   The review checklist:
        *   exactly one correct answer within the corpus;
        *   names the method, dataset or paper specifically;
        *   each quote is ≤ 50 words and supports the reference answer;
        *   multi-hop and comparison questions need every evidence item;
        *   unanswerable questions are on topic, and a BM25 search of the corpus (shown by the review tool) finds no answer.

#### 2.2 `src/rag/eval/dataset.py` (Create)

*   **Type / Scope**: Test-set models and I/O.
*   **Proposed Changes**:
    *   `Evidence`: `paper_id`, `page` (1-based), `quote`.
    *   `Question`: `qid`, `type` (single | multihop | table | comparison | unanswerable), `question`, `reference_answer`, `evidence: list[Evidence]` (empty for unanswerable), `source` (hand | generated), `source_passage_ids: list[str]`, `reviewed: bool`, `closed_book_correct: bool | None`.
    *   `HumanLabel`: `qid`, `config_hash`, `correctness` (correct | partially | incorrect), `faithfulness` (yes | no | n/a), `citation` (yes | no | n/a), `labelled_at`.
    *   `reviewed_questions()`.
    *   `scoreable_questions()`: reviewed AND (unanswerable OR `closed_book_correct is False`); `None` means not yet scoreable.
    *   `testset_version()`.

#### 2.3 `src/rag/eval/check.py` (Create)

*   **Type / Scope**: Test-set validator; also how hand-written questions are entered (written in an editor, then checked).
*   **Proposed Changes**: Validates the schema, unique qids, that every evidence paper and source passage is an evaluation paper (from `eval/splits.json`), every quote found on its page in the current parse (whitespace and hyphenation normalised), and quote length ≤ 50 words. Prints per-type counts of reviewed and scoreable questions against the targets. Exits non-zero on any error.

#### 2.4 `src/rag/eval/passages.py` (Create)

*   **Type / Scope**: Source passage sampling.
*   **Proposed Changes**:
    *   `make_split(papers, seed=0)`: writes `eval/splits.json` with 100 evaluation and 50 training paper ids (run once, before any question exists; refuses to overwrite).
    *   `sample_passages(documents, n, seed)`: random **evaluation** paper, page and 150–400-word window, independent of any chunker.
    *   `sample_passage_pairs(...)`:
        *   multi-hop: two passages from the same paper, at least 2 pages apart;
        *   comparison: passages from two papers whose abstract embeddings have cosine similarity ≥ 0.7.
    *   Table questions only sample pages with a detected table (three or more lines with three or more numbers).
    *   Output: `runs/eval/passages.jsonl`.

#### 2.5 `prompts/qgen_{single,multihop,table,comparison,unanswerable}_v1.txt` and `src/rag/eval/generate_questions.py` (Create)

*   **Type / Scope**: Question generation.
*   **Proposed Changes**:
    *   Each prompt asks `qgen_model` for JSON (structured output): `question`, `reference_answer`, and `evidence_quote`(s) copied word for word, ≤ 50 words.
    *   Questions must name the specific method, dataset or paper.
    *   The unanswerable prompt asks for an on-topic question that the passage and abstract don't answer.
    *   `run(type, n)` goes through `run_batch`. It drops outputs whose quotes aren't found in the passage or are too long, and appends to `eval/staging/generated.jsonl` with `reviewed: false`.
    *   Target: about twice the remaining need per type (about 300 in total), assuming about half are rejected in review or filtering.

#### 2.6 `src/rag/eval/matching.py` (Create)

*   **Type / Scope**: Evidence matching.
*   **Proposed Changes**:
    *   `normalise_words(text)` uses the BM25 tokeniser, keeping stop words.
    *   `coverage(evidence, chunks) -> float`: the fraction of the quote's words present in the combined words of the given chunks from the evidence's paper.
    *   `found_at(evidence, ranked_chunks) -> int | None`: the smallest k at which coverage ≥ 0.8.
    *   **Threshold check:** the author judges 30 question-chunk pairs by hand. The 0.8 threshold passes if the rule agrees with the author on at least 27; otherwise it moves in 0.05 steps and is re-checked. Record the result in `reports/phase2.md`.

#### 2.7 `src/rag/eval/review.py` and `src/rag/eval/review_tui.py` (Create)

*   **Type / Scope**: One review tool for both questions and answers.
*   **Proposed Changes**:
    *   `review.py` holds the testable logic: the queue of items, saving after each decision, and moving accepted questions from staging into `questions.jsonl` with the next qid.
    *   `review_tui.py` is the terminal loop (excluded from coverage):
        *   **Question mode** shows the passage, question, reference answer, evidence, and the top 5 BM25 results for unanswerable questions. Choices: accept, edit, reject.
        *   **Answer mode** shows the question, reference, retrieved chunks and answer, and records a `HumanLabel`. It hides any judge output.
    *   The 60-answer label sample is drawn by `review.sample_for_labelling(seed=0)`: 30 per baseline, half with evidence found at rank 5 or better, and half not.

#### 2.8 `src/rag/eval/run.py` and `src/rag/eval/retrieval_metrics.py` (Create)

*   **Type / Scope**: Evaluation runner and retrieval metrics.
*   **Proposed Changes**:
    *   `retrieval_eval(config)`: embeds all questions in one batch, retrieves k = 20, and writes `runs/<hash>/rankings.jsonl` and the metrics. No generator.
    *   `generate_answers(config)`: embeds questions first, then answers every reviewed question through `run_batch` into `answers.jsonl`.
    *   `full_run(config)`: retrieval → generate → judge → score card → MLflow.
    *   Metrics use `found_at` for each evidence item and skip unanswerable questions:
        *   **full recall@k** = share of questions with every evidence item found within k;
        *   **MRR@10** = mean of 1/r, where r is the rank at which the last evidence item is found (0 if beyond 10);
        *   **nDCG@10** = DCG with gain 1 at the rank where each evidence item is first found, divided by the ideal DCG (items found at ranks 1..m).

#### 2.9 `src/rag/eval/judge.py`, `src/rag/eval/scoring.py`, `prompts/judge_{correctness,faithfulness,citation}_v1.txt` (Create)

*   **Type / Scope**: Grading and scoring rules.
*   **Proposed Changes**:
    *   **Graders.** Each returns JSON `{reason, verdict}`:
        *   correctness: question, reference and answer → correct | partially | incorrect;
        *   faithfulness: the 5 context chunks and the answer → yes | no;
        *   citation: each cited chunk and the sentence citing it → yes | no.
    *   **Retries.** Invalid JSON is retried once; then the verdict is `unparsed`.
    *   `grade_run(config, judge_model)` writes `grades-<judge>-<prompt>.jsonl`.
    *   **Scoring rules (`scoring.py`)** per question:
        *   **Correctness:** correct 1, partially 0.5, incorrect 0. For unanswerable questions: 1 if refused, else 0. For an answerable question that was refused: 0 (not graded).
        *   **Faithfulness:** yes 1, no 0; refused answers excluded.
        *   **Citation accuracy:** 1 only if there is at least one citation and every citation is judged yes; 0 with no citations; refused answers excluded. A citation to a chunk outside the 5 sent counts as no.
        *   **Refusal accuracy:** refused on unanswerable questions, or not refused on answerable ones.
        *   **`unparsed`:** scores 0, and its rate per criterion is shown on the score card.
    *   **Binary verdicts for kappa:** correctness = correct versus not; faithfulness and citation as is.

#### 2.10 `src/rag/eval/closed_book.py` and `prompts/closed_book_v1.txt` (Create)

*   **Type / Scope**: Memorisation filter (run-order step 5).
*   **Proposed Changes**: The answer model and `qgen_model` each answer every reviewed answerable question with no documents (batched, overnight). The judge's correctness grader grades the replies. `closed_book_correct = true` if either model scores correct or partially. Unanswerable questions are skipped. The result is written to `questions.jsonl`.

#### 2.11 `src/rag/eval/select_judge.py` (Create)

*   **Type / Scope**: Judge selection and validation (run-order step 4).
*   **Proposed Changes**:
    *   For each candidate in `judge_candidates`, grade the labelled answers; compute agreement, unweighted Cohen's kappa and a confusion table per criterion on binary verdicts.
    *   The winner has the highest mean kappa across criteria; ties go to the higher minimum kappa.
    *   Write `runs/eval/judge_selection.md` and print the line to put in `configs/eval.yaml`.
    *   Each criterion is marked `validated` (kappa ≥ 0.6) or `not validated`.

#### 2.12 `src/rag/eval/stats.py` (Create)

*   **Type / Scope**: Statistics.
*   **Proposed Changes**: `bootstrap_ci(values, n=1000, seed=0) -> (mean, low, high)` (percentile). `paired_bootstrap(a, b) -> (mean_diff, low, high)` over the same qids. `classify(diff_ci) -> improvement | regression | no clear difference`.

#### 2.13 `src/rag/eval/scorecard.py` and `src/rag/eval/tracking.py` (Create)

*   **Type / Scope**: Score card and MLflow logging.
*   **Proposed Changes**:
    *   **Score card:**
        *   a plain-text table with metrics as rows and overall plus each question type as columns; cells like `0.62 [0.55, 0.69]`;
        *   not-validated criteria carry `*` and a footnote;
        *   extra rows: unparsed rate per criterion, and the count of uncited answers that aren't the standard refusal (possible paraphrased refusals);
        *   saved as `runs/<hash>/scorecard.md` and `.csv`.
    *   **`log_eval_run`:** experiment `rag-eval`, run name = config hash; parameters = flattened configs, test-set version, judge model and prompt versions; metrics named `<metric>[_<type>]` with `_low`/`_high` bounds; artifacts: per-question CSV and score card. Called by `full_run`.

#### 2.14 `src/rag/eval/compare.py` and `src/rag/eval/ragas_check.py` (Create)

*   **Type / Scope**: Config comparison and optional Ragas cross-check.
*   **Proposed Changes**:
    *   `compare(a, b)` prints each metric's paired difference, interval and classification.
    *   `ragas_check.run(config)` is installed only with the `ragas` group:
        *   wraps the chosen judge and embedder through the OpenAI-compatible endpoint;
        *   computes Ragas faithfulness on one run;
        *   counts Ragas faithfulness ≥ 0.5 as yes;
        *   reports agreement with the project's grader and with the human labels, and the NaN rate.
    *   It is a check, not a replacement.

#### 2.15 Tests (Create)

*   **Type / Scope**: Unit and end-to-end tests: `test_matching.py`, `test_retrieval_metrics.py`, `test_scoring.py`, `test_stats.py`, `test_judge.py`, `test_select_judge.py`, `test_dataset.py`, `test_check.py`, `test_passages.py`, `test_review.py`, `test_closed_book.py`, `test_scorecard.py`, `test_eval_e2e.py`.
*   **Proposed Changes**:
    *   **Matching:** a quote split across two chunks is found at the second chunk's rank; quotes just above and below the threshold.
    *   **Metrics:** hand-calculated recall, MRR and nDCG with one and two evidence items.
    *   **Scoring:** every row of the 2.9 rules.
    *   **Stats:** on synthetic Bernoulli(0.6) data with n = 200, the interval contains 0.6 in at least 90 of 100 seeds; a paired difference of 0.15 is classified as an improvement; identical inputs give "no clear difference".
    *   **Judge:** JSON parsing, retry, `unparsed`.
    *   **Select-judge:** kappa matches scikit-learn; ties broken correctly.
    *   **Dataset:** the scoreable filter, including `None`.
    *   **Check:** a quote not on its page is rejected.
    *   **Passages:** output independent of chunk settings; table-page detection.
    *   **Review:** accepted questions get sequential qids; the label sample is balanced.
    *   **Closed-book:** either model correct drops the question.
    *   **Score card:** footnote for not-validated criteria.
    *   **End to end:** on the fixtures with fakes, `full_run` produces a score card and an MLflow run in a temporary store.

#### 2.16 `reports/phase2.md` (Create)

*   **Type / Scope**: Phase report.
*   **Proposed Changes**:
    *   Test-set counts at each stage (written, generated, rejected, filtered, final per type).
    *   The evidence-threshold check.
    *   The judge selection table.
    *   Kappa per criterion.
    *   Hours per full eval run.
    *   Baseline score cards (dense and BM25) and their comparison.
    *   A review of possible paraphrased refusals.
    *   Two failure examples per question type.

#### 2.17 `ROADMAP.md` (Verify)

*   **Type / Scope**: Documentation check.
*   **Proposed Changes**: The roadmap was updated together with this revision (download command, question source, judge selection, GGUF copy, Phase 0 done check, Ragas as optional). Before Phase 2 starts, re-read it against this document and fix any remaining differences.

### Verification Plan

*   **Build:** `uv sync --locked` succeeds on the Mac and on Ubuntu CI.
*   **Tests:** `uv run pytest --cov=src/rag --cov-fail-under=80` passes on both, with no model server. `cli.py` and `eval/review_tui.py` are excluded from coverage. These modules need 100% line coverage: `index/bm25.py`, `eval/matching.py`, `eval/retrieval_metrics.py`, `eval/scoring.py`, `eval/stats.py`.
*   **Static analysis:** `uv run ruff check` and `uv run ruff format --check` pass.
*   **Phase 0 done:** `rag download` produces 150 PDFs that match the lock file's hashes; `rag chat` passes the smoke test; tokens per second for each model is recorded.
*   **Phase 1 done:** `make ingest`, then `make index` for both baselines, then `rag ask` returns answers with valid citations for 10 hand-picked questions.
*   **Phase 2 done:**
    *   `rag eval check` reports at least 200 scoreable questions, with every type at its minimum;
    *   `select-judge` reports kappa per criterion;
    *   `rag eval run` completes for both baselines;
    *   `rag eval compare configs/baseline_dense.yaml configs/baseline_bm25.yaml` prints paired differences;
    *   both runs appear in MLflow.
*   **Memory:** during `rag eval run`, `ollama ps` never shows two models of 4B or more, and Activity Monitor's memory pressure stays green.

--------------------------------------------------------------------------------

*Drafted with EGM*
