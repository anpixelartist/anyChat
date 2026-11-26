# AI Engineering Roadmap: RAG to Research Level (Zero Budget)

**Goal:** become exceptionally good at AI engineering. That means building RAG systems from first principles, measuring them like a researcher, training your own retrieval and language models, building agents, and shipping it all to production.

**Budget: $0.** No paid APIs. Every model runs on your Mac or on free GPUs. The $10 ceiling stays unused, in reserve.

**One project grows through every phase:** a question-answering and research assistant over recent AI research papers. Each phase adds a layer, and nothing is thrown away.

**Pace:** about 10 hours a week, about 26 weeks. Every phase ends with numbers you can defend.

---

## The three rules

1. **Measure everything.** No change counts unless the eval shows it helped, with a confidence interval.
2. **Build it yourself first, then use the library.** Your own vector search before Qdrant, your own agent loop before LangGraph, your own attention before reading Qwen's code.
3. **Write it down.** Every phase ends with a short report in `reports/`: what you tried, the results table, what surprised you, what's next.

## Why fully local makes you better, not worse

Anyone can get good answers by sending everything to a frontier model. Getting good answers from a 4B model on a laptop forces you to get retrieval, prompting, evaluation and fine-tuning right, because nothing hides your mistakes. Many companies also need local or self-hosted models for privacy and cost, so this is a job skill in its own right.

The one cost: a local judge is weaker than a frontier model, so **checking the judge against your own labels (Phase 2) is mandatory, not optional.**

## The free stack

| Job | Free tool | Runs on |
|---|---|---|
| Answer generation | **Qwen3.5 4B** (the GGUF you already have) via **Ollama** | Mac |
| Judge, teacher, synthetic data | 2–3 candidate 8–9B models (Q4, ~6 GB, at least one non-Qwen) via Ollama; the judge is the one that agrees best with your labels | Mac, often overnight |
| Embeddings | `nomic-embed-text` (Ollama), `bge-small/base` (sentence-transformers) | Mac |
| Reranker | `bge-reranker-base` (sentence-transformers) | Mac |
| Vector DB | NumPy → **Qdrant** (Docker) → **pgvector** (Docker) | Mac |
| Fine-tuning | **Hugging Face Transformers + PEFT + TRL** (the industry standard); **MLX** as the fast Mac path | Kaggle (CUDA) / Mac |
| Containers | **OrbStack** (free for personal use, much lighter than Docker Desktop) or **Colima** (open source) | Mac |
| Bigger training runs, vLLM | **Kaggle** notebooks (free GPU, roughly 30 h/week) or Google Colab free tier | Free cloud GPU |
| Experiment tracking | **MLflow** (local) | Mac |
| Tracing | **Langfuse** self-hosted (Docker) | Mac |
| CI | **GitHub Actions** (free for public repos) | GitHub |
| Deployment | **Oracle Cloud Always Free** ARM VM, or **Hugging Face Spaces** (free CPU) | Free cloud |
| Infrastructure as code | **Terraform** (free) with the Oracle Cloud provider | — |
| Demo from your laptop | **Cloudflare Tunnel** (free) | Mac |

## One codebase: Mac for development, Linux for production

Real AI teams develop on laptops (often Macs) and run production on Linux servers with NVIDIA GPUs. This project works the same way. Industry-standard tools are the default, Mac-specific tools are used where they're clearly better on your machine, and the code never depends on which one is underneath.

| Layer | On your Mac | In production / industry | How the code stays the same |
|---|---|---|---|
| LLM serving | **Ollama** (native, uses the Apple GPU through Metal) | **vLLM** on Linux + CUDA | Both expose an **OpenAI-compatible API**. Code uses the `openai` client; switching is one `LLM_BASE_URL` setting |
| Training | PyTorch on **MPS**, plus **MLX** for fast LoRA | PyTorch on **CUDA** (Kaggle) | One `get_device()` helper picks `cuda` → `mps` → `cpu`. Every training script runs on both |
| Fine-tuning library | MLX-LM (Mac-only, fast) | **Transformers + PEFT + TRL** | Learn both; PEFT/TRL is what job postings mean. Phase 6 compares them |
| Services (Postgres, Qdrant, Redis, Langfuse) | Linux containers in OrbStack | Linux containers on the server | Identical images and `docker-compose.yml` |
| The app itself | Native for development | Linux container | Same Dockerfile, built for both ARM and x86 |
| Proof it's portable | — | **GitHub Actions on Ubuntu** runs every test on every PR | If it only works on a Mac, CI fails |

**Two Mac facts that shape the setup:**
- **Containers on a Mac can't use the Apple GPU.** So models run natively (Ollama, MLX, PyTorch MPS) and only the databases and services run in containers. On a Linux server, the model goes in a container with CUDA. The `LLM_BASE_URL` setting covers both.
- **Pin Python 3.12** with `uv`. Your system Python is 3.15, which PyTorch, MLX and many ML libraries don't support yet.

## Keeping the Mac smooth

Your machine is a **MacBook Air: 16 GB, no fan.** Long heavy jobs make it slow down to stay cool, and two large models at once fill the memory.

- **One big model in memory at a time:** set `OLLAMA_MAX_LOADED_MODELS=1` and a short `OLLAMA_KEEP_ALIVE` so models unload when idle. Generator (4B, ~4 GB) and judge (8B, ~6 GB) run as separate steps, not together
- **Cap container memory** in OrbStack at about 4 GB; stop services you aren't using (`docker compose stop`)
- **Overnight jobs:** run on power, with `caffeinate -i` so the Mac doesn't sleep mid-run. Every batch job saves progress and resumes
- **Daytime jobs:** prefix with `taskpolicy -b` to run them at background priority, so the Mac stays responsive while you work
- **Long training runs go to Kaggle**, not the Air. Short experiments and anything under ~1 hour stay local
- **Disk:** about 380 GB free, plenty. Importing OpenWhispr's Qwen GGUF into Ollama makes one copy (~3 GB); beyond that, keep models in Ollama's store and the Hugging Face cache only

## The corpus

**~150 arXiv papers from cs.CL, cs.IR and cs.LG, published September–November 2026,** downloaded free through the arXiv API.

- **Recent on purpose.** Models can answer questions about older papers from memory, which makes retrieval look good when it isn't working. Recent papers force real retrieval.
- **Hard on purpose.** Long PDFs, tables, and many papers on similar topics, so advanced techniques show real gains.
- **150, not 300,** because local models are slower than APIs. Contextual retrieval over 150 papers is one overnight run on your Mac; over 300 it's two or three.
- **Selection rule (topic-focused):** candidates from the arXiv API matching retrieval, RAG, reranking, embedding, agent and evaluation keywords are ranked by how closely their title and abstract match `corpus/topic.txt`; the top 150 are kept. The chosen list is committed as `corpus/papers.lock.jsonl` so the corpus never changes under you.
- **Closed-book filter:** every eval question is first asked to the model *without* documents. If it answers correctly anyway, the question is dropped.

---

## Phase 0: Setup (week 1)

- `git init`, `uv` with Python **3.12** pinned, `ruff`, `pytest`, `pre-commit`; public GitHub repo
- **GitHub Actions on Ubuntu** from day one: lint + tests on every push, so Mac-only code gets caught immediately
- Install Ollama (load the existing Qwen 4B GGUF, pull `nomic-embed-text`) with the memory settings above. PyTorch and MLX wait until Phase 4, OrbStack until Phase 3, and the grader model is chosen in Phase 2, so nothing is installed before it's needed
- `rag download` (`src/rag/corpus/download.py`): fetch the pinned paper versions from the arXiv API and verify their hashes
- **Settings from environment variables** (`pydantic-settings` + `.env`): server address and data paths only. Model names live in experiment configs, so they're part of every result's hash
- One `llm.py` interface using the **OpenAI-compatible client**, pointed at Ollama now and at vLLM later
- **MLflow** logging to a local SQLite file (no server); every eval run logs its config and scores
- **Batch runner:** a script that runs long jobs (synthetic data, contextual retrieval) overnight, saves progress, and resumes after interruption. Local models make this essential.

**Done when:** `rag download` fetches the 150 pinned papers, and `rag chat` gets a clean reply (no "thinking" text) from Qwen 4B, with tokens per second recorded.

## Phase 1: RAG from first principles (weeks 2–3)

No vector DB, no frameworks:
- **Parse:** PDF → text with PyMuPDF; keep paper, section, page
- **Chunk:** fixed-size with overlap
- **Embed:** `nomic-embed-text`, vectors in a NumPy array
- **Dense search:** cosine similarity in NumPy, top-k
- **Sparse search:** implement **BM25** yourself (~50 lines)
- **Generate:** Qwen 4B with retrieved chunks; answer must cite `[paper, page]`
- CLI: `rag ask "..."`

**Read:** RAG (Lewis et al., 2020); BM25 (Robertson & Zaragoza); "Lost in the Middle" (Liu et al., 2023).
**Done when:** it answers with citations, and you can explain every line.

## Phase 2: Evaluation science (weeks 4–5) ⭐

- **Split the papers first:** 100 evaluation papers (all test questions come from these) and 50 training papers (reserved for Phases 5–6, so trained models never see test evidence), saved once as `eval/splits.json`
- **Test set: 200+ questions**, tagged by type: single-fact, multi-hop, table/number, cross-paper comparison, **unanswerable**
  - Write 50 by hand first; generate the rest with an 8–9B model from random passages of page text, never from chunks (overnight); **review every one**
  - Apply the closed-book filter
- **Retrieval metrics:** recall@k, MRR, nDCG. These need only the embedder (no answer model or judge), so they're fast, free and exact; from Phase 3 on they screen ideas before any slow judged run
- **Answer metrics:** correctness, faithfulness, citation accuracy, correct refusal rate, judged by the 8B model
- **Validate the judge:** hand-label 60 answers yourself before seeing any judge output. A grading criterion is only used for decisions if the judge reaches Cohen's kappa ≥ 0.6 against your labels. With a small judge this is the most important step in the project.
- **Statistics:** bootstrap confidence intervals; paired comparisons; learn when a 2-point gain is noise
- **Choose the grader by measurement:** test 2–3 local models (at least one non-Qwen) against your hand labels and keep the one with the highest agreement
- Tools: **your own single-criterion graders** returning structured JSON; **Ragas** only as an optional one-off cross-check; MLflow

**Read:** RAGAS paper; "Judging LLM-as-a-Judge" (Zheng et al., 2023).
**Done when:** `rag eval` prints a score card with confidence intervals per question type, and you know how much to trust your judge.

## Phase 3: Retrieval research (weeks 6–8)

One change at a time, measured:
- **PyTorch + `get_device()`** (`cuda` → `mps` → `cpu`) arrive here, as an optional dependency group, because the reranker runs in-process on the Apple GPU
- **Qdrant** (Docker) replaces NumPy search
- **Chunking:** size sweep, structure-aware (by section), parent-child
- **Hybrid search:** your BM25 + dense, fused with Reciprocal Rank Fusion
- **Reranking:** `bge-reranker-base` over the top 50
- **Contextual retrieval:** the local 8B writes a short context for each chunk before indexing (overnight batch job)
- **Late interaction:** ColBERT-style retrieval (PyLate or RAGatouille)
- **Query side:** rewriting, multi-query, HyDE with the local 4B
- **Tables:** extract and index tables as their own chunks

**Report:** every technique's gain or loss per question type, plus its latency and how long indexing took on your Mac. Negative results stay in.
**Read:** DPR; ColBERT; HyDE; Anthropic's "Contextual Retrieval" post; RRF paper.

## Phase 4: How the models work inside (weeks 9–11)

- **Tokenizer:** implement byte-pair encoding (BPE)
- **Transformer:** embeddings, self-attention, multi-head attention, MLP, layer norm, residuals, in PyTorch
- **MLX install** arrives here (PyTorch and `get_device()` already arrived in Phase 3 for the reranker); confirm both work on Python 3.12
- **Train a tiny GPT** (~10–20M parameters) on your Mac (PyTorch on MPS), then run the **same script** on a Kaggle GPU (CUDA) and compare speed. Also port the attention block to MLX to see how Apple's framework differs from PyTorch
- **Embeddings:** write contrastive loss with in-batch negatives yourself
- **Read real code:** Qwen's architecture (RoPE, grouped-query attention, SwiGLU), mapped to your version
- **Inference internals:** KV cache, sampling, quantization (what Q4_K_M actually does)

**Read:** "Attention Is All You Need"; Karpathy's "Let's build GPT" and nanoGPT (free on YouTube and GitHub); Sentence-BERT.
**Done when:** your tiny GPT generates readable text and you can draw a transformer from memory.

## Phase 5: Train your own retrieval models (weeks 12–13)

- **Training data:** the local 8–9B model generates questions for chunks from the 50 **training papers** in `eval/splits.json` only (overnight)
- **Hard negatives:** mine chunks that look relevant but aren't, using your own retriever
- **Fine-tune an embedding model** (`bge-small` on Mac; `bge-base` on Kaggle if Mac is too slow)
- **Train a cross-encoder reranker** the same way
- Compare against the off-the-shelf models from Phase 3 on the held-out test set

**Read:** E5 ("Text Embeddings by Weakly-Supervised Contrastive Pre-training"); hard negative mining.
**Done when:** your models beat the off-the-shelf ones on your domain, or you can explain exactly why they don't.

## Phase 6: Fine-tune the generator (weeks 14–15)

- **Goal:** make the small model answer like a careful RAG system: grounded, cited, and willing to say "not in the documents"
- **Distillation, local version:** the 8B teacher answers thousands of (question, chunks) examples overnight; filter with your validated judge; train the **2B or 4B** student on them. Teacher → student distillation is exactly how industry builds small models, just at bigger scale.
- **LoRA, the industry way:** Transformers + **PEFT** (QLoRA, 4-bit) on a **Kaggle GPU**. This is the stack job postings mean
- **LoRA, the Mac way:** the same data with **MLX-LM** on your Mac. Compare training time, memory and final quality against the CUDA run. Knowing both, and when each fits, is a real advantage
- **Preference tuning (DPO):** pairs of grounded vs hallucinated answers; train with **TRL** on Kaggle (the 2B model fits a free T4)
- **Export:** merge the adapter, convert to GGUF to serve in Ollama/llama.cpp, and keep the Hugging Face format for vLLM
- Compare: base 4B, prompted 4B, fine-tuned 2B/4B, and the 8B teacher. Report quality and speed

**Read:** LoRA; QLoRA; DPO; Self-RAG.
**Done when:** your fine-tuned small model closes a measurable part of the gap to the 8B teacher on faithfulness and refusals.

## Phase 7: Agentic RAG (weeks 16–18) ⭐

- **Framework comparison first (2–3 days):** rebuild the best Phase 3 pipeline in **LangChain** (LCEL) and **LlamaIndex**, run the same eval, and write up the trade-offs (lines of code, debuggability, speed)
- **First, write a simple agent loop yourself** with the local model's tool calling
- **Then rebuild in LangGraph** (free, open source), with Ollama as the model:
  - **Router:** retrieve, answer directly, or search the web (DuckDuckGo search, free)
  - **Query decomposition** for multi-hop questions
  - **Corrective RAG:** grade chunks; if weak, rewrite the query and retry
  - **Self-check:** grounded and complete? Loop if not, with a step limit
  - **Structured output** (Pydantic), **memory** with checkpointers, **human-in-the-loop** interrupts
- Small models make more tool-calling mistakes. Measuring and fixing them (better tool descriptions, constrained JSON output, fewer tools per step) is a key skill here
- Report the latency of each extra agent step

**Read:** ReAct; Corrective RAG (CRAG); Self-RAG; Anthropic's "Building effective agents".
**Done when:** the agent beats Phase 3 retrieval on multi-hop questions, and you can show where the extra steps pay off.

## Phase 8: Multi-agent research system and MCP (weeks 19–20)

- **Deep-research agent:** plan sub-questions → researchers → writer drafts a literature review → critic checks every citation against the source. All local; run long tasks overnight
- **MCP server:** expose search, paper lookup and citation tools over the Model Context Protocol. Test with **MCP Inspector** (free) and connect it to **Claude Code**, which you already use
- **Evaluate reports:** citation accuracy and coverage against a hand-made list of key papers per topic

**Read:** MCP specification; Anthropic's multi-agent research system write-up; STORM (Stanford).
**Done when:** Claude Code can search your papers through your MCP server, and the multi-agent review beats a single agent on your report metrics.

## Phase 9: Production system (weeks 21–24)

All in Docker on your Mac, all free:
- **API:** FastAPI, async, streaming (SSE), Pydantic schemas
- **Storage:** Postgres for users, conversations, feedback; compare **pgvector** with Qdrant
- **Ingestion pipeline:** upload a PDF → background worker parses, chunks, contextualizes, indexes (Redis queue)
- **Caching:** semantic cache in Redis
- **Frontend:** Next.js chat with streaming, clickable citations that open the PDF page, thumbs up/down
- **Observability:** **Langfuse** self-hosted: traces, tokens, latency per step
- **CI (GitHub Actions, free):** tests plus **retrieval metrics** on every PR, which need no LLM and so run fast on free runners, failing the build if quality drops. Full answer-quality eval runs locally before merging
- **Security:** a poisoned PDF with hidden instructions must be ignored; PII handling; rate limits
- **Reliability:** timeouts, retries, fallback to the smaller model; load test with Locust
- Everything starts with `docker compose up`, with a **Compose profile** for each environment: on a Mac the model runs natively in Ollama; on a Linux box with an NVIDIA GPU, a vLLM container is added and `LLM_BASE_URL` points to it
- **Multi-architecture images** (`docker buildx`, ARM + x86) so the same image runs on your Mac, on CI and on servers

**Done when:** a stranger can clone and run it on a Mac or on Linux, and a PR that hurts retrieval is blocked automatically.

## Phase 10: Deploy and serve (weeks 25–26)

- **Terraform** provisions an **Oracle Cloud Always Free** ARM VM (network, firewall, VM, storage). Oracle reportedly cut this allowance in mid-2026 to about 2 CPUs and 12 GB; check your console. That's still enough for the API, Postgres and your fine-tuned 2B model (GGUF, CPU inference with llama.cpp), but it's slow. Oracle asks for a card to verify identity and doesn't charge on the Always Free tier
- **Fallback:** Hugging Face Spaces (free CPU) for the app, or a **Cloudflare Tunnel** to demo from your Mac
- **vLLM on Kaggle:** serve your fine-tuned model on a free GPU for a session; measure throughput and latency vs llama.cpp on your Mac and on the Oracle CPU
- **CI/CD:** GitHub Actions builds the Docker image and deploys on merge
- **Final technical report:** architecture diagram, score card across every phase, training results, a speed comparison across Mac, free CPU VM and free GPU. Publish as a blog post (GitHub Pages, free) plus a 3-minute demo video

**Done when:** a public URL, a public repo, and a write-up that reads like a short paper.

---

## After the roadmap

- **GraphRAG** with Neo4j Community Edition (free) for how papers relate
- **Multimodal retrieval** over figures and tables (ColPali on Kaggle)
- **DSPy** to optimize prompts against your eval set
- **Reproduce a recent paper's result** on your own setup

## Weekly habits

- Read one paper from the phase's list; 5-line summary in `notes/`
- Log every experiment in MLflow
- Commit small and often
- End each phase by explaining it out loud in 2 minutes, as if in an interview

## Cost

| Item | Cost |
|---|---|
| All models, training, databases, tracing | $0 (local) |
| GPU for bigger training runs and vLLM | $0 (Kaggle / Colab free tiers) |
| Deployment | $0 (Oracle Always Free or Hugging Face Spaces) |
| Reserve | $10, unused unless a free tier disappears |

**Watch for:** free tiers change without notice (Oracle halved its allowance in 2026). Check limits before each phase that uses them, and keep everything runnable locally so no free tier is a single point of failure.
