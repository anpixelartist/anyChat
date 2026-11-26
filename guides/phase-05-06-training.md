# Phases 5 and 6: Train Your Own Retrieval Models, Then Fine-Tune the Answer Model

This guide covers two phases in one file because they share one dataset pipeline, one leakage rule and one set of overnight jobs. **Part A (Phase 5)** trains an embedding model and a cross-encoder reranker on synthetic data and plugs them into the system. **Part B (Phase 6)** distills the 8-9B teacher into a 2B/4B student with LoRA/QLoRA (Kaggle and Mac), sharpens it with DPO, and exports it to Ollama (GGUF) and vLLM (Hugging Face format). Do Part A completely, write `reports/phase5.md`, then start Part B in a **new chat** with the Tutor Prompt, Project Context and Part B of this file.

Two warnings before anything else:

1. **Facts marked "check:" are things I could not confirm as of 2026-11-26** (library flags, model ids, free-tier limits). Verify them with the command given before relying on them. Qwen3.5 is a new architecture family; library support moves fast.
2. **The test set is not a training resource.** Every number you report in these phases is only worth something if no training example came from the papers the test questions rely on. The paper split from Phase 2 (`eval/splits.json`, used in Step 5.1) is what guarantees this, so never bypass it in either phase.

--------------------------------------------------------------------------------
--------------------------------------------------------------------------------

# PART A. Phase 5: Train Your Own Retrieval Models (weeks 12-13)

**Summary.** You will generate a few thousand synthetic (query, chunk) pairs with the local 8-9B model (overnight, using the Phase 0 batch runner), mine hard negatives with your own retriever, fine-tune `bge-small` on the Mac and `bge-base` on Kaggle with sentence-transformers (`MultipleNegativesRankingLoss`), and train a cross-encoder reranker. The models plug into the existing `Embedder` and `Retriever` interfaces in-process (design principle 3 allows this from Phase 5), and you compare them to the Phase 3 off-the-shelf models with `rag eval retrieval` / `rag eval compare`. Retrieval is where most RAG quality is won or lost; this phase shows whether domain-specific training beats generic models on 150 papers, and teaches you the data-leakage discipline that every later training phase depends on.

## A1. At a glance

**Time box (about 22 h of work plus overnight jobs, over 2 weeks at 10 h/week):**

| Step | Hours | Mode |
|---|---|---|
| 5.1 Load the paper split, carve val (leakage rule) | 2 | YOU WRITE |
| 5.2 Synthetic query generation (prompt + overnight batch) | 2 + overnight | prompt YOU WRITE, runner AI MAY WRITE |
| 5.3 Filter and dedupe queries | 1.5 | YOU WRITE |
| 5.4 Hard-negative mining + false-negative audit | 4 | YOU WRITE |
| 5.5 Build training files | 1 | AI MAY WRITE |
| 5.6 Train `bge-small` on the Mac | 2 | script AI MAY WRITE, config YOU WRITE |
| 5.7 Train `bge-base` on Kaggle | 2 | notebook AI MAY WRITE |
| 5.8 Train the cross-encoder reranker | 3 | script AI MAY WRITE, data YOU WRITE |
| 5.9 Plug in as Embedder / Retriever | 1.5 | AI MAY WRITE (tests YOU WRITE) |
| 5.10 Evaluate against Phase 3 baselines | 3 | YOU WRITE |
| 5.11 Phase report | 1 | YOU WRITE |

**Prerequisites (must exist):**
- Phase 0: `src/rag/batch.py` (`run_batch`), `LLMClient`, MLflow logging.
- Phase 1: `data/processed/documents-p<v>.jsonl`, chunker, `chunks.parquet`, NumPy dense index.
- Phase 2: `eval/splits.json` (100 evaluation papers, 50 training papers), `eval/questions.jsonl` (>= 200 scoreable questions, all from evaluation papers), `rag eval retrieval|compare`, validated judge, a paired bootstrap.
- Phase 3: your **best chunking config** (the chunk hash you will train on), your **best off-the-shelf retriever** (numbers in `reports/phase3.md`), and off-the-shelf `bge-small`, `bge-base` and `bge-reranker-base` runs on the test set. If Phase 3 did not run all three, run them first (minutes each; they need only `rag eval retrieval`).
- Phase 3: `src/rag/device.py` with `get_device()` (cuda -> mps -> cpu) and PyTorch installed as an optional dependency group (for the in-process reranker). Phase 4: contrastive loss with in-batch negatives written by you. This phase is where that loss meets real data.
- A Kaggle account with phone verification (needed for GPU and internet access; check: kaggle.com/settings).

**You will be able to explain afterwards:**
- Why training data must be split by **paper** and not by chunk or question, and what leaks if you don't.
- How `MultipleNegativesRankingLoss` works (softmax over the batch, scale 20), why batch size matters, and why duplicate chunks in a batch corrupt it.
- What a hard negative is, why mining them helps, and what a **false negative** is and how you audited yours.
- Bi-encoder vs cross-encoder: cost, accuracy, where each sits in the pipeline.
- Why a fine-tuned embedder can lose on some question types even when it wins overall.
- How to read a paired-bootstrap result on a test set of ~200 questions and decide "ship / don't ship".
- How synthetic query style can bias an evaluation (and how you checked).

**Runs overnight:** synthetic query generation (one or two nights: the 8-9B model, one request at a time, `caffeinate -i`); hard-negative false-negative audit (short, can share a night). Training itself is short: `bge-small` on the Mac is about an hour or two per run; `bge-base` and the reranker go to Kaggle.

## A2. Concepts primer

### A2.1 Bi-encoder vs cross-encoder

- **Bi-encoder (embedder).** Encodes the query and each chunk **separately** into vectors; relevance = cosine similarity. Chunk vectors are computed once and stored, so searching roughly 5,000 chunks is one matrix product. Less accurate because query and chunk never "see" each other.
- **Cross-encoder (reranker).** Feeds `[query; chunk]` through the model **together** and outputs one score. Far more accurate, but you must run it once per (query, candidate): 50 candidates = 50 forward passes per query. So it only reorders the top 50 that a bi-encoder or hybrid search returned.

### A2.2 Contrastive loss with in-batch negatives (MNRL)

For a batch of B (query q_i, positive p_i) pairs, compute the B x B similarity matrix S where S[i][j] = cos(q_i, p_j) and scale it by `scale` (sentence-transformers default 20.0, i.e. temperature 0.05). Loss for row i is cross-entropy where the "correct class" is column i:

```
loss_i = -log( exp(scale*S[i][i]) / sum_j exp(scale*S[i][j]) )
```

Tiny example, B = 3, scale = 20, row 0: S[0] = [0.80, 0.60, 0.55].
exp(16) = 8.89e6, exp(12) = 1.63e5, exp(11) = 5.99e4. Sum = 9.11e6. loss_0 = -log(8.89e6/9.11e6) = 0.024. Easy: the positive is far ahead. If S[0] = [0.62, 0.60, 0.58]: exps are exp(12.4)=2.43e5, 1.63e5, 1.09e5, loss = -log(2.43e5/5.15e5) = 0.75. The loss pushes q_0 toward p_0 and away from p_1, p_2 (the **in-batch negatives**, which come for free).

Consequences:
- **Bigger batch = more negatives = a harder task.** Batch 32 means 31 negatives per query.
- **Duplicates are poison.** If the same chunk appears twice in a batch (two queries about one chunk), it is a "negative" for one of its own queries. Use `batch_sampler=BatchSamplers.NO_DUPLICATES`.
- **Hard negatives** are extra chunks you add per example (a third column). With a triplet (q, p, n), n joins every row's softmax as an additional column.
- `CachedMultipleNegativesRankingLoss` (GradCache) lets you use a large effective batch on small memory by computing the loss over the full batch but backpropagating in mini-batches. Check: it exists in your installed sentence-transformers (`sentence_transformers.losses`).

### A2.3 Hard negatives and false negatives

A **hard negative** is a chunk that looks relevant (high retrieval score) but does **not** answer the query. Training against only random negatives teaches the model what "obviously unrelated" looks like, which it already knows. Training against hard negatives teaches the fine distinctions your corpus needs (paper A's method vs paper B's near-identical method).

The danger is a **false negative**: a mined chunk that actually does answer the query (a neighbouring chunk with overlapping text, a second paper that reports the same result, a duplicate arXiv v1/v2 passage). Training the model to push it away teaches it the wrong thing, and in a corpus of 150 papers on similar topics this is common. Mitigations (you will implement them in 5.4): exclude chunks adjacent to the positive; skip the top few ranks; require the negative's score to be clearly below the positive's (a margin, as in "positive-aware" mining from the NV-Retriever paper); filter with a stronger model (cross-encoder or the 8-9B); audit a random sample by hand.

### A2.4 Why split by paper (leakage)

Your test questions have evidence quotes in specific papers. If the model trains on synthetic queries about those papers' chunks, it learns those papers' vocabulary, entities and numbers. The test then measures **memorization of the test papers**, not generalization. This is data leakage, and it makes a fine-tuned model look better than it will be on new documents.

Splitting by **chunk** or **question** is not enough: neighbouring chunks of the same paper share text, terms and facts. The unit that must not cross the train/test boundary is the **paper**.

The 150-paper problem: random passage sampling would touch most papers, leaving almost none to train on. That is why Phase 2 fixed the split before any question was written: 100 evaluation papers supply every test question, and the other 50 are reserved for training (`eval/splits.json`). Step 5.1 loads that split; you do not choose it here.

### A2.5 In-distribution tuning vs the evaluation you can trust

- The test set has already been used for Phase 3 decisions, so it is slightly "burned" for choosing between retrieval techniques. For Phase 5, pick hyperparameters on a **dev set** built from held-out **train-split papers** (their synthetic queries), and run the real test set only for finalists. Each extra model variant you run on the test set is another chance to fool yourself.
- Synthetic queries come from an LLM. If your test questions also came from an LLM (they did, apart from the 50 hand-written ones), a model trained on LLM-style queries may do better on LLM-style test questions than on human ones. **Report the 50 hand-written questions separately** (wide interval, but the least biased subset).

### A2.6 Cross-encoder training objectives

Reranker input: `(query, chunk) -> score`. Two common objectives:
- **Pointwise binary cross-entropy:** label 1 for (q, positive), 0 for (q, hard negative). Loss = -[y log s(z) + (1-y) log(1 - s(z))], where s is the sigmoid and z is the model's raw score. Simple and robust. Use `pos_weight` or sample ~1 positive per 4-7 negatives.
- **Listwise** (a positive plus several negatives per query scored together, softmax over the group): better matches the ranking task. sentence-transformers' CrossEncoder losses include listwise options. check: `from sentence_transformers.cross_encoder import losses; dir(losses)` for current names (e.g. `BinaryCrossEntropyLoss`, `CrossEntropyLoss`, `LambdaLoss`, `ListNetLoss`, `MultipleNegativesRankingLoss`).

### A2.7 Model initialisation: which checkpoint to start from

- Embedder: `BAAI/bge-small-en-v1.5` (33M parameters, 384-dim) and `BAAI/bge-base-en-v1.5` (109M, 768-dim). check: confirm these ids and licences on huggingface.co before downloading.
- Reranker: start from `BAAI/bge-reranker-base` (already a trained cross-encoder; you fine-tune it on your domain). On the Mac, a small cross-encoder such as `cross-encoder/ms-marco-MiniLM-L6-v2` (check: exact id) is a quick experiment.
- bge query instruction: the bge v1.5 model card recommends an instruction prefix for **queries** in retrieval (`Represent this sentence for searching relevant passages: `); it is optional in v1.5 but must be used **identically** in training and inference. Decide once and put it in the Embedder (like nomic's prefixes in Phase 0). check: the model card.

### A2.8 Tokenizer mismatch

Your chunker (Phase 1) counts tokens with the **nomic** tokenizer: 512-token windows. `bge` uses a different WordPiece vocabulary and has a hard limit of 512 tokens. A 512-nomic-token chunk can exceed 512 bge tokens, so the end of long chunks is **truncated silently**. Measure the truncation rate (Step 5.5) and report it. If more than ~5% of chunks truncate, either set the chunk size lower for bge runs (a new chunk hash, rebuilt index) or accept and document it.

## A3. Files you will create

```text
src/rag/train/__init__.py
src/rag/train/splits.py            # paper split + leakage tests          (YOU WRITE)
src/rag/train/synth_queries.py     # chunk -> queries, via run_batch      (prompt YOU WRITE)
src/rag/train/filter_queries.py    # dedupe, leak phrases, round-trip     (YOU WRITE)
src/rag/train/mine_negatives.py    # hard-negative mining + audit helper  (YOU WRITE)
src/rag/train/build_datasets.py    # triplet / pointwise files, truncation stats (AI MAY WRITE)
src/rag/train/train_embedder.py    # SentenceTransformerTrainer script    (AI MAY WRITE)
src/rag/train/train_reranker.py    # CrossEncoderTrainer script           (AI MAY WRITE)
src/rag/embedding/st.py            # SentenceTransformerEmbedder          (AI MAY WRITE)
src/rag/retrieval/rerank.py        # CrossEncoderReranker (wraps a Retriever) (AI MAY WRITE; may exist from Phase 3)
prompts/synth_query_v1.txt         # (YOU WRITE)
prompts/fn_audit_v1.txt            # "does this chunk answer the question?" (YOU WRITE)
configs/p5_*.yaml                  # one per experiment
scripts/kaggle/train_embedder_kaggle.py, train_reranker_kaggle.py   (AI MAY WRITE)
tests/test_splits.py, test_filter_queries.py, test_mine_negatives.py, test_st_embedder.py
data/train/                        # git-ignored: splits.json, queries.jsonl, negatives.jsonl, triplets.jsonl ...
models/                            # git-ignored: fine-tuned model folders
reports/phase5.md
```

CLI additions (thin wrappers, AI MAY WRITE; add to `src/rag/cli.py`):

| Command | Does | Writes |
|---|---|---|
| `rag train split --config C` | Load `eval/splits.json`, carve train/val by paper, freeze | `data/train/splits.json` |
| `rag train synth --config C --queries-per-chunk 2` | Generate queries overnight (resumable) | `data/train/queries.raw.jsonl` |
| `rag train filter` | Filter and dedupe | `data/train/queries.jsonl` |
| `rag train mine --config C` | Mine hard negatives | `data/train/negatives.jsonl` |
| `rag train audit-negatives --n 200` | Judge a sample of mined negatives | `runs/train/fn_audit.md` |
| `rag train build` | Build triplet and pointwise files + stats | `data/train/*.jsonl` |

Training scripts are run directly (`uv run python -m rag.train.train_embedder --config ...`) because they also run unchanged on Kaggle.

## A4. Steps

### Step 5.1: Load the paper split and carve a validation set (the leakage rule)

- **Goal:** use the frozen paper split from Phase 2 so no training example comes from a paper the test set relies on, and carve a validation set out of the training papers.
- **Why:** this is what makes every Phase 5 and Phase 6 number honest. The split already exists (`make_split`, Phase 2, step 2b); this step only loads it, enforces it, and adds a train/val division.
- **Mode:** YOU WRITE.
- **Files:** `src/rag/train/splits.py`, `tests/test_splits.py`, output `data/train/splits.json`. Input: `eval/splits.json` (100 evaluation papers, 50 training papers, seed 0; never regenerate it).
- **Instructions:**
  1. Load `eval/splits.json`. `eval_papers` = the 100 evaluation papers; `training_papers` = the 50 training papers. Train only on `training_papers`. Compare on the full versioned id as in `corpus/papers.lock.jsonl`.
  2. **Why leakage would occur without the split (write two sentences in the report):** if you trained on synthetic queries about papers that the test questions draw their evidence from, the model would learn those papers' vocabulary, entities and numbers, and the test would measure memorisation of the test papers, not generalisation. Phase 2 prevented this by fixing the split before any question was written, so every test question uses evaluation papers only; retrieval still searches all 150, so the training papers also act as distractors at test time.
  3. **Carve validation by paper.** Split the 50 training papers (seed 0, sorted ids first) into `train_papers` (e.g. 40) and `val_papers` (e.g. 10). The dev metrics used for hyperparameter choices come from `val_papers`. Do this once and freeze it.
  4. **Freeze.** Write `data/train/splits.json` = `{"eval_papers": [...], "train_papers": [...], "val_papers": [...], "source_sha256": <hash of eval/splits.json>, "created": ...}`. If the hash of `eval/splits.json` ever differs from the stored one, stop.
  5. Write the leakage tests in `tests/test_splits.py` (these run in CI with fixtures, no models):
     - `train_papers`, `val_papers`, `eval_papers` are disjoint and together cover the corpus; `train_papers` + `val_papers` equals the 50 training papers;
     - no evidence or source-passage paper in `eval/questions.jsonl` is in `train_papers` or `val_papers` (`rag eval check` already enforces the other direction);
     - a function `assert_no_leak(rows, splits)` raises if any training row's `paper_id` is in `eval_papers` (call it at the start of every training script).
  6. **Near-duplicate check (do after 5.3):** for every training query, compute its embedding similarity to every test question; report the maximum. Any training query with cosine >= 0.9 to a test question is dropped and counted (different papers can cover the same topic).
  7. *Optional advanced note (skip on a first pass):* with only 50 training papers, the fine-tuned models see a third of the corpus. If you later want to use all 150 papers for training, 2-fold cross-fit is the alternative: assign papers to two folds, train one model per fold, and evaluate each only on questions whose evidence papers are all in the other fold (about 10-20% of questions are lost, and training cost doubles). It would also require a new split file and a redone test set, so it is out of scope here.
- **Hints for the tutor:** ask the learner to explain why splitting by question would leak ("neighbouring chunks of the same paper share facts"). Misconception: "the test questions are generated from passages, not chunks, so chunks are safe." The passages still came from those papers. Check-your-understanding: "Phase 3 chose its best chunker on the test set. Does that matter here?" (Yes, mild optimism for all models equally; that's why finalists only.)
- **Acceptance check:** `uv run rag train split --config configs/p5_data.yaml` prints the counts (100 eval, 40 train, 10 val); `uv run pytest tests/test_splits.py` passes; `data/train/splits.json` exists and `eval/splits.json` is unchanged.
- **Common pitfalls:** regenerating or editing `eval/splits.json`; comparing ids with and without version suffix; letting a top-up question or a few-shot example come from a training paper; carving val by chunk or row instead of by paper.

### Step 5.2: Generate synthetic queries (overnight)

- **Goal:** for each training chunk, have the local 8-9B model write 2 search queries a researcher might type, answerable from that chunk.
- **Why:** you have no click logs or labelled pairs; this is the standard "synthetic query generation" recipe (Promptagator, InPars, GPL; see Reading list).
- **Mode:** prompt design YOU WRITE; runner AI MAY WRITE (it is `run_batch` with a work function).
- **Files:** `prompts/synth_query_v1.txt`, `src/rag/train/synth_queries.py`, output `data/train/queries.raw.jsonl`.
- **Instructions:**
  1. **Chunk pool.** Chunks from `train_papers` + `val_papers` only, from the **best Phase 3 chunk config** (its chunk hash `chunks.parquet`). Record the chunk hash in every output row. Skip chunks that are mostly references/tables of numbers, under ~80 tokens, or boilerplate (acknowledgments, ethics statements).
  2. **Size the job.** Measure the 8-9B model's seconds per chunk on 20 chunks first (prompt ~700 tokens in, ~100 tokens out; your Phase 0 tokens/s tells you). Hours = chunks x seconds / 3600. Pick the number of chunks so the job takes one or two nights (target: **3,000-6,000 chunks, 2 queries each**; fewer is fine if your train papers have fewer chunks, just use all of them). One call returns **both** queries to amortize prompt processing.
  3. **Model choice.** Use a model that is **not** the one that wrote your test questions (`qgen_model` in `configs/eval.yaml`) if you have a second candidate pulled: this reduces style correlation between train queries and test questions. If you only have one, vary the prompt and few-shot examples and note the limitation in the report. One model in memory at a time: stop Ollama's other models first (`ollama ps`).
  4. **Prompt (you write it; requirements):**
     - Input: paper title, section name, chunk text.
     - Ask for **2 different queries**: one natural-language question, one short keyword-style query (how people actually search). Both must name the specific method, dataset, metric or system (no "the paper", "this method", "the authors", "the passage above").
     - They must be answerable **from this chunk alone** and **not** answerable by general knowledge.
     - Return JSON through the API's structured-output option: `{"queries": [{"style": "question"|"keyword", "text": str}, ...]}`.
     - 4-6 few-shot examples **you write yourself from train-split papers**. Do not copy any test question, and do not use text from test papers.
     - Forbid copying 8+ consecutive words from the chunk (copied queries make lexical matching trivially easy and don't teach semantics).
  5. **Runner.** `run_batch(items=chunks, key_fn=lambda c: sha256(c.id + model + "synth_query_v1"), work_fn=..., out_path="data/train/queries.raw.jsonl")`. Each result row: `{chunk_id, chunk_hash, paper_id, queries[], model, prompt_version}`. Overnight command:
     ```bash
     caffeinate -i uv run rag train synth --config configs/p5_data.yaml --queries-per-chunk 2
     ```
     The machine must be on power with the lid open. Re-running resumes.
  6. Look at 30 outputs yourself before leaving it overnight (first 20 minutes): are queries specific? Are they leaking the chunk's wording? Fix the prompt, bump `prompt_version` to `v2` (never edit in place; keys change, so old results are not reused).
- **Hints for the tutor:** explain why synthetic data works (the LLM sees the chunk and writes a question the chunk answers, so the label is known by construction) and why it is biased (the question always matches the chunk's wording and topic; real questions are vaguer). Ask: "what happens to the model if 20% of the queries are generic, like 'What is the main contribution?'" (many chunks match equally, so the label is noise).
- **Acceptance check:** after the first 20 minutes, `wc -l data/train/queries.raw.jsonl` > 0 and `jq -r '.queries[].text' data/train/queries.raw.jsonl | head -20` shows specific queries. After the full run, >= 90% of rows have `ok: true`.
- **Common pitfalls:** thinking text in output (the 8-9B may be a Qwen model; the Phase 0 `LLMClient` strips it, so use it); using chunks from test papers by forgetting the split filter (call `assert_no_leak`); a job that is not resumable because the key omits the prompt version; heat throttling (long runs slow down; measure tokens/s over time).

### Step 5.3: Filter and deduplicate the queries

- **Goal:** keep only queries that are specific, self-contained and plausibly answered by their chunk.
- **Why:** noisy pairs are the main reason synthetic-data training fails. Quality over quantity.
- **Mode:** YOU WRITE.
- **Files:** `src/rag/train/filter_queries.py`, `tests/test_filter_queries.py`, output `data/train/queries.jsonl`.
- **Instructions:** implement `filter_queries(rows, chunks, retriever, test_questions) -> (kept, rejected_with_reason)` with these rules, **applied in this order, each logged with a count**:
  1. **Format:** 4 to 40 words; valid JSON; both styles present.
  2. **Leak phrases (regex):** "the passage", "this paper", "the text", "the authors", "above", "the following", "this chunk", "this section" -> reject.
  3. **Copy check:** longest common word-run with the chunk text <= 7 words.
  4. **Dedupe:** exact duplicates (lowercase, strip punctuation) and near-duplicates (embedding cosine >= 0.92 between queries of **different chunks** -> they are ambiguous, drop both).
  5. **Round-trip consistency (loose):** run the off-the-shelf dense retriever (Phase 3 baseline) over **train+val chunks only**; keep the query only if its source chunk is in the **top 20**. (This is the Promptagator-style filter. Keep it loose: a strict top-1 filter throws away exactly the hard examples you want, and only keeps pairs the old model already solves.) Count and report how many fail; read 20 failures to see if they are bad queries or hard-but-fine ones.
  6. **Test-set near-duplicate check** from 5.1 step 8.
  7. **Split into train and dev:** queries whose source chunk is in `val_papers` go to `data/train/queries.dev.jsonl` (used for the InformationRetrievalEvaluator and hyperparameter choices); the rest to `queries.jsonl`.
- **Hints for the tutor:** why not filter with top-1? (selection bias toward easy pairs; the model learns nothing). Ask the learner what fraction they expect to fail round-trip and why (about 10-25% is typical for a corpus of near-duplicate papers).
- **Acceptance check:** `uv run pytest tests/test_filter_queries.py` passes (tests: leak regex, copy-run length, dedupe both ways, dev/train separation, no test paper). Printed funnel: raw -> after each rule -> final. Expect to keep 60-85%.
- **Common pitfalls:** running round-trip against an index that contains test-paper chunks (use the full corpus index for retrieval, but only judge the source chunk's rank; that is fine and realistic. Just never *train* on test-paper chunks); embedding the queries with the wrong prefix for the filter retriever.

### Step 5.4: Mine hard negatives (and audit the false-negative rate)

- **Goal:** for each (query, positive chunk), pick 1-3 hard negatives from the corpus using your own retriever.
- **Why:** hard negatives give the largest gains per example in contrastive training; false negatives cause the largest damage. You will measure both.
- **Mode:** YOU WRITE.
- **Files:** `src/rag/train/mine_negatives.py`, `prompts/fn_audit_v1.txt`, `tests/test_mine_negatives.py`, output `data/train/negatives.jsonl`, audit `runs/train/fn_audit.md`.
- **Instructions:**
  1. **Which retriever mines.** Use the off-the-shelf `bge-small` dense retriever (or your Phase 3 best dense model) over **train+val chunks only** (an index built from just those chunks: negatives must also come from non-test papers, or you would train on test-paper text). Note the consequence: with only 50 training papers, the pool of plausible negatives is small. Pool = chunks of train+val papers, roughly 1,500-2,000 chunks (about a third of the ~5,000 chunks in the corpus).
  2. **Candidate generation.** For each (query, positive), take the top 50 by dense score, **excluding**:
     - the positive itself;
     - chunks from the **same paper within +-1 chunk index** of the positive (overlap of 64 tokens means a neighbour often contains the answer's tail);
     - chunks whose text overlaps the positive's by > 50% (duplicate or near-duplicate: use word-set Jaccard);
     - chunks with a score > 0.95 x the positive's score (**positive-aware margin**, from NV-Retriever: a too-close negative is more likely a false negative).
  3. **Sampling.** From the remaining candidates, skip ranks 1-3 (most likely false negatives) and sample **3 negatives from ranks 4-30** uniformly. Record rank and score for each.
  4. **Also record** a `random_negative` (any train chunk) for the ablation "hard vs random" in the experiments.
  5. **Optional stronger filter** (do it if the audit shows > 5% false negatives): score each (query, negative) with `bge-reranker-base` and drop negatives whose reranker score is above the **median reranker score of the positives**. Note the circularity: a reranker that you later compare against should not define "truth" for the evaluation; here it only filters training data, which is fine.
  6. **False-negative audit (the learning core of this step).** Sample **200 mined negatives**, stratified by rank band (4-10, 11-20, 21-30). For each, ask the 8-9B judge model (prompt `fn_audit_v1.txt`: given query and chunk, JSON `{reason, verdict: "answers"|"partial"|"no"}`; reason first). Report the false-negative rate (`answers` + `partial`) per band, with a bootstrap interval. **Then read 20 flagged ones yourself** (the judge is unvalidated for this task; your labels are the check; compute agreement on those 20 as a sanity check, and say so in the report). Decide: if the FN rate in the 4-10 band is > ~10%, start negatives at rank 10, or add the reranker filter.
- **Hints for the tutor:** hard negatives are "just below the answer"; ask what happens if the margin is too tight (false negatives) or too loose (negatives are easy). Explain "positive-aware" in one sentence. A good check question: "Why exclude same-paper neighbours when same-paper chunks are often the best hard negatives?" (They are the best *and* the most likely false negatives. Keep same-paper chunks that are **not adjacent**, since a different section of the same paper is a good hard negative.)
- **Acceptance check:** `uv run pytest tests/test_mine_negatives.py` (tests: positive and neighbours never selected; margin rule; no test paper in negatives; sampling deterministic with seed 0). `runs/train/fn_audit.md` contains the FN rate per rank band.
- **Common pitfalls:** mining from an index that includes the query's own paper only partly; chunk ids vs row indices off by one after dropping chunks; using the finetuned model to mine and then evaluating on the same split without noting it (on-policy re-mining is a valid round-2 experiment: mine with the fine-tuned model and retrain; it must be logged as a separate run).

### Step 5.5: Build the training files and check truncation

- **Goal:** produce the exact files the trainers read, plus basic statistics.
- **Mode:** AI MAY WRITE.
- **Files:** `src/rag/train/build_datasets.py`; outputs in `data/train/`.
- **What the generated code must do:**
  - `triplets.train.jsonl`: one row per (query, positive, negative) with columns `anchor`, `positive`, `negative` (exact column names the trainer expects for the loss; check: sentence-transformers training overview, "dataset format must match the loss"), plus `paper_id`, `chunk_id`, `negative_chunk_id` for traceability. Query text gets the embedder's query prefix at **train time through the dataset**, so training sees exactly what inference sees. For `bge`, prepend the instruction (or none) consistently with `embedding/st.py`.
  - `pairs.train.jsonl`: (anchor, positive) only, for the "no hard negatives" ablation.
  - `pointwise.train.jsonl`: `(query, passage, label)` rows for the reranker: per query 1 positive (label 1) + 4 hard negatives (label 0) + 1 random negative.
  - `*.dev.jsonl`: the same from `queries.dev.jsonl`, plus `dev_ir.json` = `{queries: {qid: text}, corpus: {cid: text}, relevant: {qid: [cid]}}` for the IR evaluator (corpus = all val-paper chunks plus a sample of train chunks).
  - A stats table: counts per file, mean tokens per query and per chunk, **bge-tokenizer truncation rate at 512 tokens**, **a leakage assertion** (`assert_no_leak` on every file).
  - Write a `data_manifest.json` with the chunk hash, split hash, generator model, prompt version and counts; log it as an MLflow artifact in every training run (experiment `rag-train`).
- **Acceptance check:** `uv run rag train build` prints the stats table and exits 0; `jq` on each file shows the expected columns; truncation rate printed.
- **Common pitfalls:** extra columns in the training dataset (the trainer treats every non-label column as an input text column; keep ids in a separate file or drop them before training; check: how your sentence-transformers version handles extra columns); duplicates of the same positive within a batch.

### Step 5.6: Fine-tune `bge-small` on the Mac (MPS)

- **Goal:** train `bge-small` on the triplets in about an hour or two on the M5.
- **Why:** the smallest end-to-end run; you learn the training API and the knobs before spending Kaggle hours.
- **Mode:** the script is AI MAY WRITE; **the hyperparameters and their justification are YOU WRITE**.
- **Files:** `src/rag/train/train_embedder.py`, `configs/p5_embed_small_v1.yaml`.
- **API (sentence-transformers v3+; check: `uv pip show sentence-transformers` and the "Training Overview" page on sbert.net, since signatures move):**
  ```python
  from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
      SentenceTransformerTrainingArguments)
  from sentence_transformers.losses import MultipleNegativesRankingLoss
  from sentence_transformers.training_args import BatchSamplers
  from sentence_transformers.evaluation import InformationRetrievalEvaluator
  from datasets import load_dataset

  model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=get_device())
  model.max_seq_length = 512
  loss = MultipleNegativesRankingLoss(model, scale=20.0)   # or CachedMultipleNegativesRankingLoss
  args = SentenceTransformerTrainingArguments(
      output_dir="models/embed-bge-small-ft-v1", num_train_epochs=1,
      per_device_train_batch_size=32, learning_rate=2e-5, warmup_ratio=0.1,
      batch_sampler=BatchSamplers.NO_DUPLICATES,
      eval_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=100,
      save_total_limit=2, logging_steps=20, seed=0, report_to="mlflow", run_name="p5-embed-small-v1")
  trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds,
      eval_dataset=dev_ds, loss=loss, evaluator=ir_evaluator)
  trainer.train(); model.save_pretrained("models/embed-bge-small-ft-v1/final")
  ```
  The older `model.fit(...)` API is legacy; use the Trainer. Datasets must have columns in the order the loss expects (anchor, positive, negative).
- **Hyperparameters and why (state them in the config and defend them in the report):**

  | Setting | Start | Reasoning |
  |---|---|---|
  | learning rate | 2e-5 (try 1e-5 and 5e-5 only if dev recall says so) | full fine-tuning of a pretrained encoder: small LR avoids destroying its general knowledge; 2e-5 is the usual range for bge-style models |
  | epochs | 1, then 2-3 if dev recall@10 still rises | with a few thousand pairs, more than 3 epochs overfits to the synthetic style; watch dev not train loss |
  | batch size | 32 on MPS (try 64 with `CachedMNRL` if memory allows) | in-batch negatives scale with batch size; 512-token inputs on a 16 GB fanless Mac limit it; use gradient caching rather than gradient accumulation (accumulation does **not** add in-batch negatives) |
  | scale | 20 | default (temperature 0.05); lower = softer, rarely worth tuning |
  | warmup | 10% | stabilises early steps |
  | precision | fp32 on MPS (fp16 AMP on MPS is unreliable; check: current PyTorch notes) | `bf16` is for Ampere+ GPUs; T4 supports fp16 only |
  | max_seq_length | 512 | matches chunk size; lower values truncate |
  | seed | 0 | reproducibility; add `data_seed` too |

  Run in the background-friendly way: `taskpolicy -b caffeinate -i uv run python -m rag.train.train_embedder --config configs/p5_embed_small_v1.yaml`. Expect it to throttle; record wall-clock time and peak memory (`/usr/bin/time -l` prints peak resident set size).
- **Overfitting checks:** (a) dev `InformationRetrievalEvaluator` (recall@10, nDCG@10 on val-paper queries) every 100 steps; best checkpoint by dev nDCG@10 (`load_best_model_at_end=True`, `metric_for_best_model="eval_<evaluator name>_cosine_ndcg@10"`; check the exact metric key printed in the logs); (b) train loss falling while dev stalls = stop; (c) the **general-ability check**: compute recall on the off-the-shelf test run for a handful of questions to see nothing collapsed; (d) a weight-interpolation sanity run: average the fine-tuned and base weights 50/50 (`theta = 0.5*theta_ft + 0.5*theta_base`) and evaluate; if it beats the fine-tuned model on test-set recall you overfit the synthetic style (this is the WiSE-FT idea; cheap and informative).
- **Hints for the tutor:** why gradient accumulation cannot replace batch size here (the softmax is over the batch). Ask: "What does `NO_DUPLICATES` guard against and what would you see in the loss if you forgot it?" (a spurious floor: some rows can never get below a value).
- **Acceptance check:** training finishes; `models/embed-bge-small-ft-v1/final` exists; dev nDCG@10 for the fine-tuned model is higher than for the base `bge-small` **on the dev set** (printed by the evaluator at step 0 and at the end). If it is not, do not proceed to Kaggle: debug data (read 20 pairs; is the positive really the answer?).
- **Common pitfalls:** MPS out-of-memory at batch 32 with 512 tokens (lower to 16 or switch to `CachedMNRL` with `mini_batch_size=8`); MPS ops silently falling back to CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1` hides it; watch speed); the learner forgetting `get_device()`; leaving other models loaded in Ollama while training (RAM pressure: `ollama stop <model>` first).

### Step 5.7: Fine-tune `bge-base` on Kaggle (CUDA)

- **Goal:** the same recipe with the bigger model on a free T4/P100.
- **Why:** `bge-base` is the stronger model and the stronger comparison; this also practises the Kaggle workflow you need in Phase 6.
- **Mode:** notebook/script AI MAY WRITE; you decide hyperparameters (carry over 5.6; changes need a reason).
- **Files:** `scripts/kaggle/train_embedder_kaggle.py` (same code as `train_embedder.py`, reading a Kaggle Dataset), `configs/p5_embed_base_v1.yaml`.
- **Instructions:**
  1. **Create a private Kaggle Dataset** `rag-p5-data` containing `triplets.train.jsonl`, `triplets.dev.jsonl`, `dev_ir.json`, `data_manifest.json` (queries and chunk text from the papers; the data contains paper text, so keep it **private** and do not publish it: arXiv licences vary). Upload with the Kaggle UI or `kaggle datasets create` (check: `kaggle --help`; the CLI needs an API token in `~/.kaggle/kaggle.json`, which must not enter git).
  2. New notebook: **Accelerator = GPU T4 x1** (P100 also works; check the dropdown), **Internet = On** (to pip install and download the model). Attach your dataset. Install: `pip install -q -U sentence-transformers datasets` (check the installed Torch/CUDA version first; do not upgrade torch on Kaggle unless you must).
  3. Differences from the Mac run: `fp16=True` (T4 has no usable bf16); `per_device_train_batch_size=64` with `CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)` for a larger effective batch; save to `/kaggle/working/` (outputs persist only if you "Save Version" or use the Output tab; Kaggle's working-directory limit is about 20 GB, check).
  4. **Checkpointing:** `save_steps=200`, `save_total_limit=2`; also `trainer.train(resume_from_checkpoint=...)` if a previous version's output is attached as a dataset input. A `bge-base` run on a few thousand triplets is minutes to an hour, so this is mostly rehearsal for Phase 6.
  5. Run as **"Save & Run All (Commit)"** for long jobs so it continues without your browser open (check: Kaggle docs on session limits; interactive sessions time out; GPU quota is about 30 h/week, unofficial).
  6. Download the output model folder, put it under `models/embed-bge-base-ft-v1/`, and verify the SHA-256 of `model.safetensors` is recorded in your report.
- **Acceptance check:** `models/embed-bge-base-ft-v1/` loads with `SentenceTransformer(path)`; dev nDCG@10 beats base `bge-base`; MLflow run logged (`rag-train`, run name `p5-embed-base-v1`) with wall-clock time.
- **Common pitfalls:** forgetting to turn Internet on; `fp16` NaN loss (lower LR to 1e-5, or train in fp32 for the small model); the GPU session dying with no checkpoint saved (set `save_steps` low); dataset path (`/kaggle/input/<name>/...`) differences; accidentally leaving a Kaggle token in the notebook.

### Step 5.8: Train the cross-encoder reranker

- **Goal:** fine-tune `bge-reranker-base` (Kaggle) and optionally a MiniLM cross-encoder (Mac) on your domain.
- **Why:** rerankers are the largest single quality jump in most RAG stacks (you measured it in Phase 3); a domain-tuned one can add more.
- **Mode:** script AI MAY WRITE; **the data design (what the negatives are, the label balance) is YOU WRITE**.
- **Files:** `src/rag/train/train_reranker.py`, `scripts/kaggle/train_reranker_kaggle.py`, `configs/p5_rerank_v1.yaml`.
- **API (sentence-transformers v4+; check: sbert.net "Cross-Encoder Training Overview"):**
  ```python
  from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
      CrossEncoderTrainingArguments)
  from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
  from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
  model = CrossEncoder("BAAI/bge-reranker-base", num_labels=1, max_length=512)
  loss = BinaryCrossEntropyLoss(model)         # pos_weight=torch.tensor(...) optional
  args = CrossEncoderTrainingArguments(output_dir="models/rerank-bge-base-ft-v1",
      num_train_epochs=1, per_device_train_batch_size=16, learning_rate=2e-5,
      warmup_ratio=0.1, fp16=True, eval_strategy="steps", eval_steps=200, save_steps=200,
      save_total_limit=2, seed=0, report_to="mlflow")
  ```
  Dataset columns: `query`, `passage` (or the names your loss expects), `label` (float 0/1). Class names above are as I know them; **check by importing them**; if a name is missing, `dir(sentence_transformers.cross_encoder)` shows the current API.
- **Data design decisions you must make and write down:**
  1. **Negative source.** Negatives for the reranker should be what the **retriever actually returns** (top 50 from the system's first stage), not only embedder-hard negatives: the reranker's job is to fix the first stage's mistakes. Use the mined negatives from 5.4 **plus** the top-10 non-positive results from the Phase 3 hybrid retriever (same exclusion rules for neighbours and margins).
  2. **Label balance.** 1 positive : 4-7 negatives per query. A reranker trained 1:1 gives poorly calibrated scores; calibration doesn't matter for ranking but matters if you later threshold scores for "refusal" (Phase 7).
  3. **False-negative handling.** Apply the same margin/reranker filter as 5.4. Cross-encoders are more sensitive to false negatives than bi-encoders (they learn to push the answer chunk down).
  4. **Dev evaluator:** `CrossEncoderRerankingEvaluator` over `dev_ir.json` (rerank each dev query's top-30 first-stage candidates; metric nDCG@10, MRR@10; the exact constructor arguments are version-dependent; check).
- **Hyperparameters:** LR 2e-5 (1e-5 for the pretrained `bge-reranker-base`: it is already trained, so go gentler), 1 epoch (2 max), batch 16 at `max_length` 512 on a T4 with fp16. Starting from an already-trained reranker means the risk is **degrading** it: always evaluate the zero-step model on dev first (the step-0 number) and keep the best checkpoint.
- **Latency note:** record milliseconds to rerank 50 candidates on the Mac (MPS) for each reranker size. A 278M reranker at 512 tokens x 50 pairs is seconds per query on a fanless Air; this is a real cost in `rag eval retrieval` time and in Phase 9 latency. MiniLM-size rerankers are about 10x faster.
- **Acceptance check:** the model loads (`CrossEncoder(path).predict([(q, p)])` returns a float); dev nDCG@10 at the best checkpoint >= step-0 baseline; latency per query recorded.
- **Common pitfalls:** label dtype (must be float for BCE); `max_length` too small truncating the chunk; sorting scores ascending by mistake in the wrapper (higher = more relevant); training positives that also appear as negatives for another query in the same file (fine) vs for the **same** query (bug; test for it).

### Step 5.9: Plug the models in (in-process Embedder and Retriever)

- **Goal:** `configs/p5_*.yaml` selects the fine-tuned embedder and reranker; the evaluation harness is unchanged.
- **Why:** design principle 1 and 3: new models must not require harness changes. This proves the interface was right.
- **Mode:** AI MAY WRITE the glue; the **tests are YOU WRITE**.
- **Files:** `src/rag/embedding/st.py`, `src/rag/retrieval/rerank.py`, `src/rag/config.py` (extend `EmbedderConfig.kind` with `"st"`, add `RetrieverConfig.kind` value `"rerank"` with fields `inner`, `model`, `top_in`), `tests/test_st_embedder.py`.
- **What the code must do:**
  - `SentenceTransformerEmbedder(model_path, query_prefix="", doc_prefix="", batch_size=32, device=None)` implementing `embed_documents`, `embed_queries`, `name` (include a short hash of the model folder in `name` so caches are not reused across model versions: **cache keys must include the model identity**, or the Phase 1 embedding cache will serve stale vectors). Normalise to unit length; `model.encode(..., normalize_embeddings=True)`. Load once; use `get_device()`. Sort texts by length before batching for speed (restore order after).
  - `CrossEncoderReranker(inner: Retriever, model_path, top_in=50, top_out=20)` implementing `Retriever`: call `inner.retrieve(query, top_in)`, score all pairs with `CrossEncoder.predict(batch_size=16)`, return the top `top_out` as `ScoredChunk(retriever="rerank:<name>")`, with the rerank score. Batched prediction; no model reload per query.
  - **Config hash:** the model path is in the config, so it is in the hash. Name model folders with a version suffix (`-v1`, `-v2`) and **never overwrite a folder** with a retrained model, or the hash will not change while the model does. Better: put the SHA-256 of the weights file in the config as `model_sha256` and verify at load.
  - Memory rule: the embedder (33M-109M) and reranker (278M) are small; they do not count as "4B+ models". But **stop Ollama models when running big in-process batches** to avoid memory pressure.
  - Tests (no real weights): a tiny random `SentenceTransformer` built in the test (e.g. from a few-line `models.Transformer`-free module or a monkeypatched `encode`) checking normalisation, order preservation after length sorting, prefix application; reranker with a fake scorer checking it reorders correctly and returns `top_out`.
- **Acceptance check:** `uv run rag index configs/p5_embed_small_ft.yaml` builds an index (embedding all chunks with the fine-tuned model; time it); `uv run rag eval retrieval configs/p5_embed_small_ft.yaml` runs with no harness code changes; `uv run pytest tests/test_st_embedder.py tests/test_rerank.py` passes on Ubuntu CI (no GPU, no weights).
- **Common pitfalls:** query/document prefix mismatch between training and inference (the model "works" but recall drops 5-10 points: the most common silent bug); a stale embedding cache; not setting `model.eval()`/using `torch.no_grad()` in a hand-written scorer (use the library's `predict`); embedding dimension mismatch when loading an index built by another model (the index folder is keyed by embedder name, so it should not collide: test it).

### Step 5.10: Evaluate against the Phase 3 off-the-shelf models

- **Goal:** a decision-grade comparison on the held-out test set.
- **Why:** the project's rule 1. This is also where honest negative results are written down.
- **Mode:** YOU WRITE (the analysis; the commands are fixed).
- **Instructions:**
  1. Define configs (all with the **same** chunker, k, top_n, generator; only the named component changes): see Experiments table E1-E12.
  2. Screen with `uv run rag eval retrieval configs/<c>.yaml` (minutes). Compare with `uv run rag eval compare configs/<a>.yaml configs/<b>.yaml`. The test set is the full Phase 2 scoreable set (all questions come from evaluation papers).
  3. **Primary metrics:** full recall@5 and nDCG@10 (overall). Secondary: MRR@10, recall@20 (matters for reranker input), per-type results, hand-written-50 subset only.
  4. **Decision rule:** a model is "better" only if the paired-bootstrap 95% interval of the recall@5 (or nDCG@10) difference **excludes zero**. Otherwise "no clear difference". With ~170 answerable questions, expect to need roughly +5 points to see it.
  5. **Per-question diff analysis (the learning part):** list the questions where fine-tuned wins and loses vs baseline (by `found_at` rank). Read 10 of each. Are the wins on acronym-heavy queries? Do the losses concentrate in one question type (table, comparison)? Write down a hypothesis for each pattern and check it with a count.
  6. **Finalists only:** for the best retrieval config (fine-tuned embedder + fine-tuned reranker, if they win), run one `rag eval run` to see downstream answer quality (this needs the judge and a night). Only decide "ship" after that.
  7. **Latency and cost table:** index build time, query embedding latency, rerank latency per query, model size on disk.
  8. If your models do not beat off-the-shelf: that is a valid outcome ("done when ... or you can explain exactly why they don't"). Candidate explanations to test: too little/narrow data (data-size ablation, E7); synthetic-style mismatch (hand-written-50 subset vs the rest); truncation mismatch; false negatives (E6); the baseline is already near ceiling (recall@20 > 0.95 means the room is in ranking, so look at reranker and MRR instead).
- **Acceptance check:** a results table in `reports/phase5.md` with intervals, one MLflow run per config (`rag-eval`), a decision per row.
- **Common pitfalls:** comparing a fine-tuned embedder with the base model on different chunk configs; changing two things at once (embedder + reranker) without the single-change rows; reporting the best of many test-set runs (log the count of runs you made on the test set); forgetting that Phase 3's best pipeline is a *hybrid + reranker* system (compare like with like, and test the fine-tuned embedder inside hybrid search, not only alone).

### Step 5.11: Phase report

Fill `reports/phase5.md` from the template at the end of Part A. Commit `eval/splits.json`, configs, prompts, code, and the report. Do **not** commit `data/train/`, `models/`, or paper text.

## A5. Experiments to run and record

All use the Phase 2 harness. Training runs log to MLflow experiment `rag-train` (run name `p5-<what>`); evaluation runs go to `rag-eval` as always. Screen with `rag eval retrieval`; finalists with `rag eval run`; decide with `rag eval compare`.

| # | Question | Changes | Fixed | Metric | Decision rule |
|---|---|---|---|---|---|
| E1 | Baselines | `bge-small` base; `bge-base` base; `nomic-embed-text`; Phase 3 best hybrid; + `bge-reranker-base` | chunks, k | recall@5, nDCG@10 per model | reference rows (reuse Phase 3 runs if configs match) |
| E2 | Does fine-tuning `bge-small` help? | `bge-small` base vs `p5-embed-small-v1` | data, chunks | recall@5, nDCG@10 (paired) | CI excludes 0 |
| E3 | Does model size matter? | fine-tuned `bge-base` vs fine-tuned `bge-small` | data | same | CI excludes 0; weigh index time |
| E4 | Fine-tuned vs the best off-the-shelf | `ft bge-base` vs best of E1 (off-the-shelf) | all else | same + per type | ship only if CI excludes 0 and no type regresses badly |
| E5 | Do hard negatives matter? | pairs only vs triplets (mined) vs triplets (random neg) | model, LR, epochs | dev nDCG@10 + test recall@5 | keep the simplest that is not worse |
| E6 | False-negative filtering | mined negatives with/without margin + reranker filter | model, data | dev + test; FN rate from audit | adopt filter if dev improves |
| E7 | Data size | 500 / 1,000 / 2,000 / all pairs | all | test recall@5 vs N (learning curve) | plot; decide whether more data is worth another night |
| E8 | Epochs / LR | 1,2,3 epochs; LR 1e-5, 2e-5, 5e-5 (on **dev** only) | all | dev nDCG@10 | pick on dev; run test once for the winner |
| E9 | Weight interpolation (WiSE-FT) | alpha 0 / 0.5 / 1 between base and ft | | test recall@5 | if 0.5 beats 1.0, overfitting to synthetic style |
| E10 | Reranker value | off-the-shelf reranker vs fine-tuned (on the same first stage, top 50) | first stage | nDCG@10, MRR@10, rerank latency | CI excludes 0 |
| E11 | Combination | ft embedder + hybrid (BM25 + RRF) + ft reranker vs Phase 3 best | | nDCG@10, recall@5, then full `rag eval run` | finalists only |
| E12 | Synthetic-style bias | E4 on the 50 hand-written questions vs on the generated ones | | recall@5 each | a gap > noise means style bias; report |

Optional round 2: re-mine hard negatives with the **fine-tuned** model (on-policy) and retrain; compare with E4 (log as `p5-embed-base-v2-remined`).

Order: E1 (reference) -> E5 on `bge-small` (cheap, Mac) -> E2, E6, E7, E8 on the Mac -> E3, E4 (Kaggle) -> E10 -> E9, E12 -> E11.

## A6. Checkpoint quiz (Phase 5)

1. Why must the train/test split be by paper rather than by chunk or by question?
2. Phase 2 reserved 50 of the 150 papers for training before any question was written. Why does that have to happen before the questions, and what would you lose by instead training on papers the test questions already use?
3. In MNRL with batch 32 and scale 20, how many negatives does each query see, and what happens if you double the batch size? Why can't gradient accumulation do the same?
4. What does `BatchSamplers.NO_DUPLICATES` prevent? Give a concrete example from your data.
5. Write the loss for row i of the similarity matrix. If the positive's similarity is 0.60 and two negatives are at 0.58 and 0.55, what is the loss at scale 20 (approx.)?
6. What is a false negative in hard-negative mining? Name three ways your pipeline reduces them.
7. Why is a strict "source chunk must be top-1" round-trip filter a bad idea?
8. Code reading: `negatives = [c for c in top50 if c.id != pos.id][:3]`. What is wrong with this as a hard-negative miner?
9. A fine-tuned bge-small gets +9 recall@5 on the generated questions but +1 on the hand-written 50. What are two explanations and how would you tell them apart?
10. Why does the cross-encoder only rerank the top 50 rather than the whole corpus? Estimate the cost of scoring all roughly 5,000 chunks.
11. What happens if training used the query prefix `Represent this sentence for searching relevant passages: ` and the Embedder at inference does not? How would it show up?
12. Your fine-tuned embedder improves dev nDCG@10 by 12 points but test recall@5 by 2 (CI includes 0). Name three reasons the dev gain doesn't transfer.
13. Why is the phrase "recall@20 is already 0.96" relevant to deciding whether to train a better embedder?
14. You retrain the embedder and overwrite `models/embed-bge-small-ft-v1/`. What goes wrong in the harness, and how do you prevent it?

### Answers (tutor only) (Phase 5)

1. Neighbouring chunks of one paper share vocabulary, entities and facts; chunk- or question-level splits let the model memorize the test papers, so the test measures memorization.
2. If the split were decided after the questions, random passage sampling would touch most papers and leave few or none to train on; you would be forced into cross-fit or a smaller test set. Training on papers that test questions use leaks them (memorisation). Fixing the split first (100 evaluation / 50 training) avoids both; the cost is that models train on only 50 papers.
3. 31 in-batch negatives (plus any explicit hard negative). Doubling gives 63 negatives (harder task, usually better). Gradient accumulation sums gradients from separate small softmaxes; each still sees only its own mini-batch negatives. Use GradCache (`CachedMNRL`).
4. The same chunk appearing twice in a batch becomes a "negative" for its own query (two queries generated from one chunk). Loss then has an irreducible floor and pushes the model the wrong way.
5. Logits = [12.0, 11.6, 11.0]. exp: 162755, 109098, 59874; sum = 331727; loss = -ln(162755/331727) = 0.71.
6. A mined negative that actually answers the query. Mitigations: exclude neighbours/overlaps; skip top ranks; positive-aware score margin; reranker/LLM filter; the audit sample.
7. It keeps only pairs the baseline already solves; the model gets no hard examples and the data distribution is biased toward easy queries. Use a loose top-20.
8. It includes rank-1 results (very likely false negatives), neighbours of the positive, near-duplicates, and has no margin or sampling; plus it takes the top 3, which are all very similar to the positive and to each other.
9. (a) Style bias: synthetic queries resemble the generator's style so the model learned that style; (b) noise: n=50 gives a wide interval. Distinguish by comparing the intervals (is the difference between subsets significant?), by training with a different generator model or prompt, and by checking whether hand-written queries are more vague or shorter.
10. A cross-encoder needs one forward pass per (query, chunk) pair, with the pair at up to 512 tokens. about 5,000 passes per query would take a minute or more on the Mac. Bi-encoder retrieval makes it cheap to narrow to 50 first.
11. Query embeddings fall in a slightly different region than the ones the model was trained to match; recall drops several points without any error. Prevention: a single place (the Embedder) owns prefixes, plus a test.
12. The dev set is synthetic (generated by the same prompt) and comes from few papers; hyperparameters were tuned on dev (selection bias); test questions are differently styled; the test set has multi-hop/table/comparison types dev lacks; test noise (n ~ 170).
13. If the right chunk is already in the top 20 for 96% of questions, an embedder can only improve ranking within the top 20, which a reranker does better; the headroom for embedder training is small, so measure MRR/recall@5 and consider the reranker first.
14. The config (and its hash) is unchanged, so results are attributed to the old model, caches may be reused, and runs are not reproducible. Prevention: versioned folder names, `model_sha256` in the config, the model identity in the embedder `name` used for cache folders.

## A7. Reading list (Phase 5)

| Reading | What to look for | Supports |
|---|---|---|
| Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training" (E5, 2022) | How in-batch negatives, temperature and large batches are used; the pre-training recipe your fine-tuning builds on | 5.6, 5.7 |
| Karpukhin et al., "Dense Passage Retrieval" (2020) | In-batch + BM25 hard negatives and their effect | 5.4 |
| Moreira et al., "NV-Retriever: Improving text embedding models with effective hard-negative mining" (2024) | Positive-aware mining (margin) and the false-negative problem | 5.4 |
| Xiao et al., "C-Pack / BGE" (2023) | How bge models were trained; the query instruction | 5.6, A2.7 |
| Dai et al., "Promptagator" (2022); Bonifacio et al., "InPars" (2022); Wang et al., "GPL" (2021) | Synthetic query generation, round-trip filtering, domain adaptation with pseudo-labels | 5.2, 5.3 |
| Reimers & Gurevych, "Sentence-BERT" (2019) | Siamese training; why bi-encoders are cheap | A2.1 |
| Nogueira & Cho, "Passage Re-ranking with BERT" (2019) | The cross-encoder reranking setup | 5.8 |
| Hugging Face blog: "Training and Finetuning Embedding Models with Sentence Transformers v3" and "Training and Finetuning Reranker Models with Sentence Transformers v4" | Current Trainer API, dataset formats, loss choices | 5.6-5.8 |
| Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT, 2021) | Weight interpolation between base and fine-tuned | E9 |

## A8. Interview prep (Phase 5)

1. **"Walk me through how you fine-tuned an embedding model."**
   - Synthetic queries from an 8-9B LLM, filtered, hard negatives mined with my own retriever, MNRL with batch N, LR, epochs; dev set from held-out papers.
   - Cite: "N pairs from M papers, trained X minutes on the Mac / Y on a T4; recall@5 went from A to B [CI]."
2. **"How did you prevent data leakage?"**
   - Paper-level split computed from all test evidence + source passages; frozen list; CI tests; near-duplicate check; test-set top-ups restricted.
   - Cite the numbers: "the split was fixed in Phase 2: 100 evaluation papers, 50 training papers (40 train / 10 val by paper); retrieval still searched all 150."
3. **"What are hard negatives and what can go wrong?"**
   - Chunks that look relevant but aren't; false negatives; margin, neighbour exclusion, rank skip, audit.
   - Cite: "my audit found F% false negatives in ranks 4-10 vs G% in 21-30."
4. **"Bi-encoder vs cross-encoder: when do you use each?"**
   - Cost model; retrieve-then-rerank; latency numbers from my Mac (ms per 50 pairs).
5. **"Did the fine-tuned model beat off-the-shelf? How do you know it's not noise?"**
   - Paired bootstrap on the same questions; decision rule; the CI; subsets; what it did on the hand-written 50.
6. **"Why not just use a bigger off-the-shelf embedding model?"**
   - Domain-specific terms, cost; I measured it: [numbers]; or "it didn't win; here is why".
7. **"What biases does synthetic training data introduce?"**
   - Style, lexical overlap, topic coverage; my checks (copy filter, round-trip, hand-written subset, different generator).
8. **"How would this change with 10x more data or a different domain?"**
   - Learning-curve result from E7; on-policy re-mining; larger batch; cross-encoder distillation.
9. **"What went wrong during the project?"**
   - A real item from the report: prefix mismatch, truncation, MPS fallback, stale cache, ...
10. **"How do you deploy a fine-tuned embedder?"**
    - Versioned artifacts with SHA, config-driven loading, re-embedding cost (index build time: [X min]), cache keys include the model.

## A9. Phase report template (`reports/phase5.md`)

```markdown
# Phase 5 report: trained retrieval models
Date / hours spent:

## 1. Summary (3 sentences: did my models beat off-the-shelf? by how much? at what cost?)

## 2. Split and leakage controls
- Train / val / evaluation papers: 40 / 10 / 100 (from `eval/splits.json`; note any deviation)
- Leakage tests passing: yes/no; near-duplicates dropped: _
- Test runs made against the test set in this phase: _ (list)

## 3. Synthetic data
- Generator model, prompt version, seconds per chunk, total hours, chunks used: _
- Funnel: raw _ -> format _ -> leak phrases _ -> copy _ -> dedupe _ -> round-trip _ -> final _
- 5 good and 5 bad examples (with why)

## 4. Hard negatives
- Mining retriever, margin, rank range, count
- False-negative audit: rate per rank band with CI; my agreement with the judge on 20 items
- Decision taken

## 5. Training runs (table)
| run | model | data | batch | LR | epochs | time | peak mem | dev nDCG@10 |

## 6. Results on the held-out test set (paired, 95% CI)
| config | recall@5 | nDCG@10 | MRR@10 | recall@20 | vs baseline | verdict |
Per-type table; hand-written-50 table.

## 7. Error analysis
- Where the fine-tuned models win / lose (counts + 3 examples each); hypotheses and checks

## 8. Cost table (index build time, query latency, rerank latency, disk)

## 9. What surprised me / negative results

## 10. Decision: which models go into the default config and why

## 11. Open issues / next
```

## A10. Definition of done (Phase 5)

- [ ] Phase 2's `eval/splits.json` loaded unchanged; train/val carved by paper in `data/train/splits.json`; leakage tests pass in CI; near-duplicate check logged.
- [ ] Synthetic queries generated from train-split chunks only; funnel counts recorded.
- [ ] Hard negatives mined with a margin rule; false-negative audit done with a per-band rate.
- [ ] `bge-small` fine-tuned on the Mac; `bge-base` fine-tuned on Kaggle; reranker fine-tuned; all in MLflow `rag-train`.
- [ ] Models load through `SentenceTransformerEmbedder` / `CrossEncoderReranker`; the harness was not modified; tests pass on Ubuntu CI.
- [ ] E1-E4, E5, E10 minimum run; paired comparisons with CIs; per-type and hand-written-50 results.
- [ ] A clear ship/no-ship decision per model, with an explanation if they don't beat off-the-shelf.
- [ ] `reports/phase5.md` written; quiz done; interview answers rehearsed.

## A11. Handoff (Phase 5 -> Phase 6 and later)

Phase 6 needs: `eval/splits.json` and `data/train/splits.json` (Phase 6 uses the same split: training data only from the 50 training papers); the **best retrieval config** (`configs/p5_best_retrieval.yaml`: all later generator experiments hold retrieval fixed to it); `data/train/` chunk pool and the paper split; the batch-runner patterns and Kaggle workflow (private dataset, Commit run, checkpoints); the question-generation prompt style you refined; per-model latency numbers. Phase 7 reuses the fine-tuned retriever and the reranker (and its score distribution, if you plan to threshold it for "retrieval is weak" decisions).

--------------------------------------------------------------------------------
--------------------------------------------------------------------------------


# PART B. Phase 6: Fine-Tune the Answer Model (weeks 14-15)

**Summary.** The 4B answer model is decent but not careful: it sometimes cites pages that don't support the claim, invents details, or answers when it should refuse. You will build a **distillation dataset** (the 8-9B teacher answers thousands of (question, retrieved chunks) prompts overnight; code checks and your validated judge filter them), fine-tune a **2B (and optionally 4B) Qwen3.5 student** with LoRA/QLoRA on Kaggle using Transformers + PEFT + TRL, repeat the same LoRA on the Mac with MLX-LM and compare time, memory and quality, sharpen the model with **DPO** on grounded-vs-hallucinated pairs, then **merge, convert to GGUF, load into Ollama**, and keep the Hugging Face format for vLLM (Phase 10). Everything is evaluated with the Phase 2 harness against four reference points: base, prompted, fine-tuned, teacher.

## B1. At a glance

**Time box (about 30 h of work plus overnight and Kaggle jobs, over 2 weeks):**

| Step | Hours | Mode |
|---|---|---|
| 6.1 Toolchain smoke test (architecture, chat template, thinking, LoRA targets) | 2.5 | AI MAY WRITE (you read and decide) |
| 6.2 Build the generator prompt set (questions + retrieved context) | 3 | YOU WRITE |
| 6.3 Teacher generation (overnight) | 1 + overnight | runner AI MAY WRITE |
| 6.4 Filter, assemble, split, format | 3 | YOU WRITE |
| 6.5 Baselines on the harness (base, prompted, teacher) | 1.5 + overnight | commands |
| 6.6 LoRA/QLoRA SFT on Kaggle (2B) | 3 | notebook AI MAY WRITE; configs YOU WRITE |
| 6.7 Export: merge, GGUF, quantize, Ollama | 2 | AI MAY WRITE |
| 6.8 Mac training with MLX-LM and comparison | 3 | AI MAY WRITE commands; analysis YOU WRITE |
| 6.9 4B QLoRA (stretch) | 1.5 | reuse notebook |
| 6.10 DPO pair construction | 3.5 | YOU WRITE |
| 6.11 DPO on Kaggle | 2 | notebook AI MAY WRITE |
| 6.12 Final evaluation and gap analysis | 3 | YOU WRITE |
| 6.13 Report | 1.5 | YOU WRITE |

**Prerequisites:**
- Phase 5 outputs: `eval/splits.json`, `configs/p5_best_retrieval.yaml`, the chunk pool and Kaggle workflow.
- Phase 2: validated judge (kappa per criterion in `runs/eval/judge_selection.md`), `prompts/answer_v1.txt`, `generation/citations.py` (`parse_citations`, `is_refusal`), the harness.
- Models in Ollama: `qwen3.5-4b` (answer model), the teacher (the 8-9B you chose, which was the judge or the question generator; see 6.3 on picking the teacher), enough disk (~30 GB).
- For GGUF conversion: a local clone of llama.cpp (`git clone https://github.com/ggml-org/llama.cpp`; check the current repo location) built with `cmake` (needed for `llama-quantize`).
- Kaggle account (GPU enabled, phone-verified), `HF` access (public models need no token).

**You will be able to explain afterwards:**
- LoRA: the update `W + (alpha/r) B A`, parameter counts, what rank and alpha do, which modules to adapt and why.
- QLoRA: 4-bit NF4 base weights, double quantization, paged optimizers, why gradients still flow to fp16 adapters.
- SFT on completions only (loss masking) and why prompts are not trained on.
- DPO loss, beta, the implicit reference model when training LoRA, and why DPO needs on-policy pairs.
- How distillation data is filtered, and why filtering with the same judge you evaluate with inflates results.
- Thinking-mode handling in training data and chat templates.
- Merge -> GGUF -> Q4_K_M -> Ollama, and keeping HF safetensors for vLLM.
- A defensible comparison of Kaggle CUDA vs Mac MLX (time, memory, quality).
- Over-refusal vs hallucination: the trade-off the fine-tune is tuned against.

**Runs overnight / on Kaggle:** teacher generation (one or two nights); baseline harness runs (judge on answers, one night); Kaggle SFT (about 1-3 h per run, check your measured numbers), Kaggle DPO (1-2 h); on-policy sampling for DPO pairs (Kaggle, 1-2 h); MLX training on the Mac (1-3 h, thermal-limited).

## B2. Concepts primer

### B2.1 Supervised fine-tuning (SFT) and distillation

SFT = continue training a pretrained language model on (prompt, desired answer) examples with the ordinary next-token cross-entropy loss. **Distillation (sequence-level, "hard-label")**: the desired answers are written by a stronger **teacher**; the **student** learns to imitate the text. It does not use the teacher's probabilities (that would need the same tokenizer and logit access); it uses only generated text, which is why it works across model families.

Loss is computed **only on the answer tokens** (the "completion"), not on the prompt (which is chunks plus instructions, thousands of tokens we don't want the model to learn to generate). TRL's `SFTTrainer` does this with prompt-completion datasets (check: `completion_only_loss` default in your TRL version).

### B2.2 LoRA (Low-Rank Adaptation)

A frozen weight matrix `W` (shape d_out x d_in) gets a trainable low-rank update:

```
W' = W + (alpha / r) * B @ A        A: r x d_in (random init),  B: d_out x r (zero init)
```
Because B starts at zero, the model starts exactly as the base. Only A and B train.

**Parameter count example.** One projection with d_in = d_out = 2048: full = 2048 x 2048 = 4,194,304. LoRA r = 16: 16 x 2048 + 2048 x 16 = 65,536 (1.6%). Across, say, 24 layers x 7 adapted matrices (4 attention, 3 MLP) the adapter is on the order of tens of millions of parameters, versus 2 billion frozen.

- **Rank r** = capacity of the update. 8-16 is enough for style/format/behaviour changes; 64+ for learning new knowledge (which you don't want here: the knowledge comes from the chunks).
- **alpha** scales the update by alpha/r. A common rule: alpha = 2r (r = 16, alpha = 32). Higher alpha/r = bigger effective LR on the adapter. (rsLoRA uses alpha/sqrt(r) to keep scale stable at high rank.)
- **Dropout** 0.05 on the adapter input: mild regularisation.
- **Which modules.** Original LoRA adapted only attention `q_proj, v_proj`. QLoRA found adapting **all linear layers** matters for quality. In PEFT: `target_modules="all-linear"` (check: your PEFT version; it excludes the output head). Qwen3.5 is a **hybrid** with Gated DeltaNet (linear-attention) blocks and gated-attention blocks plus a vision tower, so the layer names differ from Qwen3; **list the module names** (6.1) and either use `all-linear` or a regex that excludes `visual`/vision modules.
- **Merging.** `W_merged = W + (alpha/r) B A`: same speed as the base at inference, no adapter overhead; or keep the adapter separate (small file, swappable).

### B2.3 QLoRA

QLoRA = LoRA on top of a **4-bit quantized frozen base**:
- **NF4** ("NormalFloat4"): a 4-bit data type whose 16 levels are placed at quantiles of a normal distribution, matching how weights are distributed; weights are quantized in blocks of 64 with a scale per block.
- **Double quantization:** the per-block scales are themselves quantized, saving about 0.4 bits/param.
- **Paged optimizers:** optimizer states can spill to CPU memory on spikes.
- Forward/backward: weights are de-quantized block by block to the compute dtype (fp16 on T4) on the fly; gradients flow only into the LoRA matrices (kept in higher precision).
- Memory example (weights only): 2B in fp16 is about 4 GB; NF4 about 1.2 GB; 4B fp16 about 8 GB, NF4 about 2.5 GB. Activations and the KV/gradient memory at 3,000-token sequences dominate, so use gradient checkpointing.
- Library: `bitsandbytes` via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)`. check: bitsandbytes support for your Kaggle GPU (T4 fine; P100 older, check docs) and for Qwen3.5's layer types.
- A 2B model fits a T4 **without** quantization for LoRA (fp16 weights 4 GB + activations); QLoRA is for the 4B model or longer contexts. Plain LoRA is slightly more accurate and faster per step; use QLoRA only when memory forces it.

### B2.4 DPO (Direct Preference Optimization)

Given a prompt x, a preferred answer y_w ("chosen") and a rejected one y_l, with a frozen **reference** policy pi_ref (the SFT model before DPO):

```
L = -log sigmoid( beta * [ (log pi(y_w|x) - log pi_ref(y_w|x)) - (log pi(y_l|x) - log pi_ref(y_l|x)) ] )
```
Plain English: raise the probability of the chosen answer **relative to the reference**, lower the rejected one, with beta controlling how far the policy may drift (larger beta = stay closer). Worked example: suppose the policy's log-ratios are +0.5 (chosen) and -0.3 (rejected), beta = 0.1: margin = 0.1 x (0.5 - (-0.3)) = 0.08; loss = -log sigmoid(0.08) = 0.65. At margin 0 the loss is 0.693 (log 2); training drives it down.

- With **PEFT**, the reference model is the base with the adapter **disabled**, so no second model in memory (TRL does this when `ref_model=None`). For "SFT then DPO", merge the SFT adapter into the weights first and train a **fresh** adapter, so the reference is the SFT model.
- Typical values: beta 0.1, LR 5e-6 to 5e-5 for LoRA (full fine-tuning is 5e-7), 1 epoch (more overfits fast). Watch `rewards/margins` rising and `rewards/accuracies` above 0.5; watch **chosen log-prob falling** (a known DPO failure mode: both probabilities drop and the model gets worse at generating; check logs).
- DPO needs pairs close to the policy's own distribution (**on-policy**); pairs where the rejected answer is obviously fake teach shallow cues (length, format).
- TRL DPO data format (conversational): `{"prompt": [{"role":"user","content":...}], "chosen":[{"role":"assistant","content":...}], "rejected":[...]}`; check: your TRL version's `DPOTrainer`/`DPOConfig` signature (`processing_class` replaced `tokenizer`).

### B2.5 Grounded answers, hallucination, refusal

For this system a good answer is: (1) supported by the cited chunk; (2) cited as `[paper_id, p. N]` with valid ids and pages from the five provided chunks; (3) the **exact refusal sentence** `The provided papers do not contain the answer.` when the chunks lack the answer. Two failure modes pull against each other: **hallucination** (answering without support) and **over-refusal** (refusing when the chunks do contain the answer). Fine-tuning shifts the balance. Always report refusal accuracy **split by answerable vs unanswerable** (false-refusal rate on answerable questions, and wrong-answer rate on unanswerable ones), not only the combined number.

### B2.6 Thinking mode and chat templates

Qwen3.5 can produce `<think>...</think>` reasoning before answering. The project turns thinking **off** and strips it. For training:
- Format prompts **with the same chat template the server will use**, thinking off. In Hugging Face, `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)`; for the Qwen3 family this inserts an empty think block (`<think>\n\n</think>\n\n`) after the assistant tag. check: print it for Qwen3.5 and compare to what Ollama actually sends (`ollama show qwen3.5-4b --modelfile` shows the TEMPLATE; run one request with `OLLAMA_DEBUG=1` or look at the server log).
- The training **completion** must contain **no** think text: teacher output is stripped by `LLMClient.chat` already; assert `"<think>" not in completion` for every training row.
- Prompt/inference mismatch is a silent quality killer: the model is trained on one rendered prompt and served another. The 6.7 parity test checks this.
- Whether the small Qwen3.5 variants think by default is a model-card detail. check: the model card of Qwen/Qwen3.5-2B and 4B ("thinking" / `enable_thinking` section).

### B2.7 Learning rate, epochs, overfitting

- **LoRA LR** is about 10x larger than full fine-tuning: 1e-4 to 2e-4 (QLoRA paper used 2e-4 for small models); cosine decay, 3% warmup. If loss spikes or outputs degrade, halve it.
- **Epochs:** 2 on ~2-3k examples. A third epoch usually only lowers training loss (memorization). Choose by validation loss and by the generation-based validation metrics below.
- **Effective batch** 16 examples (per-device 1-2 x grad accumulation 8-16). Unlike contrastive training, accumulation is fine for SFT.
- **Overfitting checks:** (1) validation loss on held-out **paper** split examples every N steps, stop when it rises; (2) generation-based validation (greedy decode ~100 val prompts and compute code-checked citation validity, refusal exact-match rate, length) after each epoch; (3) read 10 outputs; (4) train-vs-val gap; (5) over-refusal rate on answerable val prompts; (6) compare to the base model on test: no regression on correctness.

### B2.8 Kaggle session limits and checkpointing

- Free GPU quota reportedly about 30 hours/week (unofficial; check the "Settings" page for your quota). Interactive sessions have a maximum length (reportedly 9-12 hours; check), idle sessions are stopped, and unsaved `/kaggle/working` files vanish when a session ends unless saved as a notebook Version.
- Use **"Save & Run All (Commit)"** for training so it runs headless; outputs of a committed run are saved.
- Checkpoint every ~100-200 steps to `/kaggle/working/ckpt` (adapter weights + optimizer + scheduler: `save_strategy="steps"`, `save_total_limit=2`), upload the final adapter as a Kaggle Dataset or download it, and make the script resume (`trainer.train(resume_from_checkpoint=path)`, where path comes from an attached previous-run output dataset).
- Keep each run well below the session limit; plan a 3-hour budget per run and measure steps/sec in the first 5 minutes to extrapolate. A T4 has 16 GB and no bf16 (use fp16) and no FlashAttention-2 (use `attn_implementation="sdpa"`). P100 is older still (check).

## B3. Files you will create

```text
src/rag/distill/__init__.py
src/rag/distill/make_prompts.py     # (question, retrieved chunks) prompt set   (YOU WRITE)
src/rag/distill/teacher.py          # teacher generation via run_batch           (AI MAY WRITE)
src/rag/distill/filters.py          # code checks + judge filter                 (YOU WRITE)
src/rag/distill/build_sft.py        # SFT/DPO dataset assembly, format checks    (YOU WRITE)
src/rag/distill/make_dpo_pairs.py   # preference pair construction               (YOU WRITE)
prompts/answer_v2.txt               # prompted-baseline prompt (few-shot, strict citation format) (YOU WRITE)
prompts/teacher_qgen_v1.txt         # question generation for the generator training set (YOU WRITE)
scripts/kaggle/sft_lora.py          # Transformers + PEFT + TRL SFT              (AI MAY WRITE)
scripts/kaggle/sample_student.py    # on-policy sampling for DPO                 (AI MAY WRITE)
scripts/kaggle/dpo_lora.py          # TRL DPO                                    (AI MAY WRITE)
scripts/export_gguf.sh              # merge -> GGUF -> quantize -> Ollama        (AI MAY WRITE)
scripts/merge_adapter.py            # merge PEFT adapter into fp16 base          (AI MAY WRITE)
scripts/mlx_lora.sh                 # MLX-LM training/fuse/convert               (AI MAY WRITE)
docs/Modelfile.student.template     # Ollama model definition                    (AI MAY WRITE)
configs/p6_*.yaml                   # one per evaluated model
tests/test_distill_filters.py, test_build_sft.py, test_dpo_pairs.py
data/distill/ (git-ignored)         # prompts.jsonl, teacher.jsonl, sft.train.jsonl, sft.val.jsonl, dpo.jsonl ...
models/ (git-ignored)               # merged HF folders and GGUF files
reports/phase6.md
```

CLI additions (AI MAY WRITE): `rag distill prompts`, `rag distill teacher`, `rag distill filter`, `rag distill build-sft`, `rag distill dpo-pairs`. Training and export scripts run directly.

## B4. Steps

### Step 6.1: Toolchain smoke test (do this first; it decides your fallback)

- **Goal:** prove on a Kaggle T4 that the chosen student model loads, renders its chat template with thinking off, accepts LoRA, and trains 20 steps. Decide Qwen3.5 vs the Qwen3 fallback now, not after you've built a dataset.
- **Why:** Qwen3.5 (2B/4B) is a hybrid linear-attention architecture with a vision tower. Reported minimum Transformers version is 5.x (an NVIDIA doc said 5.2.0 or later; check: the model card's "Usage" section), and PEFT/TRL/bitsandbytes/fast-kernel support for new architectures lags.
- **Mode:** AI MAY WRITE the smoke-test notebook; you read the outputs and decide.
- **Files:** `scripts/kaggle/smoke_test.py`, `notes/phase6-toolchain.md` (what worked, versions).
- **Instructions (the notebook must print each result):**
  1. `pip list | grep -Ei "^(torch|transformers|peft|trl|bitsandbytes|accelerate|datasets|flash-linear-attention|causal-conv1d) "`; then install what's needed (`pip install -U transformers peft trl accelerate bitsandbytes datasets`). Qwen3.5's linear-attention layers have fast kernels in `flash-linear-attention` and `causal-conv1d`; without them Transformers uses a slow PyTorch fallback and a warning is printed (check: the model card/HF docs). Do **not** spend more than 30 minutes fighting kernel installs; the slow path still trains, just slower (measure it).
  2. Load `Qwen/Qwen3.5-2B` (check: exact id and whether an `-Instruct`-style post-trained variant vs `-Base` is the one to use; the model card for Qwen3.5-2B lists the base as Qwen3.5-2B-Base, so the plain id is the post-trained one; for RAG answer-following start from the post-trained one) in fp16, `attn_implementation="sdpa"`. Note which Auto class works (`AutoModelForCausalLM` vs an image-text-to-text class; the model card is tagged `image-text-to-text`). **Record the class and the module names**: `[n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)][:60]` and the unique suffixes. These names set your LoRA targets (hybrid blocks have different projection names than Qwen3's `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`).
  3. Print the chat-template rendering of one sample prompt with `enable_thinking=False` and `add_generation_prompt=True`; compare with the Ollama template (B2.6).
  4. Wrap with PEFT `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")`; call `model.print_trainable_parameters()`. If PEFT raises on unknown layer types, pass an explicit list of the names you found, with a regex to exclude the vision tower.
  5. Run `SFTTrainer` for 20 steps on 50 fake rows; report tokens/sec, peak memory (`torch.cuda.max_memory_allocated()`), and whether loss decreases.
  6. Repeat with `BitsAndBytesConfig` NF4 for the **4B** model (to know whether the QLoRA path works).
  7. **Fallback rule:** if the 2B (or 4B) will not load, will not accept LoRA, or trains at an unusable speed (less than ~600 tokens/s on a T4; measure), switch the student to **Qwen3** (check: exact ids, e.g. `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`; the Qwen3 dense family is fully supported by Transformers/PEFT/TRL/llama.cpp/vLLM for a long time). Record the decision with evidence. The rest of the guide is unchanged: the dataset is student-independent (prompts are plain text), only the chat template and module names change. Keep the Qwen3.5-4B as the **baseline** (it is the system's answer model) either way.
- **Hints for the tutor:** explain what "hybrid architecture" means in one paragraph (some layers use linear attention with a recurrent state instead of the quadratic softmax attention; you will read Qwen's code in Phase 4, so tie it back). Ask: "Why does the vision tower not need LoRA, and what could go wrong if `all-linear` includes it?"
- **Acceptance check:** `notes/phase6-toolchain.md` lists library versions, the loading class, the LoRA target names, steps/sec, memory, and the decision (Qwen3.5 or Qwen3 fallback) for 2B and 4B.
- **Common pitfalls:** installing a new torch and breaking CUDA on Kaggle (let pip keep the existing torch); `trust_remote_code` not needed for natively supported models (don't enable it casually; it executes downloaded code); loading in fp32 by accident (memory doubles); T4 lacks bf16: use `fp16=True`, and if fp16 gives NaNs try loading weights in fp32 for LoRA params (PEFT does this by default for adapter weights with `autocast_adapter_dtype`; check) or lower LR.

### Step 6.2: Build the generator prompt set

- **Goal:** ~4,000-6,000 realistic (question, five retrieved chunks) prompts built from **train-split papers only**, in the exact format `answer_v1` uses at inference.
- **Why:** the student must learn on prompts that look like what the pipeline sends; and it must learn when to refuse.
- **Mode:** YOU WRITE.
- **Files:** `prompts/teacher_qgen_v1.txt`, `src/rag/distill/make_prompts.py`, output `data/distill/prompts.jsonl`.
- **Instructions:**
  1. **Questions.** Generate with the 8-9B (batch runner, overnight, as in Phase 5 / Phase 2 `generate_questions.py`, reusing the `eval/passages.py` sampling code pointed at `train_papers` + `val_papers`; the Phase 2 sampler defaults to evaluation papers, so add a parameter for the paper list): single-fact, multi-hop (two passages, same paper), table/number, comparison (two similar papers), and **unanswerable**. Output per item: `question`, `reference_answer`, `source_passage_ids`, `type`. Use `prompts/teacher_qgen_v1.txt` (adapt the Phase 2 prompts; **do not reuse any test question** and never use a test paper). Target mix of types similar to the test set but weighted toward answerable: 70% answerable (single 35, multihop 12, table 12, comparison 11), 20% "retrieval-missed" (below), 10% genuinely unanswerable.
  2. **Context.** Run the **best Phase 5 retriever** (`configs/p5_best_retrieval.yaml`) to get the top 5 chunks, restricted to train+val papers' chunks (so no test-paper text enters training prompts). Three cases:
     - **Gold-present (about 70%):** natural top-5 where the answer evidence is in the five chunks (check with `matching.found_at` using the evidence quote).
     - **Gold-removed (about 20%):** for answerable questions, retrieve and then **remove the chunks containing the evidence** (all chunks with word coverage of the quote above 50%) and refill with the next chunks. The correct answer is now a refusal. This teaches "retrieval failed, say so."
     - **Unanswerable (about 10%):** unanswerable questions with their natural top-5.
     Record `case` on each row. Make the refusal share 20-30% overall; E-ablation later varies it.
  3. **Prompt rendering.** Import the same function `Generator` uses to fill `prompts/answer_v1.txt` (do not re-implement the template; any difference between train and inference formatting costs quality). Store both the structured pieces (question, chunk ids, chunk texts) and the final `messages` list.
  4. **Chunk order and shuffling.** The pipeline sends chunks in retrieval order. Keep that order for most rows (the model should handle real ordering), but shuffle 25% so it doesn't learn position heuristics ("Lost in the Middle" in the Reading list).
  5. Dedupe questions (embedding cosine >= 0.92) and run `assert_no_leak`; also run the near-duplicate check against test questions as in 5.1.
- **Hints for the tutor:** why must gold-removed examples have the refusal as the target (otherwise the model is rewarded for answering from memory). Ask: "if you train only on examples where the answer is present, what does the model learn about refusing?"
- **Acceptance check:** `uv run rag distill prompts` prints counts per `case` and `type`; a test asserts every prompt's chunks come from train/val papers; the rendered prompt for 5 random rows equals what `Generator` would produce for the same inputs (a unit test with the fake retriever).
- **Common pitfalls:** gold-removed examples where another chunk still contains the answer (the teacher answers, and you discard it at filter time; that is OK but wasteful; also check the evidence-coverage rule removes near-duplicate chunks); unanswerable questions that are actually answerable from the corpus (use the Phase 2 BM25 check: no chunk above a score threshold); prompts longer than 6,000 tokens (5 chunks x 512 + instructions is about 3,000; assert max length).

### Step 6.3: Teacher generation (overnight)

- **Goal:** the teacher answers every prompt with `answer_v1`, one or two samples each.
- **Why:** these are the SFT targets and the raw material for DPO pairs.
- **Mode:** AI MAY WRITE (a thin `run_batch` wrapper); you choose the teacher.
- **Files:** `src/rag/distill/teacher.py`, output `data/distill/teacher.jsonl`.
- **Instructions:**
  1. **Pick the teacher by data, not by name.** Use the 8-9B candidates from Phase 2. The teacher should be the best on **faithfulness and citation accuracy on the dev slice**: run each candidate on 60 prompts and compare code-checked citation validity and judge faithfulness. Prefer a **different model from the judge** if two are good, to reduce self-preference leakage in filtering and evaluation (see 6.4, item 9). Record the choice and why.
  2. Sampling: sample 1 at temperature 0 (the "reference" answer, used for SFT) **and** 1 at temperature 0.7, seed fixed (a second candidate for best-of-2 selection and as raw material for DPO). The fixed prompt is `answer_v1` exactly as at inference. Optionally a `teacher_v1` variant that adds hints ("cite the exact page of the chunk; refuse if not supported") if the teacher violates the format; the **training prompt for the student must still be `answer_v1`** (the student must learn the behaviour without the extra hints; that is the point of distillation: the hints are "privileged information" only the teacher sees).
  3. Key: `sha256(prompt_id + model + prompt_version + temperature + seed)`. Run:
     ```bash
     caffeinate -i uv run rag distill teacher --config configs/p6_teacher.yaml
     ```
     Estimate hours first: prompts x ~(3,000 input tokens prefill + ~120 output tokens) per sample; measure on 20 prompts. Prefill of 3k tokens dominates; on an 8-9B model that is several seconds each. A few thousand prompts is one to two nights; reduce the prompt count if the estimate is more than two nights.
  4. Memory: 8-9B at 4-bit only; nothing else big loaded.
- **Acceptance check:** `wc -l` of `teacher.jsonl` equals prompts x samples (>= 95% `ok`); 20 outputs read by you; no `<think>` strings; typical length under 200 words.
- **Common pitfalls:** thinking text from a Qwen teacher (use `LLMClient`); context truncation at the Ollama context length (`OLLAMA_CONTEXT_LENGTH=8192`; the client warns above 90%); thermal slowdown over the night (check tokens/s at the end of the log).

### Step 6.4: Filter, assemble, split and format the SFT data

- **Goal:** keep only teacher answers that are format-correct, faithful, correctly cited and right; produce `sft.train.jsonl` and `sft.val.jsonl`.
- **Why:** distillation quality = data quality. A student imitates the teacher's mistakes just as faithfully as its successes.
- **Mode:** YOU WRITE.
- **Files:** `src/rag/distill/filters.py`, `src/rag/distill/build_sft.py`, `tests/test_distill_filters.py`, `tests/test_build_sft.py`.
- **Instructions:**
  1. **Code checks (cheap, run first, no judge):**
     - parse with `parse_citations`; **every** cited `(paper_id, page)` exists in the five provided chunks' page ranges (this catches fabricated citations);
     - answerable cases: at least one citation, not the refusal sentence;
     - gold-removed and unanswerable cases: the answer is the **exact refusal sentence** (`is_refusal`), and **nothing else** (no extra explanation; keeps the behaviour crisp);
     - length <= 200 words; no think tags; no leakage of the instruction text; not truncated (ends with punctuation or a citation).
  2. **Judge checks** only for criteria that **passed kappa >= 0.6** in Phase 2 (check `judge_selection.md`): faithfulness = yes, citation = yes for each citation, correctness (against the reference answer from question generation) = correct. Use the **judge model**, not the teacher, to grade. Do not use unvalidated criteria as filters.
  3. **Best-of-2:** if both samples pass, keep the temperature-0 one for SFT (the other becomes a candidate for DPO "chosen" variety).
  4. **Report the funnel** per `case` and `type`: raw -> code checks -> judge -> kept. Expect to lose 30-50%. A very low pass rate for a type (e.g. table questions) means the student will be weak there; note it.
  5. **Balance:** cap per paper (no paper > 5% of rows) and per type; target 2,000-3,500 rows with refusals at 20-30%. (Quality beats quantity; E-ablation measures the learning curve.)
  6. **Split:** by **paper** (not row): hold out 8% of the `train` papers' rows as `sft.val.jsonl` (~150-250 rows), so val loss measures generalization to new papers. This val set is separate from the test set and from the Phase 5 dev set.
  7. **Format:** each row `{"prompt": [{"role":"user","content":...}], "completion": [{"role":"assistant","content":...}], "meta": {...}}` (conversational prompt-completion format for TRL; check: your TRL version's accepted dataset formats). Keep `meta` out of the file that goes to Kaggle's trainer (or drop it in the script). Put **no system message** unless `answer_v1` already uses one (match inference).
  8. **Dataset card** (`data/distill/DATASET.md`): sizes, filters, models, prompt versions, hash.
  9. **The judge-circularity problem (write it in the report).** You filter training data with judge J and then evaluate with judge J. The student learns what J likes; scores rise partly because the student is optimised toward J's preferences (Goodhart). Mitigations you must do: (a) the headline results use **code-computed** metrics (citation validity, exact-refusal accuracy) as well as judged ones; (b) re-grade your two finalists with the **second-best judge candidate** and see whether the ranking holds; (c) check the hand-labelled 60-answer set approach: label ~30 test answers from base and fine-tuned models **blind** (the Phase 2 review tool hides judge output) and compare.
- **Hints for the tutor:** explain why only completions are trained on, and what happens if prompts are included (the model wastes capacity on memorising chunks and could learn chunk text from train papers).
- **Acceptance check:** `uv run pytest tests/test_distill_filters.py tests/test_build_sft.py` (tests: fabricated citation rejected; refusal with extra text rejected; no think tag; val split disjoint by paper; per-paper cap); the funnel table printed; files have the expected row counts.
- **Common pitfalls:** the judge sees a different chunk set than the teacher saw (grade with the same five chunks); rows with `unparsed` judge verdicts silently counted as pass; leaking the reference answer into the prompt; train/val split by row (leakage between neighbouring questions on the same paper).

### Step 6.5: Baselines on the harness

- **Goal:** reference numbers for base 4B, prompted 4B, base 2B, and the teacher as the answer model, all with retrieval fixed.
- **Why:** "fine-tuning helped" means nothing without the strongest cheap alternative: a better prompt.
- **Mode:** commands; prompt design YOU WRITE.
- **Instructions:**
  1. Fix retrieval to `configs/p5_best_retrieval.yaml`; copy it to new configs changing only `generator.model` / `generator.prompt`:
     - `p6_base4b.yaml`: `qwen3.5-4b`, `answer_v1` (should equal your Phase 2/3 run if retrieval is the same; reuse if hashes match);
     - `p6_prompted4b.yaml`: `qwen3.5-4b`, `answer_v2` (your best effort prompt: explicit rules, 2 few-shot examples including one refusal, strict citation format, "quote before you cite" if it helps; budget at most 3 prompt iterations, measured by the **dev slice** not the test set; freeze it before the first test run);
     - `p6_base2b.yaml`: the 2B base in Ollama (`qwen3.5-2b` imported from `~/.cache/openwhispr/models/Qwen_Qwen3.5-2B-Q4_K_M.gguf` with the same `make ollama-import` recipe, or `ollama pull qwen3.5:2b`; check the tag);
     - `p6_teacher.yaml`: the teacher model as `generator.model`, `answer_v1`.
  2. `caffeinate -i uv run rag eval run configs/p6_base4b.yaml` etc. (each full run is the judged run; one model loaded at a time; the harness already separates generation and grading).
  3. Note that the **teacher run uses the judge model if the teacher is also the judge**: flag it as self-preference-prone.
- **Acceptance check:** four score cards in `runs/<hash>/scorecard.md` and four MLflow runs; a table of correctness, faithfulness, citation accuracy and refusal accuracy with CIs; the 4B->teacher **gap** is visible (if the teacher isn't clearly better than the base 4B on faithfulness/refusals, the distillation premise is weak; stop and discuss with the tutor).
- **Common pitfalls:** changing retrieval between runs; comparing against a stale baseline made with a different retriever; tuning `answer_v2` on the test set.

### Step 6.6: LoRA / QLoRA SFT on Kaggle (2B)

- **Goal:** train the 2B student on `sft.train.jsonl` and measure validation loss and generation checks.
- **Mode:** notebook script AI MAY WRITE; **the hyperparameters and their justification are YOU WRITE**.
- **Files:** `scripts/kaggle/sft_lora.py`, `configs/p6_sft_2b_v1.yaml`.
- **Setup:** private Kaggle Dataset `rag-p6-data` (`sft.train.jsonl`, `sft.val.jsonl`); notebook with GPU T4, Internet on; attach the dataset. **The data includes paper text: keep the Dataset private.**
- **Script contract (TRL; check the installed version's signatures with `help(SFTConfig)`):**
  ```python
  from trl import SFTTrainer, SFTConfig
  from peft import LoraConfig
  peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                           task_type="CAUSAL_LM")           # or the explicit names from 6.1
  args = SFTConfig(output_dir="/kaggle/working/sft2b", num_train_epochs=2,
      per_device_train_batch_size=1, gradient_accumulation_steps=16,
      learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
      fp16=True, gradient_checkpointing=True, max_length=4096,
      logging_steps=10, eval_strategy="steps", eval_steps=50,
      save_strategy="steps", save_steps=50, save_total_limit=2,
      completion_only_loss=True, packing=False, seed=0, report_to="none")
  trainer = SFTTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                       processing_class=tokenizer, peft_config=peft_config)
  ```
  The script must: apply the chat template with `enable_thinking=False` to prompt and completion consistently (6.1); assert no `<think>` in completions; log every `LoraConfig` and `SFTConfig` value, the data hash, versions; resume from the latest checkpoint if one exists; at the end save the **adapter** (`trainer.save_model`) plus tokenizer to `/kaggle/working/final`; run **generation validation** on 100 val prompts (greedy, `max_new_tokens=300`) and print citation-validity rate, exact-refusal rate on refusal rows, over-refusal rate on answerable rows, mean length.
- **Hyperparameter table to fill and defend:**

  | Setting | Start | Why / how to adjust |
  |---|---|---|
  | rank r | 16 | behaviour change needs low rank; try 8 and 64 in E-ablation |
  | alpha | 32 | alpha/r = 2; if the model barely changes, raise LR before alpha |
  | target modules | all linear (text tower) | QLoRA paper: all-linear beats attention-only at equal budget |
  | LR | 1e-4 (2e-4 if underfitting) | LoRA tolerates 10x full-FT LR; high LR + fp16 on T4 can NaN |
  | epochs | 2 | pick by val loss and generation checks |
  | effective batch | 16 (1 x 16 accum) | fine for SFT; 3k-token sequences limit per-device batch on 16 GB |
  | max_length | 4096 | prompts ~3k tokens; assert no truncation of the answer (truncating prompts silently removes chunks) |
  | precision | fp16 + adapters in fp32 | T4: no bf16 |
  | packing | off | packing different prompts together complicates completion-only loss; at this length it brings little |

- **Time estimate (do not trust; measure):** tokens per epoch = rows x average tokens (about 3k). 2,500 rows = 7.5M tokens. At 1,500-3,000 tokens/s on a T4 (a guess; measure in the first minutes with the slow-kernel warning in mind), an epoch is 1-2 hours. If the estimate exceeds ~4 hours total, cut rows or `max_length`, or train 1 epoch first.
- **Overfitting checks:** see B2.7. Stop at the epoch where val loss bottoms out; always keep the best checkpoint (`load_best_model_at_end=True`).
- **Acceptance check:** the final adapter folder (`adapter_model.safetensors`, `adapter_config.json`, a few MB to a few hundred MB) downloaded to `models/sft2b-v1/adapter/`; val loss curve screenshot/CSV saved to `reports/assets/`; generation-validation numbers show citation validity and refusal rates above the base model's on the same val prompts (run the same script on the untouched base for comparison; it is a 5-minute job).
- **Common pitfalls:** loss goes to NaN (fp16 overflow; lower LR, check adapter dtype fp32); loss includes the prompt (forgot `completion_only_loss` / wrong format; a sign: initial loss is low because chunk text is predictable and the curve is flat); out-of-memory at 4096 tokens (turn on gradient checkpointing, batch 1, check `use_cache=False`); chat-template mismatch; losing the session before the first checkpoint; training on `train` and `val` papers' rows mixed together.

### Step 6.7: Export: merge, GGUF, Ollama, vLLM-ready HF folder

- **Goal:** serve your fine-tuned student through Ollama under a new model name, and keep an HF folder for vLLM.
- **Why:** the harness (`LLM_BASE_URL` + `generator.model`) talks to Ollama; the evaluation numbers must come from **the artifact you will ship** (quantized GGUF), not from a Kaggle notebook.
- **Mode:** AI MAY WRITE; **you verify parity (the acceptance check)**.
- **Files:** `scripts/merge_adapter.py`, `scripts/export_gguf.sh`, `docs/Modelfile.student.template`.
- **Instructions:**
  1. **Merge** (on Kaggle or locally; 2B fp16 needs ~5 GB RAM, 4B ~9 GB; on the Mac stop Ollama models first): load the **base in fp16** (not the 4-bit model: merging into quantized weights loses precision), `PeftModel.from_pretrained(base, adapter)`, `model = model.merge_and_unload()`, `model.save_pretrained("models/sft2b-v1/merged", safe_serialization=True)`, save the tokenizer. **This merged folder is the vLLM-ready artifact (Hugging Face format, Phase 10).**
  2. **Convert** with llama.cpp: `python llama.cpp/convert_hf_to_gguf.py models/sft2b-v1/merged --outfile models/sft2b-v1/sft2b-f16.gguf --outtype f16` (check: `python convert_hf_to_gguf.py --help` for the current flags; run from a clone matching a recent llama.cpp since Qwen3.5 support is recent; install its `requirements` into a **separate venv**, not the project venv). If the converter complains about missing or unexpected tensors (vision tower names, class name), compare `config.json`'s `architectures` with the base model's, and check how you loaded the model in 6.1; the saved merged model must have the same architecture class and tensor names as the base. A text-only checkpoint saved from a multimodal class (or vice versa) is the likely cause. Diagnose by listing tensor names in both safetensors files.
  3. **Quantize:** `llama.cpp/build/bin/llama-quantize models/sft2b-v1/sft2b-f16.gguf models/sft2b-v1/sft2b-Q4_K_M.gguf Q4_K_M` (also make `Q8_0` for the quality comparison; check the exact binary name for your build).
  4. **Ollama:** copy the **TEMPLATE and PARAMETER lines from the base model** (`ollama show qwen3.5-4b --modelfile`) so the chat format matches training; then `Modelfile`: `FROM ./sft2b-Q4_K_M.gguf`, the copied `TEMPLATE`, `PARAMETER num_ctx 8192`, `PARAMETER temperature 0`, then `ollama create qwen35-2b-rag-sft-v1 -f Modelfile`. **Use a new, versioned name for every export** (`-v1`, `-v2`, `-dpo-v1`); the model name is in the config hash, and re-using a name would silently change an old result's meaning. Alternative: Ollama can import a safetensors directory directly with `FROM <dir>` and `ollama create --quantize q4_K_M`; check support for your architecture before relying on it.
  5. **Thinking off at serve time:** the harness already sends the option that disables thinking; the fine-tuned model was trained with the empty think block, so it should behave the same. Verify with `rag chat --model qwen35-2b-rag-sft-v1 "..."`.
  6. **Parity test (must pass before any evaluation):** pick 20 val prompts; generate greedily with the HF merged model (Kaggle or CPU) and with Ollama at temperature 0 (note that outputs may differ slightly from quantization); compare: (a) token-level agreement is not expected to be 100%; (b) **format parity**: both produce valid citations and the exact refusal on the same refusal prompts in >= 90% of cases; (c) compare Q8_0 vs Q4_K_M on these 20. A big format gap points to a template mismatch, not quantization.
  7. **vLLM later:** record the exact HF folder, tokenizer, and chat template file; Phase 10 serves it with `vllm serve models/sft2b-v1/merged` (check flags then). Put the folder (not the paper-derived data) in a private Kaggle Dataset or Hugging Face private repo for Phase 10.
- **Acceptance check:** `ollama run qwen35-2b-rag-sft-v1` answers a prompt with a citation; `rag chat` works with thinking off; parity table recorded; file sizes noted (Q4_K_M 2B about 1.5 GB, check).
- **Common pitfalls:** merging into 4-bit weights; forgetting the tokenizer files in the merged folder; wrong chat TEMPLATE (the outputs are fluent but ignore the format); a Modelfile `FROM` path relative to the wrong directory; leaving the f16 GGUF (4+ GB) loaded alongside another large model; converting an adapter-only folder (convert needs the merged model).

### Step 6.8: Train on the Mac with MLX-LM and compare

- **Goal:** the same SFT data and recipe on the Mac, then a measured comparison with Kaggle CUDA.
- **Why:** knowing both stacks, and when each fits, is a skill; MLX is often the fastest way to experiment on Apple Silicon.
- **Mode:** commands AI MAY WRITE; the comparison analysis is YOU WRITE.
- **Files:** `scripts/mlx_lora.sh`, `data/mlx/{train,valid}.jsonl`, `configs/p6_mlx_2b.yaml` (the MLX training config), `notes/phase6-mlx-vs-cuda.md`.
- **Instructions:**
  1. `uv pip install mlx-lm` (check: Python 3.12 wheels; check: **Qwen3.5 support in your installed `mlx-lm`** with `uv run python -c "import mlx_lm, sys; print(mlx_lm.__version__)"` and a one-prompt `mlx_lm.generate --model Qwen/Qwen3.5-2B --prompt "hi" --max-tokens 20`; if the architecture is unsupported, the fallback is the Qwen3 student from 6.1, and note that in the report).
  2. Convert the data to MLX's format: `data/mlx/train.jsonl` and `valid.jsonl` with `{"messages":[{"role":"user",...},{"role":"assistant",...}]}` (check: current docs in the `mlx-lm` repo `LORA.md` for accepted formats: `chat`, `completions`, `text`). Mask the prompt: `--mask-prompt` (check).
  3. Train (all flags: check `mlx_lm.lora --help`):
     ```bash
     ollama stop qwen3.5-4b   # free memory first; the Mac must hold only the training run
     taskpolicy -b caffeinate -i uv run mlx_lm.lora --model Qwen/Qwen3.5-2B --train \
       --data data/mlx --fine-tune-type lora --num-layers 16 --batch-size 1 \
       --iters 1500 --learning-rate 1e-4 --max-seq-length 4096 --grad-checkpoint \
       --steps-per-eval 100 --save-every 100 --adapter-path models/sft2b-mlx-v1
     ```
     Match the Kaggle recipe: same rows, same number of **examples seen** (iters x batch size = epochs x rows), same LR schedule. Differences you cannot match exactly: MLX's `--num-layers` (adapts only the last N layers; set it to all layers for parity), LoRA `scale` in the MLX config (acts like alpha/r; set it to 2.0 to match alpha 32 / r 16, since the default is much larger; check the config format `lora_parameters: {rank, scale, dropout}`).
  4. **QLoRA on MLX:** if you point `--model` at a 4-bit quantized MLX checkpoint (e.g. an `mlx-community` 4-bit version or one produced with `mlx_lm.convert -q`; check availability), `mlx_lm.lora` trains LoRA on the quantized model. Try this for the 4B only if the 2B run left enough headroom: with one model >= 4B at a time and the Ollama models stopped.
  5. **Evaluate on the Mac:** `mlx_lm.fuse --model Qwen/Qwen3.5-2B --adapter-path models/sft2b-mlx-v1 --save-path models/sft2b-mlx-v1/fused` then convert the fused HF folder to GGUF via 6.7 and run the harness; the harness must not know MLX exists.
  6. **Comparison table to fill (the report's key table):**

  | Metric | Kaggle T4 (PEFT/TRL) | Mac M5 (MLX-LM) |
  |---|---|---|
  | Wall-clock for N examples | | |
  | Tokens/s (train) | | |
  | Peak memory | | (`mlx` prints peak mem in its log; `/usr/bin/time -l`) |
  | Thermal behaviour (tokens/s over time) | n/a | |
  | Val loss (same val set; note different tokenizers/masks are comparable only on the same text) | | |
  | Generation checks (citation validity, refusal) | | |
  | Harness score after export (correctness, faithfulness, citations, refusal), paired compare | | |
  | Setup effort / things that broke | | |
  | Portability | Linux, CUDA, matches production | Apple Silicon only |

  Interpretation guide: if quality is statistically the same, the choice is speed and convenience; MLX is for fast local iteration and small experiments, PEFT/TRL is what you will meet at work and it feeds vLLM directly.
- **Acceptance check:** MLX adapter trained; fused and exported; a harness run for it; the comparison table filled with real numbers; a one-paragraph recommendation of "when I would use each".
- **Common pitfalls:** other models in memory (Ollama's 4B) causing swapping (`ollama ps`; memory pressure red; the run slows 10x); fanless throttling making wall-clock noisy (record the first-10-minutes rate and the last-10-minutes rate); MLX LoRA `scale` default vs PEFT's alpha/r; different effective data (MLX shuffles differently); comparing val loss across different tokenizations/masks without checking they cover the same tokens.

### Step 6.9: 4B QLoRA (stretch)

- **Goal:** the same recipe on `Qwen3.5-4B` with NF4 on a T4, to see whether the bigger student closes more of the gap.
- **Mode:** AI MAY WRITE (a flag in the same script); you analyse.
- **Instructions:** same script, `BitsAndBytesConfig(NF4, double quant, compute dtype fp16)` and `prepare_model_for_kbit_training` (check: whether your PEFT/TRL versions do this automatically); batch 1, accumulation 16, gradient checkpointing; expect about 2x the time per step of the 2B (measure). If the run would exceed ~5 hours, reduce rows and compare against the 2B on the same subset. Export as in 6.7 (merge into the fp16 base on a machine with enough RAM: Kaggle's CPU RAM is enough for 4B fp16, ~9 GB; check). This is the model that replaces the system's answer model if it wins.
- **Acceptance check:** adapter saved; generation checks vs the 2B; time/memory logged. Decide (with a harness run) whether the 4B student replaces `qwen3.5-4b`.
- **Common pitfalls:** QLoRA merge into 4-bit weights (use fp16 base); bitsandbytes build issues on the Kaggle image (record versions, use the smoke-test results from 6.1).

### Step 6.10: Construct DPO preference pairs (grounded vs hallucinated)

- **Goal:** ~1,500-3,000 (prompt, chosen, rejected) pairs where **chosen is grounded** and **rejected is a realistic failure**.
- **Why:** SFT teaches the format and style; DPO pushes **against** specific failure modes (unsupported claims, fake citations, answering when it should refuse, refusing when it shouldn't) that SFT's positive examples don't penalise.
- **Mode:** YOU WRITE.
- **Files:** `src/rag/distill/make_dpo_pairs.py`, `scripts/kaggle/sample_student.py`, `tests/test_dpo_pairs.py`, output `data/distill/dpo.jsonl`.
- **Instructions:** build pairs from five sources, then balance them. For every pair record `source` so you can ablate.
  1. **On-policy failures (>= 50% of pairs; the most valuable).** Use the **SFT student** (from 6.6) to sample 4 answers per prompt at temperature 0.8 on **new prompts** (a fresh slice of train-paper prompts not used for SFT; generate 800-1,500 more in 6.2 style, or reuse prompts but accept some overlap) with `scripts/kaggle/sample_student.py` (batched `generate` on a Kaggle GPU, or vLLM if you got it working). Score each sample with the **code checks** (citation validity, exact refusal where required) and the **judge** (faithfulness, citation, correctness). Pair a **passing** sample (or the teacher's passing answer) as chosen with a **failing** sample as rejected for the same prompt. Failing = judged unfaithful, or invalid citation, or non-refusal on a gold-removed prompt, or refusal on a gold-present prompt.
  2. **Unsupported answer on removed evidence (synthetic, hard).** For gold-removed prompts: chosen = exact refusal sentence; rejected = a **confabulated** answer: ask the teacher with a modified prompt that forbids refusing ("Answer the question using the chunks as best you can; cite something") and keep outputs where the judge says unfaithful (it will usually produce a plausible answer built from related chunks, which is the realistic hallucination).
  3. **Over-refusal (synthetic):** for gold-present prompts: chosen = grounded answer; rejected = the refusal sentence. Include a small share (about 10%) so DPO doesn't push the model toward always refusing.
  4. **Citation corruption (rule-based, cheap, keep <= 15%):** take a chosen answer and replace one citation's page or paper id with another **valid-looking but wrong** one from the context (the claim stays, the citation no longer supports it). Rejected = corrupted; chosen = original. This targets citation accuracy directly.
  5. **Closed-book answer:** rejected = the student's/teacher's answer to the question **without** chunks (the model answering from memory, no or invented citations), chosen = the grounded answer. Limit to about 10%; easy negatives.
  - **Anti-shortcut checks (the learning part):** compute mean length and citation count of chosen vs rejected, per source. If chosen is systematically longer or has more citations, DPO learns "longer = better". Rebalance by dropping pairs or matching length within 20%. Plot a histogram. Check that refusals are not 100% chosen for any case type (it would learn to refuse). Check the proportion of pairs where chosen == the SFT data's completion (that's fine, it's the same prompt) and where chosen is a correct refusal (should be about 20%, as in the SFT data).
  - **Noise control:** the judge is imperfect; drop pairs whose rejected sample is only "partial" or whose chosen/rejected differ only in minor wording. Hand-check 30 random pairs: for how many do you agree chosen is better? Report it (target >= 85%). If it is lower, tighten the filters before training.
  - **Leakage:** all prompts from train papers; `assert_no_leak`.
- **Hints for the tutor:** why on-policy matters (DPO's gradient mostly acts on the region of output space the policy already visits; pairs far from it produce little useful signal); the "Self-RAG" and "RLHF-V" style analogies for grounded preference data; ask: "if rejected answers are always shorter than chosen, what does the model learn?"
- **Acceptance check:** `uv run pytest tests/test_dpo_pairs.py` (tests: chosen != rejected; refusal chosen only on refusal cases; citation corruption actually changes a citation to an invalid-support one; length-balance function); source mix table; your 30-pair hand check number.
- **Common pitfalls:** chosen and rejected identical after normalisation; the corrupted citation accidentally still valid (page numbers within the same chunk range); judge grading with different chunks than the model saw; rejected answers that are really fine (correct but phrased differently): "rejected" must have a defect you can name.

### Step 6.11: DPO training on Kaggle

- **Goal:** one DPO epoch from the SFT model.
- **Mode:** script AI MAY WRITE; hyperparameters YOU WRITE.
- **Files:** `scripts/kaggle/dpo_lora.py`, `configs/p6_dpo_2b_v1.yaml`.
- **Instructions:**
  1. Start from the **merged SFT model** (`models/sft2b-v1/merged`, uploaded as a private Kaggle Dataset) so the reference model = SFT model; attach a **new** LoRA (r 16, alpha 32, all-linear).
  2. TRL (check the installed version's signatures with `help(DPOConfig)`):
     ```python
     from trl import DPOTrainer, DPOConfig
     args = DPOConfig(output_dir="/kaggle/working/dpo2b", beta=0.1, learning_rate=5e-6,
         num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=16,
         max_length=4096, max_prompt_length=3600, gradient_checkpointing=True, fp16=True,
         lr_scheduler_type="cosine", warmup_ratio=0.1, logging_steps=10,
         eval_strategy="steps", eval_steps=50, save_steps=50, save_total_limit=2, seed=0)
     trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=train,
         eval_dataset=val, processing_class=tokenizer, peft_config=peft_config)
     ```
     With `peft_config` and `ref_model=None`, the reference is the model with adapters disabled. Memory: each step computes log-probs for chosen and rejected under both the policy and the reference, so about 2x SFT per example; with 3k-token prompts batch 1 on a T4 is the limit; the 2B fits, the 4B probably doesn't (check).
  3. **Hyperparameters:** beta 0.1 (lower = freer drift; try 0.05 and 0.3 if time permits), LR 5e-6 to 5e-5 for LoRA (start at 5e-6; LoRA's own LR scale means 2e-5 is also common; compare on dev), **1 epoch**, stop early.
  4. **Monitor:** `rewards/accuracies` (should climb from ~0.5 toward 0.7-0.9), `rewards/margins` (should rise), `logps/chosen` (**should not collapse**; if it falls steadily the model is getting worse at generating the chosen answers: lower the LR, raise beta, or add an SFT term (`rpo_alpha` or a small `sft` loss weight; check TRL options)), eval loss.
  5. Merge, export and register as `qwen35-2b-rag-dpo-v1` via 6.7; run generation-validation first (did the refusal behaviour regress? over-refusal?), then the harness.
- **Overfitting checks:** val reward accuracy vs train reward accuracy; length drift of generated answers (DPO tends to lengthen answers: compare the mean answer length before/after on the test questions); over-refusal and under-refusal rates.
- **Acceptance check:** DPO adapter + merged + GGUF + Ollama model created; training curves saved; generation validation numbers not worse than SFT on correctness and better on at least one of (citation validity, faithfulness, correct refusal), else record "DPO did not help" honestly.
- **Common pitfalls:** using the base model (not the SFT model) as the starting point and then expecting SFT behaviour; wrong `max_prompt_length` truncating the chunks; the pair data's `prompt` field not being chat-formatted the same way as SFT; fp16 NaNs (lower LR).

### Step 6.12: Final evaluation and gap analysis

- **Goal:** compare base, prompted, fine-tuned (SFT, SFT+DPO, MLX, 4B if done) and the teacher, with the harness.
- **Mode:** YOU WRITE (the analysis, particularly "gap closed").
- **Instructions:**
  1. Create `configs/p6_*.yaml` per model (retrieval fixed; only `generator.model`/`prompt` change) and run `caffeinate -i uv run rag eval run <config>` for each finalist; screening is not possible without answers, so be selective: SFT 2B, SFT+DPO 2B, MLX 2B (to show parity), and 4B-SFT if trained. Keep the GGUF quantisation fixed (Q4_K_M) across all, plus one Q8_0 run for the best model to measure quantisation loss.
  2. `uv run rag eval compare configs/p6_base4b.yaml configs/p6_sft2b.yaml` etc. (paired bootstrap on the same questions).
  3. **Gap closed.** For a metric m (faithfulness, citation accuracy, refusal accuracy): `gap_closed = (m_student - m_base) / (m_teacher - m_base)`. Where `base` = the 4B base (and also report against the base 2B, since the 2B student started lower). Compute a **bootstrap CI for the ratio** by resampling questions and recomputing all three means each time; if the denominator interval includes zero, state that the ratio is unstable. Write the function yourself in `src/rag/eval/gap.py` (YOU WRITE; test with synthetic data).
  4. **Error analysis (required):**
     - confusion of refused/answered vs answerable/unanswerable per model (false-refusal rate and wrong-answer-on-unanswerable rate);
     - citation errors by kind (page wrong, paper wrong, citation to chunk not sent);
     - per-type results (single, multihop, table, comparison, unanswerable) with the caveat of wide intervals;
     - 10 side-by-side answers where SFT beat base, and 10 where it lost (read them).
  5. **Speed and cost table:** tokens/s and time per answer on Mac/Ollama for each model, GGUF size, peak memory, per-question latency; estimated Oracle CPU speed is deferred to Phase 10.
  6. **Judge-circularity check (from 6.4):** re-grade the finalists with the second judge candidate; hand-label a blind sample of 30; do the rankings agree?
  7. **Decision:** which model becomes `generator.model` in the default config? Update `configs/` and the README table.
- **Acceptance check:** a score table with CIs for every model; gap-closed figures with CIs; the decision recorded in `reports/phase6.md`.
- **Common pitfalls:** changing retrieval between runs; evaluating only the combined refusal accuracy; comparing a quantized student with an unquantized teacher without stating it; reporting gap closed on a metric where teacher ~ base; claiming improvements that the paired CI doesn't support.

### Step 6.13: Phase report

Fill `reports/phase6.md` (template below). Commit prompts, configs, scripts, filters, tests, the report and small curves. Do not commit data or models.

## B5. Experiments to run and record

Training runs log to MLflow experiment `rag-train` (name `p6-<what>`); evaluations use `rag-eval`. All evaluations: retrieval fixed to `configs/p5_best_retrieval.yaml`.

| # | Question | Changes | Fixed | Metric | Decision rule |
|---|---|---|---|---|---|
| F1 | Reference points | base 4B / prompted 4B (`answer_v2`) / base 2B / teacher | retrieval | faithfulness, citation, correctness, refusal (judged + code) | establishes the gap |
| F2 | Does SFT help? | 2B SFT vs base 2B and vs base 4B | data, retrieval | paired differences with CIs | adopt if CI excludes 0 on a target metric without a correctness regression |
| F3 | Fine-tune vs prompt | 2B SFT vs prompted 4B | | same | is training worth it vs prompt engineering? |
| F4 | Is the student competitive with the system's model? | 2B SFT vs 4B base | | same + latency | the 2B being close at half the cost is a valid win |
| F5 | DPO on top of SFT | SFT vs SFT+DPO | pairs, beta 0.1 | faithfulness, citation, refusal split, answer length | adopt if improvement with no over-refusal |
| F6 | Data size | 500 / 1,000 / 2,000 / all rows (same recipe) | | val loss + harness faithfulness | learning curve; is more data worth a night? |
| F7 | Refusal share | 0% / 15% / 25% / 40% gold-removed rows | | false-refusal rate vs wrong-answer-on-unanswerable | choose the best trade-off |
| F8 | Filtering | filtered vs unfiltered teacher answers | size matched | faithfulness, citation | does the judge filter earn its cost? |
| F9 | LoRA rank | r = 8 / 16 / 64 (alpha = 2r) | | val loss, harness | smallest rank within noise of the best |
| F10 | Kaggle vs Mac | PEFT 2B vs MLX 2B (same data and examples seen) | | time, memory, quality (paired) | table in B4 6.8 |
| F11 | 4B QLoRA vs 2B LoRA | | | quality, time, memory | stretch |
| F12 | Quantisation | Q8_0 vs Q4_K_M for the best model | | harness delta | is Q4_K_M safe? |
| F13 | DPO pair sources | drop one source at a time (on-policy only vs all) | | faithfulness, citation | which sources earn their place |
| F14 | Circularity | grade finalists with a second judge + 30 blind hand labels | | ranking agreement | report |

Required minimum: F1, F2, F3, F4, F5, F10, F12, F14. The rest as time allows (F6 and F7 are the most instructive).

## B6. Checkpoint quiz (Phase 6)

1. Write the LoRA update equation. How many trainable parameters does rank 16 add to one 2048x2048 matrix, and what fraction is that of the full matrix?
2. Why is B initialised to zero? What would happen if both A and B were random?
3. What does alpha do, and what is the effective scale for r = 16, alpha = 32? What if you double r but keep alpha?
4. Which modules would you adapt and why? How did you find the correct names for Qwen3.5?
5. What does QLoRA quantize, what does it train, and in what precision do gradients flow? Why can't you simply merge a QLoRA adapter into the 4-bit weights?
6. What is completion-only loss? What goes wrong if you also train on the prompt tokens?
7. Why do you build gold-removed examples with the refusal sentence as the target? What would the model learn without them?
8. Your teacher answers also serve as filter targets and your judge is also the evaluator. What bias does this create and how do you check for it?
9. Write the DPO loss. With beta 0.1, log-ratio of chosen +0.4 and of rejected -0.2, what is the loss?
10. Why does PEFT-based DPO not need a second copy of the model? What must you do before DPO if you have an SFT adapter?
11. Why are on-policy rejected samples more valuable than synthetic ones? Name a shortcut DPO can learn from synthetic ones.
12. `rewards/accuracies` goes to 0.95 within 50 steps and the generated answers get longer and wordier. What's happening and what do you try?
13. The merged model converts to GGUF with an error about missing tensors. Name two likely causes and how to diagnose.
14. Fine-tuned model outputs in Ollama ignore the citation format, although validation generation on Kaggle looked fine. Where do you look first?
15. In 2 minutes: when would you choose MLX-LM over PEFT/TRL, and when not?

### Answers (tutor only) (Phase 6)

1. W' = W + (alpha/r) B A; B (2048x16) and A (16x2048): 2 x 32,768 = 65,536 parameters, 1.56% of 4,194,304.
2. Zero-init B makes the adapter's initial output zero, so training starts exactly at the base model; random B would add noise to every layer at step 0 and likely destroy the model's behaviour.
3. It scales the adapter output by alpha/r (here 2). Doubling r with alpha fixed halves the scale (alpha/r = 1), so the adapter's learning speed changes; alpha = 2r keeps it constant.
4. All linear layers of the text model (attention + MLP, including the hybrid blocks' projections), exclude the vision tower and head; found by listing `named_modules()` of Linear layers on the loaded model in 6.1, or `all-linear`.
5. The frozen base weights are quantized to 4-bit NF4; only LoRA matrices (fp16/fp32) train; gradients flow through dequantized activations into the adapters. Merging requires adding a full-precision delta to full-precision weights; adding it to 4-bit weights loses precision or isn't possible; reload the fp16 base and merge.
6. The loss counts only answer tokens. Training on the prompt wastes capacity on memorising chunk text (and may learn text from papers), dilutes the signal and flattens the loss curve.
7. Without them every example has the answer in context, so the model never sees that retrieval can fail, learns "always answer" and hallucinates when chunks lack the answer.
8. Goodhart/self-preference: the student is optimised toward the judge's preferences, so judged scores overstate real gains. Check with code-computed metrics, a second judge, and blind hand labels on a sample.
9. margin = 0.1 x (0.4 - (-0.2)) = 0.06; loss = -ln(sigmoid(0.06)) = ln(1 + e^-0.06) = 0.663.
10. The reference is the same network with adapters disabled. Merge the SFT adapter into the base, then add a fresh adapter so the reference is the SFT model.
11. They come from the distribution the policy actually produces, so the gradient corrects its real mistakes; synthetic rejected answers are often obviously different (longer, shorter, uncited), so DPO learns surface cues like length or citation presence instead of grounding.
12. Reward accuracy that high means pairs are easy/shortcut-separable (length or format). Rebalance length, remove easy synthetic sources, lower LR or raise beta, check logps/chosen, and hand-check pairs.
13. The merged model's architecture class or tensor names differ from the base (text-only vs multimodal save), or the llama.cpp version doesn't support the architecture yet. Diagnose by comparing `config.json` architectures and tensor names in both safetensors; update llama.cpp.
14. The chat TEMPLATE in the Ollama Modelfile (mismatch with training: thinking tags / system prompt), then quantization (compare Q8_0), then the num_ctx truncating the prompt.
15. MLX-LM: fast local iteration on Apple Silicon, small LoRA experiments, no CUDA; not for production (Apple-only) or when you need the exact PEFT/TRL/vLLM toolchain, bigger models, or reproducibility on Linux CI. PEFT/TRL: industry standard, portable, direct HF-format path to vLLM.

## B7. Reading list (Phase 6)

| Reading | What to look for | Supports |
|---|---|---|
| Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021) | Low-rank update, which matrices they adapted, rank ablations | B2.2, 6.6 |
| Dettmers et al., "QLoRA" (2023) | NF4, double quantization, paged optimizers; "all linear layers" finding; hyperparameters | B2.3, 6.9 |
| Rafailov et al., "Direct Preference Optimization" (2023) | The loss derivation, role of beta and the reference model | B2.4, 6.11 |
| Asai et al., "Self-RAG" (2023) | Training a model to critique retrieval and grounding; reflection tokens; relation to refusal | 6.2, 6.10 |
| Hinton et al., "Distilling the Knowledge in a Neural Network" (2015); Kim & Rush, "Sequence-Level Knowledge Distillation" (2016) | Soft vs sequence-level distillation; what you are doing and not doing | B2.1 |
| Zhou et al., "LIMA: Less Is More for Alignment" (2023) | Small, high-quality SFT sets; why filtering beats volume | 6.4, F6 |
| Liu et al., "Lost in the Middle" (2023) | Position effects in long contexts | 6.2 chunk order |
| Hugging Face TRL docs: SFTTrainer, DPOTrainer; PEFT docs: LoRA, QLoRA | Exact current arguments and dataset formats | 6.6, 6.10 |
| `ml-explore/mlx-lm` repo: `LORA.md` | MLX LoRA flags, data formats, fuse and convert | 6.8 |
| llama.cpp README and `convert_hf_to_gguf.py`, `llama-quantize` docs | Supported architectures, quantization types | 6.7 |
| Qwen3.5 model cards (Qwen/Qwen3.5-2B, 4B) | Architecture (hybrid layers), thinking switch, chat template, required Transformers version | 6.1 |
| Pal et al., "Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive" (2024) | Why chosen log-prob can fall during DPO; fix | 6.11 |

## B8. Interview prep (Phase 6)

1. **"Explain LoRA and how you chose the rank and target modules."**
   - Low-rank delta, alpha/r scale; behaviour (not knowledge) change needs low rank; all-linear.
   - Cite: "r=16 gave the same val loss as r=64 within noise (F9), with N M params."
2. **"What is QLoRA and when is it needed?"**
   - NF4, double quant, adapters in higher precision; needed for the 4B on a T4, not for the 2B; speed/accuracy trade-off.
   - Cite memory numbers from your runs.
3. **"How did you build the distillation dataset?"**
   - Prompts from train-split papers, retrieval-realistic contexts, gold-removed refusals, teacher answers, code + validated-judge filters, funnel numbers.
   - Cite: "N prompts -> M kept (P%); refusals Q%."
4. **"What is DPO and how did you build preference pairs?"**
   - Loss, beta, reference; on-policy failures plus synthetic sources; anti-shortcut checks; hand check of 30 pairs (X% agreed).
   - Cite F5 and F13.
5. **"How do you know the fine-tuned model is actually better and not just tuned to your judge?"**
   - Paired bootstrap, code-computed metrics, second judge, blind labels, by-paper split.
   - Cite numbers from F14.
6. **"How much of the gap to the teacher did you close?"**
   - Gap closed with CI per metric; where it didn't; over-refusal trade-off.
7. **"Compare training on Kaggle with PEFT/TRL and on a Mac with MLX."**
   - Your table: time, memory, quality, effort; when each fits.
8. **"How do you deploy a fine-tuned LLM?"**
   - Merge into fp16, GGUF + quantization for llama.cpp/Ollama, HF safetensors for vLLM; versioned names; parity tests; quantization delta (F12).
9. **"What went wrong?"**
   - A real example: template mismatch, NaN with fp16, converter error, over-refusal, DPO lengthening.
10. **"Would you fine-tune or just prompt?"**
    - F3 numbers; costs (data, training, maintenance); fine-tune for format/refusal/latency, prompt for quick wins; fine-tuning is not for adding knowledge.

## B9. Phase report template (`reports/phase6.md`)

```markdown
# Phase 6 report: fine-tuning the answer model
Date / hours spent:

## 1. Summary (3 sentences: best model, gap closed to the teacher, main trade-off)

## 2. Toolchain decisions
- Student model (Qwen3.5 2B/4B or Qwen3 fallback) and evidence; library versions; kernels used

## 3. Distillation data
- Prompt set composition (case/type), teacher choice and why, hours of generation
- Filter funnel (raw -> code -> judge -> kept), split sizes, refusal share
- Judge-circularity mitigations

## 4. SFT runs (table)
| run | model | rows | r/alpha | LR | epochs | time | peak mem | val loss | citation validity | refusal exact |

## 5. Mac MLX vs Kaggle comparison (the table from step 6.8) and recommendation

## 6. DPO
- Pair sources and counts; length-balance check; hand-check agreement (_/30)
- Training curves (accuracies, margins, logps/chosen); result vs SFT

## 7. Export
- Merge, GGUF, quantization, Ollama names; parity test results; Q8 vs Q4_K_M

## 8. Harness results (paired, 95% CI)
| model | correctness | faithfulness | citation | refusal acc | false-refusal | latency | size |
Gap-closed table with CIs.

## 9. Error analysis (refusal confusion, citation error kinds, per type, examples)

## 10. What surprised me / negative results

## 11. Decision: default `generator.model`; what goes to Phase 7 and 10
```

## B10. Definition of done (Phase 6)

- [ ] Toolchain smoke test done; Qwen3.5 vs Qwen3 decision recorded with evidence.
- [ ] Distillation dataset built from train-split papers only; leakage tests pass; funnel recorded; dataset card written.
- [ ] Baselines run: base 4B, prompted 4B, base 2B, teacher (retrieval fixed).
- [ ] 2B LoRA SFT trained on Kaggle with checkpointing and validation checks; adapter saved.
- [ ] Mac MLX-LM run done and the comparison table filled with real numbers.
- [ ] DPO pairs built with anti-shortcut checks and a 30-pair hand check; DPO trained; compared to SFT.
- [ ] Merged HF folder kept; GGUF Q4_K_M created and loaded in Ollama under a versioned name; parity test passed.
- [ ] Harness runs with paired CIs; gap closed per metric; refusal confusion analysed; second-judge/blind-label check done.
- [ ] `reports/phase6.md` written; quiz done; interview answers rehearsed.
- [ ] Nothing paid; no data or weights committed; Kaggle datasets private.

## B11. Handoff (Phase 6 -> Phases 7, 9, 10)

- **Phase 7 (agents):** the chosen answer model's Ollama name and prompt version; its refusal behaviour (agents use "retrieval was weak" signals); tool-calling is **not** trained, so test it before assuming the fine-tuned model can call tools (a fine-tune on citation answers may degrade tool use; check with a 20-case tool-call probe and keep the base model for the agent's tool-using steps if it does).
- **Phase 9:** the fallback chain base 4B -> fine-tuned 2B; latency numbers.
- **Phase 10:** `models/<name>/merged` (HF safetensors + tokenizer) for vLLM on Kaggle; the Q4_K_M GGUF for the Oracle CPU VM (about 1.5 GB for a 2B; check size); tokens/s measurements on the Mac; the exact Modelfile and chat template.
- **Numbers to carry:** the harness table; gap-closed values; quantisation delta; MLX-vs-CUDA table; training hours used on Kaggle.
