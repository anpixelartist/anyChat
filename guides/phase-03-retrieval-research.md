# Phase 3: Retrieval Research

**What gets built.** A controlled experiment programme on top of the Phase 1 retriever and the Phase 2 evaluation harness. You add Qdrant behind the existing `VectorIndex` interface, then test one retrieval technique at a time: chunking (size sweep, section-aware, parent-child), hybrid search with hand-written Reciprocal Rank Fusion (RRF), a cross-encoder reranker, contextual retrieval written by the local 8-9B model (an overnight batch job), ColBERT-style late interaction, query-side transforms (rewriting, multi-query, HyDE) and table chunks. Every technique is a new `Chunker` or a new `Retriever` that wraps another retriever, selected by a YAML config. Every result is a number with a paired-bootstrap confidence interval, plus latency and indexing time. The phase ends with `reports/phase3.md` and one frozen "best stack" config that Phases 5-9 build on.

**Why it matters.** This is where the project stops being "a RAG demo" and becomes research. Most RAG blog posts claim that hybrid search, reranking or contextual retrieval "improves quality". You will find out, on your corpus, with your questions, by how much, at what cost, and where it does nothing or hurts. Negative results are first-class output.

--------------------------------------------------------------------------------

## At a glance

**Time box.** About 40 hours of your time, plus about 25-40 machine hours that mostly run unattended. This is roughly 4 weeks at 10 h/week, one week over the roadmap's 3. If you are behind, use the cut list at the end of this section.

| Step | What | Mode | Your hours |
|---|---|---|---|
| 3.1 | Freeze Phase 2, harness patches (tags, latency, logging, `prepare`) | AI MAY WRITE | 1 |
| 3.2 | PyTorch on Python 3.12 + `device.py` (documents already updated) | AI MAY WRITE | 0.75 |
| 3.3 | OrbStack with a memory cap, Qdrant via compose | AI MAY WRITE | 0.5 |
| 3.4 | `QdrantIndex` + exact-parity test against NumPy | adapter AI, test YOU WRITE | 2 |
| 3.5 | Parser v2: heading offsets and table extraction | YOU WRITE / AI MAY WRITE | 2.5 |
| 3.6 | Chunk size sweep | configs AI, analysis YOU | 1.5 |
| 3.7 | Section-aware chunker | YOU WRITE | 2 |
| 3.8 | Parent-child retrieval | YOU WRITE | 2.5 |
| 3.9 | RRF + hybrid retriever | YOU WRITE | 2.5 |
| 3.10 | Off-the-shelf embedder comparison (bge-small/base), needed by Phase 5 | AI MAY WRITE | 1 |
| 3.11 | Cross-encoder reranker | retriever YOU, scorer AI | 2.5 |
| 3.12 | Table chunks | extraction AI, evaluation YOU | 1.5 |
| 3.13 | Contextual retrieval: prompt, input builder, pilot | YOU WRITE | 2.5 |
| 3.14 | Contextual overnight job + evaluation | YOU WRITE | 1.5 |
| 3.15 | Late interaction (MaxSim by hand, then PyLate) | MaxSim YOU, glue AI | 3.5 |
| 3.16 | Query transforms (rewrite, multi-query, HyDE) | YOU WRITE | 3.5 |
| 3.17 | Stack building, ablations, decision code | YOU WRITE | 2.5 |
| 3.18 | Judged finalist runs | commands | 1 |
| 3.19 | Latency/index tables, report, doc updates | YOU WRITE | 2.5 |

**Prerequisites (Phase 0-2 outputs that must exist).**
- `rag eval check` reports at least 200 scoreable questions, with every type at its minimum; `eval/questions.jsonl` is final.
- Baselines `configs/baseline_dense.yaml` and `configs/baseline_bm25.yaml` have a full `rag eval run` in MLflow, and `reports/phase2.md` states hours per full eval run (call it `H_run`).
- `data/processed/documents-p1.jsonl` and both baseline indexes exist; Phase 1's report gives the index build time (call it `T_idx`) and the chunk count (`N_chunks`).
- A judge chosen by kappa (`judge_model` set in `configs/eval.yaml`), and the 8-9B question-generation model pulled in Ollama.
- `rag eval compare` works on two full runs.
- Tests green, CI green.

**After this phase you can explain:**
- How RRF works, why it uses ranks instead of scores, and why `k = 60`.
- Why a cross-encoder is more accurate but slower than a bi-encoder, and what it costs per query on your Mac.
- What contextual retrieval does, what it costs in hours on a 16 GB laptop with no prompt caching, and whether it paid off on your corpus.
- What MaxSim is and why ColBERT stores one vector per token.
- Why HNSW is approximate, and how you proved Qdrant exact mode matches NumPy.
- Why "parent-child" retrieval changes what the metrics measure, and how to compare chunk sizes fairly.
- Why screening 25 ideas on one test set produces false positives, and what your decision rules do about it.
- Which techniques helped, which did not, and for which question types.

**What runs overnight.** (1) The contextual-chunk job (3.14), roughly 10-60 h of machine time depending on `N_chunks` and your measured speed (see the estimate in 3.13; this can spread over several nights or go to Kaggle). (2) Judged finalist runs (3.18), `H_run` each. (3) Re-embedding for each chunking variant (`T_idx`, run under `taskpolicy -b` in the day). Everything else is minutes.

**Cut list if you are behind** (in this order): 3.10 embedder swap (but keep one bge-small number for Phase 5), multi-query and HyDE in 3.16, PyLate index in 3.15 (keep the hand-written MaxSim reranker), parent-child at the second size.

--------------------------------------------------------------------------------

## Concepts primer

### 1. Why "one change at a time" and why screening is separate from judging

Two systems differ in three ways and score 4 points better. Which change did it? You cannot say. So each experiment changes exactly one thing from a named parent config, everything else fixed, including the embedder, k, test set, and seeds.

Two evaluation tiers (already built in Phase 2):
- **Screen** with `rag eval retrieval CONFIG`: minutes, no generator or judge. It measures whether the right evidence is in the top k.
- **Judged run** with `rag eval run CONFIG`: hours (`H_run`). Only finalists. It measures whether answers got better.

Retrieval gains do not always become answer gains (the generator sees only the top 5, the 4B model may ignore chunk 4, the judge is noisy). So a technique is adopted on retrieval evidence but only kept in the default stack if answers do not get worse.

### 2. Multiple comparisons and the winner's curse

You will compare about 25-30 configurations on the same 200+ questions. At a 95% interval, about 1 in 20 comparisons of two identical systems looks "significant" by luck. And if you pick the best of 8 chunk sizes, its measured score is biased upward because you picked the luckiest one.

What you do about it (the rules are in "Decision rules" below):
- Write the hypothesis before running (a "pre-registration" line in the config comments or MLflow tag).
- Require a minimum effect size (+0.02 recall@5), not only an interval that excludes zero.
- Require the gain to be non-negative in at least 3 of the 4 answerable question types (a cheap robustness check).
- Report the number of comparisons you ran.
- Confirm the final stack on a judged run, which uses a different measurement (answers) from screening.

### 3. Recall, MRR, nDCG (reminder with the one thing that changes in Phase 3)

Defined in design 2.8: **full recall@k** (all evidence items found in the top k chunks), **MRR@10**, **nDCG@10**. Your evidence is quotes, matched by word coverage over the top-k chunks, so metrics work for any chunker.

The catch: bigger chunks contain more words, so they find quotes more easily. Recall@5 with 1024-token chunks covers 5,120 tokens of text; with 128-token chunks only 640. Comparing them at equal k is unfair. For chunking experiments you therefore report two views:
1. **Equal k** (what the pipeline does today).
2. **Equal context budget**: choose k so that k times chunk size is about 2,560 tokens (the baseline: 5 x 512). Example: 128-token chunks use k = 20, 256 uses k = 10, 1024 uses k = 2 or 3.

The generator prompt must fit in 8,192 tokens, so equal budget is also the practical constraint. Log `context_tokens` for every run.

### 4. Reciprocal Rank Fusion (RRF)

Dense scores (cosine, about 0.4-0.8) and BM25 scores (0-30+) live on different scales; adding them directly is meaningless. RRF ignores scores and uses only ranks:

```text
RRF(d) = sum over each ranked list L of  weight_L / (k_rrf + rank_L(d))      (rank starts at 1; k_rrf = 60)
```

A document missing from a list contributes 0 for that list.

Worked example, `k_rrf = 60`. Dense ranking: A, B, C, D. BM25 ranking: C, A, E, B.

| Doc | Dense rank | BM25 rank | Score |
|---|---|---|---|
| A | 1 | 2 | 1/61 + 1/62 = 0.016393 + 0.016129 = **0.032522** |
| C | 3 | 1 | 1/63 + 1/61 = 0.015873 + 0.016393 = **0.032266** |
| B | 2 | 4 | 1/62 + 1/64 = 0.016129 + 0.015625 = **0.031754** |
| E | - | 3 | 1/63 = **0.015873** |
| D | 4 | - | 1/64 = **0.015625** |

Fused order: A, C, B, E, D. Notice that agreement between lists (A, C, B) beats being first in only one list. The constant `k_rrf` controls how steeply rank 1 beats rank 5: small k favours the top of each list, large k flattens. 60 comes from the original paper (Cormack et al., 2009). Fused scores are not cosine similarities; never threshold on them or compare them with dense scores.

### 5. Bi-encoder versus cross-encoder (reranking)

- **Bi-encoder** (nomic, bge-small): encodes query and chunk separately into vectors; similarity is one dot product. Chunk vectors are precomputed, so search is fast, but the model never sees query and chunk together.
- **Cross-encoder** (`bge-reranker-base`): reads `[query] [SEP] [chunk]` together through all layers and outputs one relevance score. It can match "which paper reports X" against the exact sentence. Nothing can be precomputed, so you run it on every (query, candidate) pair: 50 candidates = 50 forward passes of up to 512 tokens each.

So the standard design is two stages: a fast retriever returns the top 50 (recall-oriented), then the reranker reorders them (precision-oriented). The reranker can never recover a chunk the first stage missed, so first-stage recall@50 is its ceiling. Check that number.

### 6. Chunk size trade-off, section-aware and parent-child

- Small chunks (128-256 tokens): one idea per vector, so precise matches; but they lose surrounding context, and the generator gets fragments.
- Large chunks (1024): enough context but the vector is a blurry average of many ideas.
- **Section-aware**: never cut across a section heading, so a chunk is about one topic. Cheap, but uneven sizes.
- **Parent-child ("small-to-big")**: index small child chunks (precise match), but return the larger parent chunk that contains the matched child (enough context). Parents are the unit that the generator and the metrics see. Several children of one parent matching the same query collapse into one parent, scored by its best child.

### 7. Contextual retrieval (Anthropic, Sept 2024)

A chunk like "The model improved by 3.2 points over the baseline." is useless for search: which model? which baseline? Contextual retrieval has an LLM write one or two sentences that situate the chunk in its paper ("This chunk is from the results section of paper X on retrieval-augmented decoding, comparing against dense retrieval baselines on NQ."), and that sentence is prepended to the chunk **before embedding and before BM25 indexing**. The chunk text shown to the generator (and used for evidence matching) is unchanged. Anthropic reported large reductions in failed retrievals, using a frontier model and prompt caching. You have neither: a local 8-9B model and no caching. So the cost is the interesting number.

Cost model without prompt caching (you must measure the two speeds on your Mac):

```text
seconds_per_chunk = prompt_tokens / prefill_speed + output_tokens / decode_speed
total_hours       = N_chunks x seconds_per_chunk x 1.3 / 3600          (1.3 = thermal throttling margin, fanless Air)
```

Example (illustrative; replace with your measurements): 4,000 chunks, 2,000 prompt tokens, 250 tokens/s prefill, 50 output tokens at 20 tokens/s: 8 s + 2.5 s = 10.5 s per chunk, times 1.3, times 4,000 = about 15 h. With 20,000 chunks the same speeds give about 76 h. Whole-paper prompts (20-60k tokens) are impossible in an 8,192-token context, which is why the input builder in 3.13 uses a bounded window.

### 8. Late interaction (ColBERT) and MaxSim

A bi-encoder compresses a chunk into one vector. ColBERT keeps one small vector (e.g. 128 dimensions) per token. The score of a query against a chunk is **MaxSim**: for each query token, find its best-matching document token, then sum.

```text
score(Q, D) = sum over query tokens i of  max over doc tokens j of  (q_i . d_j)
```

Worked example. Query has 2 token vectors q1 = [1, 0], q2 = [0, 1]. Document has d1 = [0.9, 0.1], d2 = [0.2, 0.8], d3 = [0.5, 0.5].
- q1 against d1, d2, d3 = 0.9, 0.2, 0.5, max = 0.9.
- q2 against d1, d2, d3 = 0.1, 0.8, 0.5, max = 0.8.
- score = 0.9 + 0.8 = **1.7**.

Each query word finds its own best match, so "BM25-like" exact-term sensitivity returns inside a neural model. The price is storage: tokens x 128 dims per chunk. 4,000 chunks x 512 tokens x 128 x 2 bytes (fp16) is about 0.5 GB; 20,000 chunks is about 2.6 GB uncompressed. Indexes like PLAID compress and prune this. You will use it two ways: as a reranker over 50 candidates (no index needed, your own MaxSim) and as a full retriever with a PyLate index.

### 9. Query-side transforms

The user's question is often a poor search query. Three ideas, each implemented as a retriever wrapping another retriever:
- **Rewriting**: the 4B model rewrites the question into a keyword-style or self-contained query.
- **Multi-query**: the 4B model writes N paraphrases; retrieve for each; fuse the lists with RRF (reuse your RRF).
- **HyDE** (Hypothetical Document Embeddings, Gao et al. 2022): the 4B model writes a fake answer passage; you embed that passage, because a passage is closer to other passages than a question is. Risk with recent papers: the 4B model has never seen them, so it invents specifics. The invented text is on-topic in style but may point at the wrong facts. This may well be a negative result on your corpus.

Cost: one LLM call per query (3-10 s on the 4B) before retrieval even starts.

### 10. Approximate nearest neighbour (HNSW) versus exact search

Your NumPy index computes every dot product (exact). Qdrant builds an HNSW graph: a layered "small-world" graph where search walks greedily towards the query. It trades a little recall for speed at millions of vectors. At 4-20k vectors, exact search is already fast, so Qdrant will not make this project faster; it adds persistence, filtering, concurrency and a service boundary you need in Phase 9. Qdrant also has an exact mode (`exact=True` in search params) that bypasses the graph; you use it to prove the adapter is correct before you let HNSW introduce differences.

### 11. Paired bootstrap on retrieval metrics (reminder)

For each question, compute the metric under config A and B. The paired difference per question is `d_i = b_i - a_i`. Resample questions with replacement 1,000 times, average `d` each time, take the 2.5th and 97.5th percentiles. If the interval excludes 0, the difference is "clear". Pairing matters because the same hard questions are hard for both systems; unpaired intervals would be much wider. Your `stats.paired_bootstrap` from Phase 2 does this.

--------------------------------------------------------------------------------

## Design decisions for this phase (read before Step 3.1)

1. **Every technique is a Chunker or a Retriever.** No change to the harness except the small patches in 3.1. `Retriever.retrieve(query, k) -> list[ScoredChunk]` stays the only extension point.
2. **Config schema grows by nesting.** `retriever` gets a `kind` of `dense | bm25 | hybrid | rerank | parent_child | maxsim_rerank | pylate | rewrite | multi_query | hyde`, and wrapping kinds have an `inner` (or `members`) field. New fields are optional (`None`) and omitted from the hash when `None`, so old config hashes do not change. Add `tests/test_config.py::test_phase2_hashes_stable` that pins the hash of both baseline configs before you touch `config.py`. If you cannot keep them stable, accept a one-time re-hash and re-run both baselines' retrieval evaluations (minutes); note the old-to-new mapping in the report.
3. **Chunk gets two new optional fields**: `context: str = ""` (the contextual or heading prefix, used only for indexing) and `kind: "text" | "table" = "text"`, plus `parent_id: str | None = None`. Add a method `Chunk.indexed_text(use_context: bool) -> str` returning `context + "\n" + text` or `text`. **Evidence matching and the generator always use `chunk.text`**, never the context. This keeps metrics honest: a context sentence can only help find a chunk, never fake evidence.
4. **Config file names** follow `configs/p3_<id>_<slug>.yaml`, where `<id>` is the experiment ID from the matrix below (for example `configs/p3_chk03_size256.yaml`). Every config states its parent in a comment: `# parent: p3_hyb01_rrf60.yaml`.
5. **Ollama and `OLLAMA_MAX_LOADED_MODELS=1`.** The embedder (nomic, via Ollama) and the 4B model count as separate loaded models, so alternating "embed query, call 4B, embed query..." makes Ollama unload and reload on every call (seconds each). Query transforms therefore work in two phases: a `prepare(queries)` step that runs all LLM calls in a batch and caches them, then retrieval. 3.1 adds `prepare` to the harness.
6. **During the overnight contextual job, nothing else uses Ollama.** The 8-9B model owns the memory. Do offline work (reading, writing code, BM25-only evaluations, in-process bge embedding if it fits) while it runs, not Ollama-based evaluations.
7. **PyTorch arrives now, not in Phase 4**, because the reranker (`bge-reranker-base`) runs in-process on MPS. `device.py` therefore arrives in Phase 3 (Step 3.2) and Phase 4 copies it into `llm_from_scratch/` (that package shares no code with `rag` by design). MLX stays in Phase 4.

--------------------------------------------------------------------------------

## The experiment matrix (all in one place)

IDs are used in config file names, MLflow tags and the report. "Stage": S = screen with `rag eval retrieval`; J = judged finalist. "Machine cost" is hours on the Mac, in terms of your own Phase 1/2 numbers: `T_idx` = time to chunk, embed and index the baseline; `Q` = a retrieval-only eval (about 2-10 minutes); `H_run` = a full judged run. Dense embedding via Ollama dominates indexing, so any change that alters chunk text costs about one `T_idx` (smaller chunks cost somewhat more because of per-request overhead).

| ID | Config file | One change from parent | Parent | Primary hypothesis (write yours before running) | Machine cost |
|---|---|---|---|---|---|
| BASE-D | `baseline_dense.yaml` | (Phase 2 baseline, re-run with latency logging) | - | reference | Q |
| BASE-B | `baseline_bm25.yaml` | baseline BM25 | - | reference | Q |
| IDX01 | `p3_idx01_qdrant_exact.yaml` | NumPy index to Qdrant exact mode | BASE-D | identical metrics, higher latency | `T_embed_cached` + Q |
| IDX02 | `p3_idx02_qdrant_hnsw.yaml` | exact to HNSW (default params) | IDX01 | overlap@20 >= 0.99; metrics within noise | Q |
| CHK01 | `p3_chk01_size128.yaml` | size 128, overlap 16 | BASE-D | better precision, worse at equal k, maybe better at equal budget | `T_idx` + Q |
| CHK02 | `p3_chk02_size256.yaml` | size 256, overlap 32 | BASE-D | as above | `T_idx` + Q |
| CHK03 | `p3_chk03_size1024.yaml` | size 1024, overlap 128 | BASE-D | recall up at equal k (more text), down at equal budget | `T_idx` + Q |
| CHK04 | `p3_chk04_section.yaml` | section-aware, max 512 | BASE-D | tiny gain on single/table, none elsewhere | `T_idx` + Q |
| CHK05 | `p3_chk05_section_prefix.yaml` | add `Title > Section` as embed-only prefix | CHK04 | the free version of contextual retrieval; gain on cross-paper types | `T_idx` + Q |
| CHK06 | `p3_chk06_parent_c128_p512.yaml` | parent-child: child 128 / parent 512 | BASE-D | better equal-context recall than CHK01 | `T_idx` + Q |
| CHK07 | `p3_chk07_parent_c256_p1024.yaml` | child 256 / parent 1024 | BASE-D | as above, bigger context | `T_idx` + Q |
| HYB01 | `p3_hyb01_rrf60.yaml` | dense + BM25 fused by RRF, `k_rrf` 60, depth 50 | best of CHK | gain on table/single (exact numbers, acronyms), small elsewhere | Q |
| HYB02 | `p3_hyb02_rrf_k10.yaml` / `p3_hyb02b_rrf_k100.yaml` | `k_rrf` 10 and 100 | HYB01 | flat | 2Q |
| HYB03 | `p3_hyb03_depth20.yaml` / `p3_hyb03b_depth100.yaml` | candidate depth 20 and 100 | HYB01 | small | 2Q |
| EMB01 | `p3_emb01_bge_small.yaml` | embedder to bge-small-en-v1.5 (in-process) | HYB01's dense member, dense-only | comparable to nomic | `T_idx_bge` + Q |
| EMB02 | `p3_emb02_bge_base.yaml` | embedder to bge-base-en-v1.5 | EMB01 | slightly better, slower | `T_idx_bge` + Q |
| RRK01 | `p3_rrk01_dense_top50.yaml` | rerank dense top 50 with bge-reranker-base | best dense | big gain in recall@5/MRR | Q (+ rerank time) |
| RRK02 | `p3_rrk02_hybrid_top50.yaml` | rerank hybrid top 50 | HYB01 | best so far | Q |
| RRK03 | `p3_rrk03_depth20.yaml` / `p3_rrk03b_depth100.yaml` | rerank depth 20 and 100 | RRK02 | diminishing returns beyond 50 | 2Q |
| TBL01 | `p3_tbl01_tables_md.yaml` | add table chunks (markdown) | current best | gain only on `table` type | `T_idx` + Q |
| TBL02 | `p3_tbl02_tables_rows.yaml` | table chunk format: header-repeated row groups | TBL01 | better for big tables | `T_idx` + Q |
| CTX01 | `p3_ctx01_bm25_only.yaml` | contexts prepended for BM25 only | BASE-D chunker | gain on cross-paper/comparison | contexts (overnight) + Q |
| CTX02 | `p3_ctx02_dense_only.yaml` | contexts for dense only | BASE-D chunker | gain | `T_idx` + Q |
| CTX03 | `p3_ctx03_both.yaml` | contexts for both | BASE-D chunker | largest of the three | `T_idx` + Q |
| CTX04 | `p3_ctx04_both_4b.yaml` (optional) | contexts written by the 4B instead of 8-9B | CTX03 | slightly worse, 2x cheaper | overnight job again |
| LI01 | `p3_li01_maxsim_rerank.yaml` | rerank top 50 with your MaxSim over ColBERT vectors | best first stage | comparable to cross-encoder, lower latency | encode + Q |
| LI02 | `p3_li02_pylate_index.yaml` | ColBERT as first-stage retriever (PyLate index) | BASE-D | comparable or better than dense | index + Q |
| QRY01 | `p3_qry01_rewrite.yaml` | 4B rewrites the query | current best | small gain or loss | LLM batch + Q |
| QRY02 | `p3_qry02_multiquery3.yaml` | 3 paraphrases + original, RRF-fused | current best | gain on multi-hop/comparison | LLM batch + Q |
| QRY03 | `p3_qry03_hyde_replace.yaml` | HyDE passage replaces the query for the dense member | current best | likely neutral/negative | LLM batch + Q |
| QRY03b | `p3_qry03b_hyde_concat.yaml` | query + HyDE passage | QRY03 | maybe small gain | Q |
| STK | `p3_stk_<n>_*.yaml` | greedy stack, one component added each time | previous stack | (see 3.17) | Q each |
| ABL | `p3_abl_<component>.yaml` | final stack minus one component | final stack | shows interactions | Q each |
| FIN | `p3_fin_*.yaml` | up to 3 finalists | - | - | `H_run` each (overnight) |

**Order of execution** is the order of the steps below. Experiments in a family are compared against their listed parent, not against each other, unless the rule says "winner of family".

--------------------------------------------------------------------------------

## Decision rules (fixed before you run anything)

Write these into `reports/phase3.md` first and do not change them after seeing results. They are also implemented as a function in 3.17.

Primary metric **P = full recall@5** over the answerable types (the generator sees 5 chunks). Secondary: MRR@10, nDCG@10, recall@20 (recall@20 is the reranker's ceiling signal). `rag eval compare A B` gives paired differences with 95% intervals.

1. **Adopt (keep in the stack)** if all hold:
   - the paired interval for P excludes 0 on the positive side, and the point estimate is at least +0.02;
   - the difference in P is non-negative (point estimate >= 0) in at least 3 of the 4 answerable types (single, multihop, table, comparison);
   - the cost passes the budget gate below.
2. **Reject** if the interval excludes 0 on the negative side, or the point estimate is below +0.01. Record it as a negative result with its numbers.
3. **Inconclusive, not adopted**: anything not covered by rules 1 and 2 (for example a clear but small gain of +0.01 to +0.02). If additionally the interval includes 0 and the point estimate is >= +0.03, promote to a judged run only if there are fewer than 3 finalists already; otherwise record "inconclusive".
4. **Cost gate.** Interactive retrieval budget: p95 retrieval latency (everything before generation, including query embedding and LLM-based query transforms) is at most 3 s for the default stack. A technique that passes rule 1 but breaks the budget is "adopted as optional" (`p3_fin_quality.yaml`), not in the default. Offline cost (index time, overnight jobs) is reported but is not a gate; it is a "worth it?" judgement you write down.
5. **Targeted techniques** (table chunks only): adopt if P on the `table` type improves with an interval excluding 0 and overall P is not worse (overall interval lower bound above -0.02). Do not apply the 3-of-4 rule to them.
6. **Per-type numbers** (about 30-70 questions each, intervals roughly +-15 points) are used for the 3-of-4 sign rule and for writing hypotheses, never to decide a single type's fate (except rule 5).
7. **Ties.** If two options are not clearly different, keep the simpler or cheaper one.
8. **Family winners** (for sweeps such as chunk size): pick by P at equal context budget when sizes differ; ties go to the smaller index. State the number of values tried in the report (winner's curse).
9. **Judged confirmation.** For finalists, adoption into the final default also requires that validated answer criteria (correctness, and faithfulness/citation if validated) do not regress (interval for the paired difference does not exclude 0 on the negative side). If retrieval improved but answers did not, report it as such; do not hide it.
10. **Budget of comparisons.** Count every `rag eval compare` you run; the report states the count and notes that about 5% of comparisons of equal systems would look significant by chance.

--------------------------------------------------------------------------------

## Steps

### Step 3.1: Freeze Phase 2 and patch the harness

- **Goal**: lock the baseline, then add four small harness features that all later steps use.
- **Why**: every Phase 3 number must be comparable to Phase 2. Without latency logging, tags and a `prepare` hook, query transforms and the report table cannot be built.
- **Mode**: AI MAY WRITE (the harness patches); you review the diff and write the tests listed.
- **Files**: `src/rag/eval/run.py`, `src/rag/eval/tracking.py`, `src/rag/eval/compare.py`, `src/rag/cli.py`, `src/rag/retrieval/base.py`, `tests/test_eval_e2e.py`, `Makefile`.
- **Instructions**:
  1. `git tag phase2-final`. Run `rag eval check` and note `testset_version()` (the SHA-256 of `questions.jsonl`). It must not change during Phase 3. If you find a bad question, record it in the report and do not edit the file (or, if you must, rerun both baselines and restart comparisons from scratch).
  2. Re-run baselines retrieval-only: `rag eval retrieval configs/baseline_dense.yaml` and the BM25 one. Confirm the numbers equal Phase 2's (this proves nothing drifted).
  3. Ask the AI for these patches:
     - **Tags**: `rag eval retrieval CONFIG --id CHK02 [--parent CHK01]` logs an MLflow run in experiment `rag-retrieval` named `<ID>-<config-hash>` with tags `phase3_id`, `parent`, `family`, `stage=screen`, and metrics `<metric>[_<type>]` with `_low`/`_high` (same naming as `log_eval_run`). The same flag works on `rag eval run` (`stage=final`, experiment `rag-eval`).
     - **Latency**: `rag eval retrieval CONFIG --latency` runs the first 60 answerable questions one at a time through `retriever.retrieve(question_text, 20)` with no pre-batching, discards the first 3 as warm-up, and records `latency_ms_p50`, `latency_ms_p95` and the `llm_ms` share if any. It also records `index_build_s` (read from a small `build_info.json` that `rag index` writes next to the index: wall seconds, chunk count, vectors dimension, disk bytes). In the normal (non-latency) path the harness embeds all questions in one batch, so its per-query timings exclude embedding; the `--latency` path includes it. This difference is deliberate and is why the flag exists.
     - **`prepare` hook**: in `src/rag/retrieval/base.py` add an optional protocol `Preparable` with `prepare(queries: list[str]) -> None`. `retrieval_eval` calls `retriever.prepare(all_question_texts)` once before the loop if the retriever has it (wrapping retrievers forward it to their inner retriever).
     - **`context_tokens`** in the run record: mean number of `n_tokens` over the top `top_n` chunks across questions.
  4. Check `rag eval compare A B` works on two retrieval-only runs (it reads `rankings.jsonl`, recomputes per-question metrics and paired-bootstraps them). If Phase 2's version only supports full runs, extend it: YOU WRITE this extension (it is evaluation logic): compute per-question `recall@5`, `recall@20`, `MRR@10`, `nDCG@10` from both rankings files, align by `qid`, call `paired_bootstrap`, and also print per-type differences.
- **Hints for the tutor**: Explain why latency is measured unbatched. Ask: "Why would pre-batching question embeddings make the dense retriever look faster than it is in production?"
- **Acceptance check**:
  - `git tag` shows `phase2-final`.
  - `uv run pytest` passes.
  - `rag eval retrieval configs/baseline_dense.yaml --id BASE-D --latency` prints p50 and p95 and logs an MLflow run tagged `phase3_id=BASE-D`.
  - `rag eval compare configs/baseline_dense.yaml configs/baseline_bm25.yaml --retrieval-only` (flag name is yours) prints paired differences with intervals.
- **Common pitfalls**: Comparing runs made with different test-set versions (check the version is logged and compared). Reading latency from the batched path. Forgetting that the first call after Ollama loads a model includes seconds of load time (warm up before timing).

### Step 3.2: PyTorch on Python 3.12 and `device.py`

- **Goal**: install `torch` and `sentence-transformers` in an optional group, confirm the Apple GPU (MPS) works on Python 3.12, and add `src/rag/device.py`. `ROADMAP.md` and the design document already say PyTorch and `device.py` arrive in Phase 3, so only verify that they do.
- **Why**: the Phase 3 reranker and the bge embedders run in-process on PyTorch, so PyTorch and `get_device()` arrive now (as an optional dependency group), and MLX arrives in Phase 4. The roadmap and design document already reflect this.
- **Mode**: AI MAY WRITE.
- **Files**: `pyproject.toml`, `uv.lock`, `src/rag/device.py`, `tests/test_device.py`, `.github/workflows/ci.yml` (verify only).
- **Instructions**:
  1. In `pyproject.toml` add optional extras (not in the default install, so CI stays light): `ml = ["torch", "sentence-transformers"]`, `qdrant = ["qdrant-client"]`, `colbert = ["pylate"]`. Do not invent versions: let `uv` resolve and commit `uv.lock`.
  2. `uv sync --extra ml`, then verify on the pinned Python 3.12:
     ```bash
     uv run python -c "import torch, sys; print(sys.version.split()[0], torch.__version__, torch.backends.mps.is_available(), torch.backends.mps.is_built())"
     ```
     Expected: `3.12.x`, a torch version, `True True`. If `uv` cannot find a macOS arm64 wheel for Python 3.12, **check**: the torch "Get Started" page for the current supported Python versions and the install command, and tell the tutor what you found.
  3. `src/rag/device.py`: `get_device() -> str` returning `"cuda"` if `torch.cuda.is_available()`, else `"mps"` if `torch.backends.mps.is_available()`, else `"cpu"`. Import `torch` inside the function so `import rag.device` works without the `ml` extra (CI does not install it); if torch is missing it returns `"cpu"`. Optional override via env var `RAG_DEVICE`. Test with monkeypatching.
  4. Check PyLate resolves alongside torch: `uv sync --extra ml --extra colbert --dry-run` (or `uv lock` after adding the extra). If it conflicts, note it; 3.15 has a fallback.
  5. CI: confirm `uv sync --frozen` (no extras) still passes on Ubuntu. Any test needing torch, Qdrant server or PyLate is marked `@pytest.mark.integration` and skipped unless the extra is installed (use `pytest.importorskip`).
  6. **Check the documents (no edits needed).** `ROADMAP.md` (Phase 0 and Phase 3 bullets) and `docs/designs/local-rag-system.md` (the "How later phases fit" table and design principle 3) already say PyTorch and `device.py` arrive in Phase 3 and MLX in Phase 4. Read those lines and tell the tutor if anything disagrees with what you built.
- **Hints for the tutor**: MPS is Apple's GPU backend for PyTorch; the "unified memory" means the model and the data share the same 16 GB, so the reranker (about 1 GB in fp32) counts against the budget. Misconception: MPS is not CUDA; some ops are missing, and `PYTORCH_ENABLE_MPS_FALLBACK=1` makes unsupported ops fall back to CPU instead of crashing.
- **Acceptance check**: the command in item 2 prints `True True`; `uv run pytest tests/test_device.py` passes; `uv sync --frozen` without extras still works; the planning documents already match (nothing to commit for them).
- **Common pitfalls**: running `pip install torch` outside `uv` (wrong Python); adding torch to the default dependencies and slowing CI; `import torch` at module top of files CI imports.

### Step 3.3: OrbStack with a memory cap, and Qdrant in Docker

- **Goal**: install OrbStack, cap its memory, and start Qdrant from a compose file.
- **Why**: Qdrant is a service; containers on macOS run in a Linux VM, which on a 16 GB machine must be fenced so it cannot starve Ollama.
- **Mode**: AI MAY WRITE.
- **Files**: `docker-compose.yml` (project root), `Makefile` (targets `qdrant-up`, `qdrant-down`), `.gitignore` (`data/qdrant/`), `docs/setup-mac.md`.
- **Instructions**:
  1. `brew install --cask orbstack`, open it once to finish setup (it provides the `docker` CLI). OrbStack is free for personal use (check: orbstack.dev licence page if you use it for work).
  2. Cap VM memory at 4 GB: Settings > System > Memory limit (4 GB), or from the shell `orbctl config set memory_mib 4096` (check: `orbctl config show` for the exact key on your version). Confirm with `docker info | grep -i "total memory"`.
  3. `docker-compose.yml`: one service `qdrant` using image `qdrant/qdrant` pinned to a specific tag (check: the latest stable tag on Docker Hub; do not use `latest`), ports `6333:6333` (REST) and `6334:6334` (gRPC), volume `./data/qdrant:/qdrant/storage`, `mem_limit: 1g`, `restart: "no"`, and a healthcheck (`curl`-free: check the Qdrant docs for the current health endpoint, usually `GET /healthz` on 6333).
  4. `make qdrant-up` = `docker compose up -d qdrant`; `make qdrant-down` = `docker compose stop qdrant`. Stop it when you are not experimenting.
  5. Add `QDRANT_URL=http://localhost:6333` to `.env.example` and `Settings` (a machine-specific value, so it belongs in `.env`, not in configs).
- **Hints for the tutor**: Explain why a container cannot use the Mac GPU (Linux VM, no Metal passthrough) and therefore only services live in containers. Ask: "Why is the Qdrant data volume on the Mac filesystem instead of inside the container?" (persistence across container re-creation).
- **Acceptance check**: `make qdrant-up && curl -s localhost:6333/collections` returns JSON with an empty `collections` list; `docker stats --no-stream` shows memory well under the 1 GB limit; Activity Monitor's memory pressure is green with Ollama idle.
- **Common pitfalls**: leaving the VM at its default (unlimited-ish) memory; `latest` image tags drifting between machines; forgetting that port 5000 is taken by AirPlay (not relevant to Qdrant, but relevant to MLflow, which uses 5001).

### Step 3.4: `QdrantIndex` and the exact-parity test (IDX01, IDX02)

- **Goal**: a `QdrantIndex` that implements `VectorIndex` (`add`, `search`, `save`, `load`), and a test proving that in exact mode it returns the same results as `NumpyIndex`.
- **Why**: "Build it yourself first, then use the library." Your NumPy search is the ground truth. If Qdrant disagrees, the adapter is wrong until proven otherwise.
- **Mode**: adapter is AI MAY WRITE; the parity test and the interpretation are YOU WRITE.
- **Files**: `src/rag/index/qdrant_index.py`, `src/rag/config.py` (add `IndexConfig`), `src/rag/index/build.py`, `tests/test_qdrant_index.py` (uses `QdrantClient(":memory:")`, runs in CI), `tests/integration/test_qdrant_parity.py` (needs the server and your real index; skipped otherwise), `configs/p3_idx01_qdrant_exact.yaml`, `configs/p3_idx02_qdrant_hnsw.yaml`.
- **Instructions (adapter, for the AI)**:
  - `uv sync --extra qdrant`. Config: `index: {kind: numpy|qdrant, exact: bool, hnsw_m: 16, hnsw_ef_construct: 100, ef_search: null}`; `None` when absent so old hashes are unchanged.
  - Collection name `rag_<chunk-hash>_<embedder-name>`; vectors size = dim, distance = Cosine (vectors are already unit length, so cosine equals dot product).
  - Point id = the row number (int); payload = `{"chunk_id": ...}`. (Chunk ids are 16 hex characters, which are not valid Qdrant ids, and ints are the simplest.) The adapter keeps `ids: list[str]` and maps back.
  - `add` upserts in batches of 256, then waits for indexing to finish. `search(vector, k)` uses `query_points` with `search_params=SearchParams(exact=self.exact)` and returns `[(chunk_id, score)]` sorted by score descending.
  - `save(dir)` writes `meta.json` (collection name, count, dim, SHA-256 of the ids list); `load(dir)` reconnects and fails loudly if the collection is missing or its count differs. Re-`add` into an existing collection with the same name deletes and recreates it (idempotent builds).
  - `rag index CONFIG` builds the Qdrant index from the cached `vectors.npy` (no re-embedding).
  - **Check** the current `qdrant-client` API names (`query_points` versus the older `search`) against its docs; do not trust memory.
- **Instructions (parity test, YOU WRITE)**: in `tests/integration/test_qdrant_parity.py`:
  1. Load the baseline dense vectors and chunk ids, build `NumpyIndex` and `QdrantIndex(exact=True)` from the same vectors.
  2. For every question vector (your batch from the eval run) plus 1,000 random chunk vectors as queries, get top 20 from both.
  3. Assert: the id lists are identical, except that adjacent entries whose NumPy scores differ by less than `1e-6` may be swapped (ties); and `max |score_numpy - score_qdrant| < 1e-5` (float32 rounding).
  4. Assert the metrics from `rag eval retrieval configs/p3_idx01_qdrant_exact.yaml` equal `BASE-D` to 4 decimals.
  5. Then switch to HNSW (`exact: false`): compute `overlap@20` = |top20_numpy intersect top20_hnsw| / 20 averaged over queries, and record the metrics difference. Record p50/p95 search latency for NumPy, Qdrant exact, Qdrant HNSW (1,000 queries, after warm-up).
- **Hints for the tutor**: Explain why scores can differ in the 7th decimal (float32 accumulation order) and why that can flip ties but not real orderings. Ask: "If overlap@20 is 0.97, how many of the 20 results differ on average, and why might metrics still be unchanged?" Misconception: "a vector database makes search more accurate". It makes it faster at scale and adds features; HNSW is the opposite of more accurate.
- **Acceptance check**:
  - `uv run pytest tests/test_qdrant_index.py` passes in CI mode (in-memory client).
  - `uv run pytest tests/integration -m integration` passes against the running server.
  - IDX01 metrics equal BASE-D exactly. IDX02 overlap@20 is reported (expected >= 0.99; if lower, increase `ef_search`/`hnsw_ef_construct` and record the effect).
  - A three-row latency table (NumPy, Qdrant exact, Qdrant HNSW) is in your notes. The honest expected finding is that NumPy is as fast or faster at this scale.
- **Common pitfalls**: comparing Qdrant HNSW against NumPy and calling the difference "a bug"; forgetting `wait=True` so searches run before indexing finishes; indexing un-normalised vectors under cosine distance and then wondering why scores differ from NumPy's dot product (Qdrant normalises for cosine; the scores should still match if inputs are unit length); using `:memory:` mode for performance numbers (it is a Python reimplementation, not the server).

### Step 3.5: Parser v2: heading offsets and table extraction

- **Goal**: extend the parser so sections can be cut mid-page and tables are captured as structured objects, without changing the page text.
- **Why**: Phase 1 tags each page with one section, which is not enough for section-aware chunking. Tables are garbled in page text and are needed for table chunks. Doing both in one parser version means one re-ingest.
- **Mode**: heading offsets YOU WRITE (it extends your Phase 1 heading detector); table extraction AI MAY WRITE, you review the filters.
- **Files**: `src/rag/corpus/parse.py`, `src/rag/types.py`, `tests/test_parse.py`, `tests/fixtures/make_fixtures.py`.
- **Instructions**:
  1. Types: `Heading(char_offset: int, level: int, title: str)` (offset in the page's text) and `Table(bbox: tuple[float,float,float,float], rows: list[list[str]], caption: str, markdown: str)`. `Page` gains `headings: list[Heading] = []` and `tables: list[Table] = []`. The page `text` must be byte-for-byte what v1 produced, so every evidence quote in `eval/questions.jsonl` still validates. `PARSER_VERSION = 2`; output file `documents-p2.jsonl`.
  2. **Headings (YOU WRITE)**: your v1 detector already finds heading lines (font size or numbering). Record the character offset where each heading line starts in the assembled page text and its level (number of dots in `3.2.1`, or by font-size rank). Keep the existing per-page `section` field (the last heading seen at the page's start, carried across pages).
  3. **Tables (AI MAY WRITE)**: use PyMuPDF `page.find_tables()`, which returns a `TableFinder` with `.tables`; per table use `.extract()` for rows and `.to_markdown()` if available in your installed version (check the PyMuPDF docs for the exact method names; fall back to building markdown yourself). Filters: at least 2 rows and 2 columns; drop tables where more than 50% of cells are empty; drop tables whose bbox covers more than 90% of the page (usually a two-column layout false positive). Caption: the nearest text line above (or below) the bbox starting with `Table <n>`, else empty.
  4. Run `rag ingest` (it writes `documents-p2.jsonl`), then `rag eval check`. It must still pass with zero errors. Print stats: tables found per paper, number of papers with zero tables, 10 random tables as markdown for a human check.
- **Hints for the tutor**: Why does the parser version name the output file? (So Chunks, indexes and evidence checks can never silently mix parser outputs.) Ask: "Why must page text not change in v2?" (the evidence quotes and every earlier run depend on it).
- **Acceptance check**: `rag eval check` exits 0 on the v2 parse; `uv run pytest tests/test_parse.py` passes with new tests (headings with offsets across a page, tables in the fixture PDF found with the right row count); your notes list "N tables found in M of 150 papers; K of 10 inspected tables are correct".
- **Common pitfalls**: computing heading offsets on text before header/footer removal (offsets point at the wrong place); `find_tables` finding "tables" in bulleted lists and equations; PyMuPDF versions differing in method names (read the docs for the installed version); tables of numbers spanning pages (accept: one chunk per page-part, note in the report).

### Step 3.6: Chunk size sweep (CHK01-CHK03)

- **Goal**: measure how chunk size changes retrieval at equal k and at equal context budget.
- **Why**: chunk size is the cheapest and most-misunderstood knob in RAG; you will see the confound that bigger chunks look better at equal k.
- **Mode**: configs AI MAY WRITE; analysis and the write-up YOU WRITE.
- **Files**: `configs/p3_chk01_size128.yaml`, `p3_chk02_size256.yaml`, `p3_chk03_size1024.yaml` (copies of `baseline_dense.yaml` with `chunker.size` and `overlap` = size/8 changed, everything else unchanged), `notes/phase3-chunking.md`.
- **Instructions**:
  1. Pre-register: for each size write a one-line hypothesis (in the config header comment).
  2. For each config: `taskpolicy -b uv run rag index configs/p3_chk01_size128.yaml` (time it; `build_info.json` records it), then `rag eval retrieval configs/p3_chk01_size128.yaml --id CHK01 --parent BASE-D`. Do all three sizes plus BASE-D (512).
  3. Equal-budget view: for each size make a second config that changes only `retriever.k` and `generator.top_n` so that top_n x size is about 2,560 tokens: 128 -> top_n 20; 256 -> 10; 512 -> 5; 1024 -> 3 (3,072; slightly above, note it). Name them `p3_chk01b_size128_budget.yaml`, etc. Retrieval-only runs for these use `k = max(20, top_n)`.
  4. Compare each against BASE-D using `rag eval compare` for both views. Build a table: size, chunks, index time, recall@5, recall@20, MRR@10, nDCG@10, context tokens, and the verdict per the decision rules (family winner by P at equal budget).
  5. Write `notes/phase3-chunking.md`: which size wins at equal k, which at equal budget, and why they differ. Verify the 1024 vs 8,192-token window arithmetic: 3 x 1024 + prompt + question + answer must fit.
- **Hints for the tutor**: Draw the trade-off on paper. Ask: "At equal k, why must 1024 beat 128 for reasons unrelated to quality?" Misconception: "the best chunk size is a property of the embedder". It is a property of the embedder, the questions and the generator's context budget together.
- **Acceptance check**: three new retrieval runs plus three budget runs logged in MLflow with `phase3_id` tags; the comparison table exists; the winner at equal budget is named (it becomes the "chunking default" for later steps, unless 3.7/3.8 beat it).
- **Common pitfalls**: comparing recall@5 across sizes and concluding "1024 is best"; forgetting that Phase 1's chunk-hash includes size so indexes do not collide (they should not; verify with `ls data/processed`); embedding 128-token chunks takes longer per token (more requests) than 512, so index time is not proportional to token count.

### Step 3.7: Section-aware chunker (CHK04, CHK05)

- **Goal**: a chunker that never crosses a section heading, and a variant that adds the paper title and section name as an embed-only prefix.
- **Why**: it tests whether respecting document structure helps; the prefix variant is the zero-cost cousin of contextual retrieval, so it is also the null hypothesis your 8B model must beat in 3.14.
- **Mode**: YOU WRITE.
- **Files**: `src/rag/chunking/section.py`, `src/rag/config.py` (`ChunkerConfig.kind: "section"`, fields `max_size`, `min_size`, `overlap`, `prefix: bool`), `tests/test_section_chunker.py`, `configs/p3_chk04_section.yaml`, `configs/p3_chk05_section_prefix.yaml`.
- **Instructions**:
  - Interface: `SectionChunker(max_size=512, min_size=64, overlap=64, tokenizer_path=..., prefix=False).chunk(document) -> list[Chunk]`.
  - Algorithm (write it yourself):
    1. Join page texts as in the fixed chunker and keep the offset of each page; convert each page's `headings` offsets to document offsets.
    2. Section spans = text between consecutive headings (level <= 2 splits; deeper headings stay inside). Text before the first heading is its own span ("front matter").
    3. For each span: if it has at most `max_size` tokens, it is one chunk. If longer, split it with the same windows-with-overlap logic as `FixedTokenChunker`, but windows never leave the span.
    4. Spans shorter than `min_size` tokens merge into the following span (or the previous one for the last span).
    5. Chunk text is cut from the original string by character offsets (design rule); `section` = the span's heading title; pages from offsets.
  - `prefix=True` sets `chunk.context = f"{paper.title} > {section}"`; indexing uses `indexed_text(True)` for dense and for BM25 (add a config flag `index_context: [dense, bm25]` that defaults to both, used again in 3.14).
  - Required tests: no chunk spans two level-<=2 headings; chunks cover all text (every character offset of the span belongs to at least one chunk); short sections merge; token counts never exceed `max_size`; chunk text equals `document_text[char_start:char_end]`; with prefix, `chunk.text` is unchanged and `chunk.context` is set.
  - Run CHK04 and CHK05 as in 3.6. Compare CHK04 against BASE-D (or the 3.6 size winner if it is 512-comparable; state which parent you used), and CHK05 against CHK04.
- **Hints for the tutor**: Ask: "Why must `chunk.text` stay un-prefixed even in CHK05?" (metrics and the generator use text; the evidence quote matcher must not be helped by the prefix). Misconception: "section-aware is always better"; with uneven chunk sizes some sections become single huge or tiny chunks.
- **Acceptance check**: tests pass; chunk-size histogram (min/median/max tokens) printed for CHK04; both runs logged and compared with verdicts per the decision rules.
- **Common pitfalls**: heading offsets in page coordinates used as document offsets; overlap windows crossing into the next section; merging tiny sections but then exceeding `max_size` (re-split after merging); using only `Page.section` (which is per page) and losing mid-page boundaries.

### Step 3.8: Parent-child retrieval (CHK06, CHK07)

- **Goal**: index small child chunks, return the larger parent chunk containing the best-matching child.
- **Why**: it decouples "what is easy to match" from "what is useful to read", and it changes what the metrics measure, which is the lesson.
- **Mode**: YOU WRITE.
- **Files**: `src/rag/chunking/parent_child.py`, `src/rag/retrieval/parent_child.py`, `src/rag/index/chunk_store.py` (add parent lookup), `src/rag/index/build.py`, `src/rag/config.py`, `tests/test_parent_child.py`, `configs/p3_chk06_parent_c128_p512.yaml`, `configs/p3_chk07_parent_c256_p1024.yaml`.
- **Instructions**:
  - **Chunker**: `ParentChildChunker(parent_size, child_size, child_overlap, tokenizer_path).chunk(document) -> (parents, children)`. Parents: non-overlapping windows of `parent_size` tokens (overlap 0, so no parent contents are duplicated). Children: windows of `child_size` with `child_overlap = child_size/8` **inside each parent**, never crossing a parent boundary. Each child has `parent_id` = its parent's chunk id. Children go to `chunks.parquet` (these are what you embed and BM25-index); parents go to `parents.parquet`; the `ChunkStore` serves both by id. (Plain `Chunker.chunk -> list[Chunk]` can return children, with parents written as a side artefact; choose the cleanest design and defend it.)
  - **Retriever**: `ParentChildRetriever(inner: Retriever, store, oversample=4)`. `retrieve(query, k)`: ask `inner` for `k * oversample` children; map each child to its parent; keep the **maximum child score per parent** (decision: max, not sum, because sum favours parents that simply contain many children); sort; return the top `k` parents as `ScoredChunk(chunk=parent, score=max_child_score, retriever="parent_child")`. Also record which child matched (in a `debug` field if your `ScoredChunk` has one, otherwise skip).
  - Because parents are returned, the harness, the matcher and the generator work unchanged. Parent windows must satisfy the context budget: 5 parents of 512 = 2,560 tokens (CHK06, fine); 3 parents of 1024 (CHK07, set `top_n: 3`; record it).
  - Pseudocode for the retriever is the five lines above; write it and the tests yourself. Tests: two children of the same parent produce one parent result; the parent score equals the max child score; fewer than k parents available returns what exists; `k` parents are returned when there are enough; parents are in descending score order; order is deterministic with ties (break by parent id).
  - Compare CHK06 with the 512 baseline at equal budget (5 x 512), and CHK06 against CHK01 (128 flat at equal budget k = 20). CHK07 against the 1024 flat budget run. This isolates "does small-to-big beat flat chunks of the same returned size?".
- **Hints for the tutor**: Ask: "Evidence matching uses the top-k chunks' words. How does returning a parent change recall compared with returning the child, and how do you keep the comparison fair?" Misconception: parent-child gains are "free"; they cost an extra mapping step and (for dense) index more vectors (3-8x as many as parents).
- **Acceptance check**: unit tests pass; `rag index` for CHK06 reports `n_children`, `n_parents` and index time; both runs logged; the two fairness comparisons above exist with verdicts.
- **Common pitfalls**: children overlapping into the neighbouring parent (the child's tokens must lie fully inside); deduplicating parents but forgetting to oversample, so you return fewer than k parents; scoring parents by sum of child scores; BM25 index built on parents while dense is built on children (both must index the same units in a hybrid).

### Step 3.9: RRF and the hybrid retriever (HYB01-HYB03)

- **Goal**: your own RRF function and a `HybridRetriever` that wraps several retrievers.
- **Why**: hybrid search is the most common production upgrade; writing the fusion yourself shows exactly why it helps (and where it cannot).
- **Mode**: YOU WRITE.
- **Files**: `src/rag/retrieval/rrf.py`, `src/rag/retrieval/hybrid.py`, `src/rag/retrieval/factory.py` (extend `build_retriever`), `src/rag/config.py` (`kind: hybrid`, `members`, `k_rrf`, `depth`, `weights`), `tests/test_rrf.py`, `tests/test_hybrid.py`, `configs/p3_hyb01_rrf60.yaml`, `p3_hyb02_rrf_k10.yaml`, `p3_hyb02b_rrf_k100.yaml`, `p3_hyb03_depth20.yaml`, `p3_hyb03b_depth100.yaml`.
- **Instructions**:
  - Signature: `rrf_fuse(rankings: list[list[str]], k_rrf: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]`. Input: one list of chunk ids per retriever, best first. Output: `(id, fused_score)` sorted by score descending. Tie-break: the better (lower) best rank in any list, then id ascending, so the output is deterministic.
  - `HybridRetriever(members: list[Retriever], k_rrf=60, depth=50, weights=None)`. `retrieve(query, k)`: call each member with `k = depth`, fuse, keep the chunk objects (look up by id from whichever member returned it), return top `k` as `ScoredChunk(score=fused, retriever="rrf")`. Forward `prepare` to members.
  - Member order and weights default to equal. Members must index the same chunk units.
  - Required tests: your table from the primer (A, C, B, E, D with the exact scores to 6 decimals); a doc present in only one list; identical lists give the same order; weights of `[1, 0]` reproduce the first list; `k_rrf` large flattens (scores nearly equal); ties are deterministic; empty list is fine; depth larger than the list length.
  - Run HYB01 (dense + BM25, `k_rrf=60`, `depth=50`, on the best chunking from 3.6-3.8), then HYB02 (k_rrf 10 and 100) and HYB03 (depth 20 and 100): one change each from HYB01. Also run `recall@50` for first stages (set `k: 50` in a diagnostic config) and note dense-only recall@50, BM25-only recall@50, hybrid recall@50; this is the reranker's ceiling in 3.11.
  - Per-type analysis (write it): for each answerable type, was the gain on questions where dense failed and BM25 succeeded? Count these "rescued" questions: `rescued = found_by_hybrid and not found_by_dense` at k = 5, and list 5 examples with the evidence quote, to see what BM25 contributes (acronyms, numbers, rare names).
- **Hints for the tutor**: Ask: "Can RRF ever return a document that neither retriever ranked in its top 5?" (Yes, if ranked 6th in both; with depth 50 they all count.) "What happens to fused scores if the dense retriever returns only 10 results?" Misconception: weighting by raw scores would be "more accurate"; it needs score calibration, and ranks are scale-free.
- **Acceptance check**: tests pass (including the hand-calculated table); HYB01-HYB03 runs logged; a table of recall@50 for dense, BM25, hybrid; the "rescued questions" list; a verdict per the decision rules.
- **Common pitfalls**: rank numbering starting at 0 (the formula uses ranks from 1); dividing by `k_rrf - rank`; fusing scores instead of ranks; BM25 and dense built on different chunk sets after you changed the chunker (rebuild both with the same chunk hash); evaluating with `k = 20` per member (depth must be >= final k, and bigger helps); stopwords in BM25 behaving differently from dense on queries like "what is" (not a bug).

### Step 3.10: Off-the-shelf embedders (EMB01, EMB02), needed by Phase 5

- **Goal**: an in-process sentence-transformers embedder, and baseline numbers for `bge-small-en-v1.5` and `bge-base-en-v1.5` on your data.
- **Why**: Phase 5 fine-tunes an embedder and must beat "the off-the-shelf models from Phase 3". Those numbers have to exist now, measured on the same chunks and questions.
- **Mode**: AI MAY WRITE.
- **Files**: `src/rag/embedding/st.py`, `src/rag/config.py` (`EmbedderConfig.kind: "st"`, fields `model`, `query_prefix`, `doc_prefix`, `max_seq_length`), `tests/test_embedding_st.py` (importorskip), `configs/p3_emb01_bge_small.yaml`, `configs/p3_emb02_bge_base.yaml`.
- **Instructions**: `SentenceTransformerEmbedder` implements `embed_documents` / `embed_queries`, uses `get_device()`, `normalize_embeddings=True`, batch size 32, and the model card's query prefix for bge (check: the model card on Hugging Face for the exact instruction string for `BAAI/bge-small-en-v1.5`, and whether documents take no prefix). Report the fraction of chunks truncated by `max_seq_length` (512 wordpiece tokens; your chunker counts nomic tokens, so some 512-token chunks may be cut; record the fraction and, if above 5%, also run the 256-size variant). Use the baseline chunker and dense retrieval only (no hybrid) so the comparison is "embedder only". Run `taskpolicy -b` for the embedding; time it. Log index time and dimension (384 vs 768) and index memory.
- **Hints for the tutor**: Ask: "Why can an embedder be better on a public benchmark and worse on your corpus?" Misconception: a larger embedding dimension always means better retrieval.
- **Acceptance check**: EMB01 and EMB02 logged with tags; a three-row table (nomic, bge-small, bge-base) of P, MRR@10, nDCG@10, dimension, index time; the best off-the-shelf embedder is named in the Handoff.
- **Common pitfalls**: forgetting the query prefix (silently lowers bge scores); mixing nomic prefix logic with bge; running on CPU because `get_device()` was not used; computing embeddings in fp16 without checking they match fp32 approximately.

### Step 3.11: Cross-encoder reranker (RRK01-RRK03)

- **Goal**: a `RerankRetriever` wrapping any retriever, reordering its top 50 with `bge-reranker-base`.
- **Why**: usually the biggest single gain in a RAG pipeline, and the first technique with a real latency cost.
- **Mode**: `RerankRetriever` and its tests YOU WRITE; the `CrossEncoderScorer` wrapper AI MAY WRITE.
- **Files**: `src/rag/retrieval/rerank.py`, `src/rag/retrieval/scorers.py` (scorer protocol + cross-encoder), `src/rag/config.py` (`kind: rerank`, `inner`, `depth`, `scorer: {kind: cross_encoder, model, max_length, batch_size}`), `tests/test_rerank.py`, `configs/p3_rrk01_dense_top50.yaml`, `p3_rrk02_hybrid_top50.yaml`, `p3_rrk03_depth20.yaml`, `p3_rrk03b_depth100.yaml`.
- **Instructions**:
  - Protocol: `Scorer.score(query: str, texts: list[str]) -> list[float]`. `CrossEncoderScorer` uses `sentence_transformers.CrossEncoder("BAAI/bge-reranker-base", max_length=512, device=get_device())` and its `predict(pairs, batch_size=16)`. Check the sentence-transformers docs for the current `CrossEncoder` API and whether the model needs `trust_remote_code` (it should not).
  - **YOU WRITE `RerankRetriever(inner, scorer, depth=50)`**: `retrieve(query, k)`: take `inner.retrieve(query, depth)`; score `(query, chunk.text)` for all; sort by reranker score descending (stable; ties keep the inner order); return top `k` as `ScoredChunk(score=reranker_score, retriever="rerank")`. Must score `chunk.text`, not the contextual prefix. Handles `len(candidates) < depth`, empty candidates, and `k > len(candidates)`.
  - Tests with a `FakeScorer` (scores by a lookup table): reorders; stable ties; truncates to k; depth respected (inner called with `depth`, scorer called with `depth` pairs); never invents a chunk; scorer receives `chunk.text` even if `chunk.context` is set.
  - Model facts to check and write into your notes: parameter count (about 278M for the base model; check the model card), max length 512, and what the raw output is (a logit; apply a sigmoid only if you need 0-1 scores, ranking does not need it).
  - **Truncation check**: the pair (query + 512-token chunk) can exceed 512 tokens of the reranker's tokenizer, so the tail of long chunks is cut. Measure the fraction of pairs truncated (tokenize with the scorer's tokenizer). If above 10%, add a CHK-size variant (256) for the reranker run as an extra comparison and mention it in the report.
  - Runs: RRK01 (dense top 50), RRK02 (hybrid top 50; the main one), RRK03 (depth 20 and 100). Measure latency with `--latency`: the first call includes model loading and MPS warm-up, so discard it. Record rerank ms per query (about linear in depth).
  - Diagnostics (write them): recall@50 of the first stage versus recall@5 after rerank (ceiling); how many questions had evidence at first-stage rank 6-50 that moved into the top 5 ("rescued"), and how many moved from top 5 out ("harmed").
- **Hints for the tutor**: Explain why the reranker's scores are not comparable across queries (and so cannot be used to detect "no answer" without calibration; relevant to refusals later). Ask: "If the first stage has recall@50 of 0.80, what is the best the reranker can reach?"
- **Acceptance check**: tests pass; RRK01-RRK03 logged; table: P, MRR@10, nDCG@10, p50/p95 latency, rerank ms, rescued/harmed counts; verdicts per the decision rules, including the cost gate (3 s p95).
- **Common pitfalls**: running the reranker on CPU because of a device mistake (latency 5-10x higher); including the first-call warm-up in latency; sorting ascending; reranking `k` instead of `depth` candidates; loading the model on every query (create the scorer once); thermal throttling during a long sweep, so latency rises over time (re-run a latency check at the end of the day and note it).

### Step 3.12: Table chunks (TBL01, TBL02)

- **Goal**: index each extracted table as its own chunk.
- **Why**: table/number questions are one of your five types. Plain page text turns tables into a word soup; a markdown table with a caption keeps the row-column structure the embedder and the generator can read.
- **Mode**: extraction AI MAY WRITE; you review output and write the analysis.
- **Files**: `src/rag/chunking/tables.py`, `src/rag/chunking/composite.py`, `src/rag/config.py` (`ChunkerConfig.kind: "composite"`, `parts: [...]`; `tables: {format: markdown|rows, max_size: 512}`), `tests/test_tables_chunker.py`, `configs/p3_tbl01_tables_md.yaml`, `p3_tbl02_tables_rows.yaml`.
- **Instructions (for the AI)**:
  - `TableChunker.chunk(document)` emits one `Chunk(kind="table")` per `Page.tables` entry: text = caption line + markdown table (or `rows` format: each row as `col1: v1 | col2: v2`). `char_start/char_end` are not meaningful for tables: use `-1` and make sure nothing indexes by them for `kind == "table"` (add a test). `page_start = page_end` = the table's page; `section` = the page's section; `n_tokens` counted by the tokenizer.
  - Tables over `max_size` tokens split into row groups, repeating the header and caption in each group (this is TBL02's difference: with `rows` format the header is already in every row).
  - `CompositeChunker([base_chunker, TableChunker])` concatenates results; text chunks stay as they are (additive; the garbled table text also stays in the text chunks. Removing it needs bounding boxes mapped to character offsets and is out of scope; note it as a limitation).
  - Chunk ids for tables: SHA-256 over paper id, page, table index and the chunk-config hash.
  - BM25 tokenizer: `|` and `---` vanish (it keeps letters and digits), so that is fine.
- **Instructions (you)**: run TBL01 (parent: your current best first-stage config) and TBL02. Apply decision rule 5 (targeted technique). Look at the table-type questions by hand: for each, was the evidence found before and after, and was it found in a table chunk or a text chunk? Write 5 examples. Note that the table questions' evidence quotes come from page text (garbled), and match tables by word coverage, so recall for table chunks is measured by word overlap, not by structure; mention this caveat in the report.
- **Hints for the tutor**: Ask: "Why can the metrics prefer a table chunk even if the generator cannot read it?" (Metrics only check evidence words are present. The judged run is the real test; make TBL01 a finalist if it passes rule 5.)
- **Acceptance check**: unit tests pass; counts of table chunks per paper printed; TBL01/TBL02 logged; the targeted-technique verdict stated; 5 examples written.
- **Common pitfalls**: tables dominating results for non-table questions (check that overall P did not fall); tables with thousands of tokens (split them); duplicate chunk ids across tables on one page; markdown containing very long header cells that inflate token counts.

### Step 3.13: Contextual retrieval: prompt, input builder, pilot (design and cost estimate)

- **Goal**: write the prompt and the function that assembles each chunk's model input; pilot it on 40 chunks; measure speeds and compute the hours estimate before committing a night to it.
- **Why**: this is the most expensive technique in the phase. A bad prompt or a wrong cost estimate wastes days of machine time.
- **Mode**: YOU WRITE (prompt, input builder, validation).
- **Files**: `prompts/contextual_v1.txt`, `src/rag/chunking/contextual.py`, `tests/test_contextual.py`, `notes/phase3-contextual-pilot.md`.
- **Instructions**:
  1. **Model.** Use the 8-9B candidate you used for question generation (`qgen_model` in `configs/eval.yaml`) or the judge, whichever you pulled; no Qwen thinking issues if it is non-Qwen; if it is Qwen, keep thinking off and strip it (the shared `LLMClient` already does). Temperature 0, seed 0, `max_tokens = 100`.
  2. **The input builder (YOU WRITE).** `build_context_input(document, chunk, window_tokens=500) -> dict` returns the slots for the prompt:
     - `title` and `abstract` of the paper (about 250-300 tokens; `Paper.abstract`);
     - `section` of the chunk (the heading path);
     - `before`: up to `window_tokens` tokens of text immediately preceding the chunk in the document (cut at a sentence boundary if easy);
     - `after`: the same after the chunk;
     - `chunk`: `chunk.text`.
     The total prompt must stay under about 2,300 tokens including the instruction (check with the tokenizer; assert < 3,500 so you never approach the 8,192 context limit). Why not the whole paper? A paper is 15,000-60,000 tokens, which exceeds the 8,192 context window set for the whole project, and prefilling it for every chunk would multiply the cost 10x. Anthropic used whole documents with caching; you cannot, so you use a bounded window. Say this in the report.
  3. **The prompt (`prompts/contextual_v1.txt`, YOU WRITE).** Requirements, not wording: it tells the model it is helping a search engine; it provides the labelled slots above; it asks for one or two sentences (at most 60 words) that state the paper's topic, the section's role and what the chunk is about, naming the specific method, dataset or metric the chunk refers to when the chunk uses pronouns or "the baseline"; it forbids repeating the chunk text, forbids preamble ("This chunk..."), forbids new facts that are not in the provided text, and says "answer with the context only". Anthropic's published prompt (in their "Contextual Retrieval" post) is a good reference for the shape; write your own, do not paste theirs. Never edit a prompt version after a full run: make `contextual_v2.txt`.
  4. **Validation function (YOU WRITE)** `validate_context(text, chunk) -> str | None`: strip whitespace and any reasoning text; reject empty, over 80 words, or where more than 50% of the context's words are copied from the chunk (it lazily repeated the chunk); return `None` if rejected (the job retries once with temperature 0.3, then stores an empty context and flags it).
  5. **Pilot.** Pick 40 chunks at random across papers (seed 0). Run the prompt, read all 40 outputs with the chunk beside them, and score each: useful / generic / wrong. Iterate the prompt at most 3 times (v1, v2, v3). Do not tune on evaluation scores: you judge by reading only. Record pass counts in `notes/phase3-contextual-pilot.md`.
  6. **Measure speeds.** Run `ollama run <model> --verbose` (or read `prompt_eval_count`, `prompt_eval_duration`, `eval_count` and `eval_duration` from the API response) on 10 of the pilot inputs; compute prefill tokens/s and decode tokens/s as averages.
  7. **Estimate** with the primer's formula and your own numbers:
     ```text
     hours = N_chunks x (prompt_tokens / prefill_tps + out_tokens / decode_tps) x 1.3 / 3600
     ```
     Fill the table below in your notes for your actual `N_chunks` (from Phase 1 build info; recompute for any chunker you plan to contextualise: contexts are generated for the baseline chunker's chunks, or for the best chunker from 3.6-3.8):

     | Scenario | prompt tokens | prefill tok/s | decode tok/s | N_chunks | Hours |
     |---|---|---|---|---|---|
     | measured, 8-9B | ~2,000 | (yours) | (yours) | (yours) | (yours) |
     | window 250 (smaller input) | ~1,300 | (yours) | (yours) | | |
     | 4B model (CTX04) | ~2,000 | (yours) | (yours) | | |

     **Decision rule for the budget**: if the 8-9B estimate is at most about 25 h (3 nights), run it locally. If it is larger, choose one: (a) shrink the window to 250 tokens; (b) use the 4B for the contexts and call it CTX04's main variant; (c) run the 8-9B on Kaggle (a T4 has 16 GB, enough for a 4-bit 8B model; check Kaggle's current weekly GPU quota and session limit; export your chunks and the documents to a private Kaggle dataset; the papers are public arXiv text, so no privacy problem; the batch job's resumable JSONL works the same way, but sessions are limited to hours, so expect several sessions). Write the decision and the numbers in the report.
     - Local prefix reuse note: llama.cpp can reuse the KV cache for a shared prompt prefix. If you sort the job by paper and put the paper-level slots (title, abstract) first, part of the prefill may be reused automatically in Ollama. Do not assume it; measure both orders on the pilot and report the real speed. The estimate above (no caching) is the conservative number.
- **Hints for the tutor**: Make the learner compute the estimate by hand before accepting a number. Ask: "Why does prefill, not decoding, dominate the cost here?" (about 2,000 tokens in versus about 50 out, and prefill is about 10x faster per token but 40x more tokens). Misconception: "a bigger window gives better context". It also dilutes the instruction and costs hours.
- **Acceptance check**: tests pass (slots filled; prompt under the token cap; validation cases: copy detected, overlong rejected, empty rejected); the pilot note has 40 scored outputs and a final prompt version; the estimate table is filled with measured speeds; a decision (local / smaller / Kaggle) is written.
- **Common pitfalls**: counting prompt tokens with the wrong tokenizer (the context model's tokens differ from nomic's; use an approximation such as characters / 4 for the budget guard, or Ollama's returned `prompt_eval_count`); estimating with decode speed only; the Mac throttling after 30 minutes of sustained load (measure speeds again after 20 minutes of the pilot loop and use the lower number).

### Step 3.14: Contextual retrieval: the overnight batch job and evaluation (CTX01-CTX04)

- **Goal**: generate and cache a context for every chunk; build indexes with contexts for BM25, for dense, and for both; evaluate.
- **Why**: it tests whether context rescues chunks that lose their meaning out of context, and answers "is it worth the hours?".
- **Mode**: YOU WRITE (the job and the chunker wrapper).
- **Files**: `src/rag/chunking/context_job.py`, `src/rag/chunking/contextual.py` (add `ContextualChunker`), `src/rag/config.py` (`ChunkerConfig.contextual: {model, prompt, window_tokens, apply_to: [dense, bm25]}`), `src/rag/cli.py` (`rag context-job CONFIG`), `Makefile` (`context-job`), `tests/test_context_job.py`, `configs/p3_ctx01_bm25_only.yaml`, `p3_ctx02_dense_only.yaml`, `p3_ctx03_both.yaml`, `p3_ctx04_both_4b.yaml`.
- **Instructions**:
  - **Job (YOU WRITE)**: `run_context_job(config)` loads the base chunks (the baseline chunker's `chunks.parquet`), then `run_batch(items, key_fn, work_fn, out_path)` from Phase 0. Item key: `sha256(chunk_id + model + prompt_version + str(window_tokens))`. `work_fn`: build the input, call `LLMClient.chat`, validate, return `{"chunk_id": ..., "context": ..., "prompt_tokens": ..., "completion_tokens": ..., "latency_ms": ...}`. Output path: `data/processed/<chunk-hash>/contexts-<model>-<prompt>.jsonl` (cache is keyed by the **base** chunk id, so every contextual config reuses it). Sort items by paper id (prefix-reuse chance). One request at a time.
  - Add progress: every 50 items print done/total, mean seconds per chunk, ETA, and the current `pmset -g therm` line if you wish.
  - **ContextualChunker wrapper**: loads the base chunks and the contexts file, and sets `chunk.context`; chunks without a context (flagged failures) keep an empty context. `index_context` controls where it is used: CTX01 = bm25 only, CTX02 = dense only, CTX03 = both. Index directories include the context cache id so variants do not collide (add `contextual.id` into the chunk-config hash).
  - **Test (YOU WRITE)**: resume after a simulated crash (truncate the last line; the job continues and does not redo finished keys; use `FakeLLM`); changing the prompt version changes the keys; `apply_to` only changes the intended index; a chunk with empty context is indexed as plain text.
  - **Run**: `make context-job CONFIG=configs/p3_ctx03_both.yaml` wrapped in `caffeinate -i`; on power, lid open, one night at a time. Stop Ollama jobs of any other kind. If the Mac gets very hot, pause between nights. When done: print the number of flagged (empty) contexts; if more than 2%, investigate before evaluating.
  - **Evaluate in this order** (cheapest first): CTX01 (BM25 only: no re-embedding), then CTX02 and CTX03 (each needs a re-embedding of context + text: about `T_idx`). Compare each against BASE-D / BASE-B and CTX03 against CHK05 (the heading-prefix baseline). Then CTX03 inside a hybrid (and with the reranker) as one combined config, because that is how it would be used: `p3_ctx05_both_hybrid_rerank.yaml`; compare against HYB01 + RRK02 (the same stack without contexts) to see whether the gain survives when hybrid and rerank are already present. This interaction is the key result.
  - Compute actual hours from the job's own log (sum of `latency_ms`, plus idle gaps) and compare with your 3.13 estimate; write the error in percent.
  - CTX04 (optional): re-run the job with the 4B (`context-job` with a different model name); compare CTX04 against CTX03.
- **Hints for the tutor**: Ask: "Why would BM25-only contexts help find a chunk about 'the baseline' when the context names the baseline?" "Why is a gain over BASE-D not enough to justify contexts?" (The heading-prefix CHK05 gets part of the gain for free.) Misconception: contexts make the generator's answer better; the generator never sees them in this design (a variant you may test later).
- **Acceptance check**: all contexts present (`wc -l` equals `N_chunks`, flagged less than 2%); tests pass; CTX01-CTX03 and CTX05 logged; actual hours versus estimate in the notes; verdicts per the rules, with the offline cost stated (hours).
- **Common pitfalls**: the Mac sleeping (use `caffeinate -i`); editing the prompt mid-run (keys include the version, so you would mix versions: make a new version instead); evaluating contexts against questions generated from those same passages (questions come from raw page text, independent of chunks, which is why this is fair); re-running Ollama embedding while the 8-9B job is running (model swap thrash).

### Step 3.15: Late interaction (LI01, LI02)

- **Goal**: first implement MaxSim yourself over ColBERT token vectors (rerank the top 50), then compare against a real late-interaction index through PyLate.
- **Why**: "build it yourself first". MaxSim is five lines; the interesting part is storage and the effect on retrieval.
- **Mode**: MaxSim and `LateInteractionReranker` YOU WRITE; model glue and PyLate retriever AI MAY WRITE.
- **Files**: `src/rag/retrieval/maxsim.py`, `src/rag/embedding/colbert.py`, `src/rag/retrieval/pylate_retriever.py`, `src/rag/config.py` (`kind: maxsim_rerank | pylate`), `tests/test_maxsim.py`, `configs/p3_li01_maxsim_rerank.yaml`, `p3_li02_pylate_index.yaml`.
- **Instructions**:
  1. **Which library works today** (checked 2026-11-26): PyLate is on PyPI at version 1.6.0 (released 2026-06-11), requires Python 3.10 or newer, builds on sentence-transformers, and offers PLAID (via FastPLAID), WARP and other indexes. Its PyPI page does not mention macOS/MPS, so you must verify it yourself: `uv sync --extra ml --extra colbert`, then encode 10 texts on `get_device()`. Check: whether FastPLAID has a prebuilt wheel for macOS arm64 on Python 3.12 and runs on CPU (see the PyLate and FastPLAID READMEs); if the PLAID index cannot build on your Mac, use another index type PyLate documents (check the README for a CPU-friendly one such as Voyager) or stay with LI01 (rerank only), which needs no index. RAGatouille is older and built on the original ColBERT codebase; check: its PyPI/GitHub page for a recent release and for Python 3.12 and recent PyTorch support before trying (`uv pip install ragatouille --dry-run` in a scratch environment). Prefer PyLate; use RAGatouille only if PyLate fails, and record which you used and why. Whatever you find, write it in the report as a dated fact.
  2. **Model**: a ColBERT checkpoint from Hugging Face (check: PyLate's README for current recommended models, for example a GTE-ModernColBERT or `colbert-ir/colbertv2.0` checkpoint, and their max length and licence). Record parameter count and dimension (usually 128 per token).
  3. **`ColBERTEncoder` (AI)**: wraps `pylate.models.ColBERT`: `encode_queries(texts) -> list[np.ndarray[n_q_tokens, 128]]`, `encode_documents(texts) -> list[np.ndarray[n_d_tokens, 128]]` (check the PyLate API for the `is_query` argument and the output type). Vectors L2-normalised per token.
  4. **YOU WRITE `maxsim_score(q: np.ndarray, d: np.ndarray) -> float`**: `(q @ d.T).max(axis=1).sum()`. Tests: your worked example from the primer returns 1.7; a doc identical to the query beats a shuffled one; empty document returns 0 (decide and document); the function is not symmetric.
  5. **YOU WRITE `LateInteractionReranker(inner, encoder, depth=50)`**: for each of the top 50 candidates, get document token vectors (encode on the fly and cache them per chunk id in an LRU or on disk under `data/processed/<chunk-hash>/colbert-<model>/doc_tokens.npy`+offsets), score by MaxSim, sort. Because encoding 4k-20k chunks once is cheap (tens of minutes on MPS; measure), precompute all chunk token vectors in a build step and memory-map them (fp16). Report storage in GB. LI01 = this reranker over the best first stage (hybrid). Compare against RRK02 (cross-encoder): quality, latency, and storage.
  6. **LI02 (AI MAY WRITE the retriever)**: `PyLateRetriever` builds a PyLate index over the chunks and searches it directly (replaces the dense first stage). Compare against BASE-D (dense) and, in hybrid with BM25, against HYB01 (does fusing ColBERT with BM25 add anything?). Report index build time and disk.
  7. Check the "ColBERT for 512-token chunks" assumption: ColBERT document length defaults may be 180-300 tokens; set the document length to match your chunk size (check the model/PyLate parameter name) or long chunks are truncated, which unfairly hurts it. Report the fraction truncated.
- **Hints for the tutor**: Ask: "What does MaxSim ignore that a cross-encoder uses?" (Interaction between query tokens, since each query token picks its match independently.) "Why does the reranker use fewer GPU-seconds than the cross-encoder at the same depth?" (Document token vectors are precomputed; only the query is encoded.)
- **Acceptance check**: MaxSim tests pass; LI01 logged with latency and storage; either LI02 logged or a dated note explaining which library failed and how; verdicts per the rules; a table comparing cross-encoder reranking and MaxSim reranking on quality, p95 latency and storage.
- **Common pitfalls**: forgetting to normalise token vectors (scores then depend on norms); padding tokens or the `[MASK]` expansion tokens ColBERT adds to queries counted incorrectly (use the library's query encoding; do not strip them); comparing a 128-token-truncated ColBERT against 512-token dense; holding all token vectors in RAM in fp32 (use fp16 memmap); version conflicts between PyLate and your torch (use a separate `uv` environment or `uv run --with pylate` if the extra conflicts).

### Step 3.16: Query-side transforms (QRY01-QRY03b)

- **Goal**: three wrapper retrievers that transform the query with the 4B model before retrieval: rewrite, multi-query, HyDE.
- **Why**: shows how far a small model's pre-retrieval work can go, and what it costs in latency.
- **Mode**: YOU WRITE (prompts, wrappers, caching, tests).
- **Files**: `src/rag/retrieval/query_transform.py`, `src/rag/retrieval/llm_cache.py` (thin wrapper over `run_batch`), `prompts/rewrite_v1.txt`, `prompts/multiquery_v1.txt`, `prompts/hyde_v1.txt`, `src/rag/config.py` (`kind: rewrite | multi_query | hyde`, fields `model`, `prompt`, `n`, `mode`), `tests/test_query_transform.py`, `configs/p3_qry01_rewrite.yaml`, `p3_qry02_multiquery3.yaml`, `p3_qry03_hyde_replace.yaml`, `p3_qry03b_hyde_concat.yaml`.
- **Instructions**:
  - **Shared mechanics**: each transformer calls the 4B (`qwen3.5-4b`, thinking off, temperature 0, seed 0, `max_tokens` 80 for rewrite/multi-query, 200 for HyDE). Outputs are cached in `data/processed/qt-cache/<kind>-<model>-<prompt>.jsonl` keyed by `sha256(query + model + prompt_version)` using `run_batch`. `prepare(queries)` fills the cache for all queries in one pass (one model loaded the whole time), so the later retrieval loop does no LLM calls and Ollama never swaps models between the 4B and the embedder (design decision 5). `retrieve(query, k)` reads the cache; on a miss it calls the model live (the production path) and logs the latency. Retrieval-only runs of these configs record both `llm_ms` and `retrieval_ms` in `--latency`.
  - **`RewriteRetriever(inner)`**: prompt asks for one standalone, keyword-rich search query for a research-paper search engine, naming methods and datasets, no explanation. `inner.retrieve(rewritten, k)`.
  - **`MultiQueryRetriever(inner, n=3)`**: prompt asks for N differently worded versions of the question (one per line, no numbering); parse defensively (strip bullets, drop empty or duplicate lines, cap at N); retrieve with the original plus the N rewrites; fuse the N+1 rankings with your `rrf_fuse`; return the top k. If parsing yields fewer lines, use what you have.
  - **`HyDERetriever(inner, mode)`**: prompt asks for a short passage (about 100 words) written like an excerpt of a research paper that answers the question; it should state specific-sounding but plausible details, which the paper's authors would write. `mode: replace` makes the dense member embed the passage with `embed_documents` (the document prefix, because the passage plays the role of a document) in place of the query. `mode: concat` embeds `question + "\n" + passage`. Plumbing: the dense retriever needs to accept an alternative query vector. Design this cleanly (for example, give `DenseRetriever` a method `retrieve_by_text(text, k, as_document=False)`), and decide how the BM25 member in a hybrid behaves: keep the original question (state your choice in the config comments and test both if cheap).
  - **Tests (with `FakeLLM`)**: rewrite is cached (second call makes no LLM call); multi-query parses messy output (bullets, blank lines, duplicates) and returns RRF-fused unique chunks; `prepare` makes zero LLM calls during `retrieve`; HyDE uses the document prefix (assert with `FakeEmbedder` call log); cache key changes with prompt version.
  - **Hypotheses (write before running)**: for each of QRY01-QRY03b, write which question types you expect to move and why. For recent papers that the 4B has not seen, I would expect multi-query to help multi-hop/comparison slightly and HyDE to be neutral or negative; test your own reasoning.
  - **Run** each on top of your current best stack (hybrid + rerank if adopted): this is the realistic setting. Also run QRY02 on the plain dense baseline to see whether the technique's gain depends on the base. Compare with the best stack as parent.
  - **Analysis (YOU WRITE)**: per-question win/loss count against the parent (how many questions improved, got worse, unchanged), and 5 examples of the worst rewrites and HyDE passages to see failure modes (hallucinated method names are the typical one).
- **Hints for the tutor**: Ask: "Why does HyDE embed the passage with the document prefix?" "A rewrite that drops a rare token (a model name) hurts BM25 badly. Why?" Misconception: LLM query rewriting is always an improvement; with a 4B model on questions that already name the method, it often adds noise.
- **Acceptance check**: tests pass; `prepare` demonstrated (check `ollama ps` shows only the 4B model during the LLM pass and only the embedder during retrieval); QRY01-QRY03b logged with latency broken into `llm_ms` and `retrieval_ms`; hypotheses written before the results; win/loss counts and examples in notes; verdicts including the cost gate (these will likely break the 3 s budget; if so they are "optional" at best).
- **Common pitfalls**: calling the LLM inside the retrieval loop with `OLLAMA_MAX_LOADED_MODELS=1` (reload thrash makes latency and run time explode); Qwen thinking left on (the shared client turns it off; assert no `<think>` in cache lines); caching outputs without the prompt version in the key; the original query not included in multi-query fusion (anchoring on the original is usually safer); evaluating transforms with `temperature > 0` (non-reproducible).

### Step 3.17: Build the stack, ablate it, and code the decision rules

- **Goal**: assemble the final stack greedily, ablate each component, and implement the decision rules and the results table as tested code.
- **Why**: techniques interact (a reranker may make contextual retrieval redundant). The one-change-at-a-time results tell you what each does alone; the stack and ablations tell you what is worth keeping together.
- **Mode**: YOU WRITE.
- **Files**: `src/rag/eval/decision.py`, `src/rag/eval/phase3_report.py`, `tests/test_decision.py`, `tests/test_phase3_report.py`, `configs/p3_stk_*.yaml`, `configs/p3_abl_*.yaml`, `configs/p3_fin_quality.yaml`, `configs/p3_fin_cheap.yaml`, `Makefile` (`phase3-table`).
- **Instructions**:
  1. **`decide(diff_overall, diff_by_type, latency_p95_ms, rule_set) -> Verdict`** implementing decision rules 1-5 and 7 as pure functions. `Verdict` has `label` (adopt / adopt_optional / reject / inconclusive), and `reasons: list[str]`. Inputs come from `paired_bootstrap` outputs. Tests (YOU WRITE): a case for each rule, including the boundary (+0.02 exactly, a 2-of-4 sign pattern fails, cost gate flips adopt to adopt_optional, targeted rule on tables).
  2. **`phase3_report.py`**: reads rankings and run records for all runs with a `phase3_id` tag (from MLflow `rag-retrieval` and `rag-eval`), and produces: (a) a table per technique with columns: ID, P with CI overall, P per answerable type, MRR@10, nDCG@10, recall@20, p50/p95 latency, `llm_ms`, index time, disk, verdict versus parent; (b) a CSV `reports/phase3-results.csv`; (c) a markdown version pasted into the report; (d) the count of comparisons. Reuse `stats.bootstrap_ci` and `paired_bootstrap`; do not re-implement them.
  3. **Greedy stack** (each step compares with the previous stack and with BASE-D): start from the best chunking; add hybrid if adopted; add the best embedder (only if EMB wins and was adopted: compare in the stack context); add reranker; add contextual (the interaction run from 3.14); add tables; add late interaction (as a replacement for the reranker or in addition: try both); add one query transform (only the best one, if any). Cheaper techniques are added first. Each addition is an `STK` config with the previous stack as its parent. Stop adding when the next addition is rejected or fails the cost gate; record each rejected addition.
  4. **Ablations**: from the final stack, remove one component at a time (`ABL` configs). If removing a component does not change P (interval includes 0, and the point estimate is within 0.01), the component is redundant: simplify the default and note it.
  5. **Re-check the chunk size** in the final stack (one extra run: the second-best size and the winner), since chunk size interacts with the reranker and the contextual prefix. This is the one place you break strict one-change independence; state it.
  6. **Optional sealed check** (if time permits, 3 h, hand-written): after the stack is frozen, write 30 new questions (6 per type, evidence quotes included, **evidence from evaluation papers only**, per `eval/splits.json`) into `eval/sealed.jsonl` that were never used for screening; run the baseline and the final stack on them once. It tells you whether your selection overfit the main test set. Do not use it for any further decision.
  7. **Finalists** (at most 3): `p3_fin_quality.yaml` (best quality regardless of cost), `p3_fin_cheap.yaml` (best stack within the 3 s budget and without overnight pre-computation if possible), and the current default. These get judged runs in 3.18.
- **Hints for the tutor**: Ask: "Why add cheap techniques first?" (If a cheap technique already captures most of the gain, the expensive one may not pass rule 1; ordering by cost reveals marginal gains.) "Greedy forward selection can miss a pair that only works together. What would you do about it?" (Try the most plausible pair explicitly; ablations also show it.)
- **Acceptance check**: `uv run pytest tests/test_decision.py tests/test_phase3_report.py` passes; `make phase3-table` prints the full table and writes the CSV; `STK` and `ABL` runs exist; the final stack and finalists are named; comparison count known.
- **Common pitfalls**: comparing a stack to the baseline but forgetting to compare it to the previous stack (you lose the marginal gain); picking the stack by per-type numbers; changing the decision rules after seeing results (do not); leaving `k`/`top_n` mismatched between stack members (log `context_tokens` for each).

### Step 3.18: Judged finalist runs

- **Goal**: confirm the stack on answer quality with `rag eval run`.
- **Why**: retrieval metrics only prove the evidence is in the top k; answers prove the model uses it.
- **Mode**: commands (AI may help with the Makefile).
- **Files**: `configs/p3_fin_*.yaml`, `runs/<hash>/`, MLflow.
- **Instructions**:
  1. For each finalist: `caffeinate -i uv run rag eval run configs/p3_fin_quality.yaml --id FIN01` (adds the tags). The baselines already have judged runs; do not rerun them. Each run takes about `H_run` (the generator and judge alternate; thermal margin applies).
  2. Contextual indexes use the contexts for indexing only; the generator sees `chunk.text`. Confirm with a unit test or by printing a prompt.
  3. `rag eval compare configs/baseline_dense.yaml configs/p3_fin_quality.yaml` and cheap-vs-baseline, quality-vs-cheap. Apply decision rule 9. Note which answer criteria are validated (kappa >= 0.6) and use only those for the decision.
  4. For the unanswerable type, check refusal accuracy: better retrieval can make the model less likely to refuse (it finds plausible but wrong chunks). Report it either way.
  5. Record latency end-to-end for `rag ask` (retrieval + generation) for each finalist with 10 hand-picked questions.
- **Hints for the tutor**: Ask: "If recall@5 rose 8 points but correctness rose 1 point (interval includes 0), what are three possible explanations?" (Evidence is found but the 4B does not use it; the judge is noisy; the remaining failures are generation failures, which Phase 6 targets.)
- **Acceptance check**: judged runs logged for finalists; comparisons printed; the final default config `configs/phase3_best.yaml` written (a copy of the winning finalist) and its numbers in the report.
- **Common pitfalls**: running a judged run while an overnight contextual job is still active; changing the judge model between runs (compare only runs with the same judge and prompt versions); treating a not-validated criterion as evidence.

### Step 3.19: Latency and index-time tables, write-up, and doc updates

- **Goal**: finish `reports/phase3.md`, update planning documents with what you learned.
- **Why**: Rule 3 (write it down), and later phases depend on your decisions.
- **Mode**: YOU WRITE the report; AI MAY WRITE document edits.
- **Files**: `reports/phase3.md`, `reports/phase3-results.csv`, `ROADMAP.md`, `docs/designs/local-rag-system.md`, `notes/progress.md`.
- **Instructions**:
  1. Complete the report from the template at the end of this guide. Every number must trace to an MLflow run name. Keep all negative results.
  2. Re-check latency for the final stack at the end of a long day to see thermal effects (note p95 before and after).
  3. Update documents: ROADMAP Phase 3 gets one line with the final result; the design doc's "How later phases fit" row for Phase 3 states which techniques were adopted; if the config schema or interfaces changed (nested retrievers, `Chunk.context`, `Preparable`), say so in the design doc. List anything the design said that turned out wrong.
  4. Explain the phase out loud in 2 minutes (the weekly habit); record it as bullet points in `notes/`.
- **Acceptance check**: `reports/phase3.md` has no blank placeholders; every table row has an MLflow run name; `git diff` shows doc updates; the quiz is done.
- **Common pitfalls**: reporting only the winners; mixing batched and unbatched latencies; forgetting to include the hours of the overnight job in the "cost" column.

--------------------------------------------------------------------------------

## Experiments to run and record

Every row follows the rules: parent config named, one change, same test-set version (assert it), same `k`, MLflow experiment `rag-retrieval` (screens) or `rag-eval` (finalists), run name `<ID>-<config-hash>`, tags `phase3_id`, `parent`, `family`, `stage`, `hypothesis`. Log: P with CI overall and per type, MRR@10, nDCG@10, recall@20, `context_tokens`, `latency_ms_p50/p95`, `llm_ms`, `index_build_s`, disk bytes, and the verdict from `decision.py`.

| Family | IDs | Fixed | Metric (primary) | Decision |
|---|---|---|---|---|
| Index | IDX01-IDX02 | everything except the index | metrics identical; overlap@20 | parity test pass; not a quality experiment |
| Chunking | CHK01-CHK07 | dense, nomic, k, top_n adjusted for equal budget | P at equal budget | rule 8 (family winner), rules 1-2 |
| Hybrid | HYB01-HYB03 | best chunking | P | rules 1-4 |
| Embedder | EMB01-EMB02 | chunker, dense only | P | record only; feeds Phase 5; adopt only in stack if rule 1 |
| Rerank | RRK01-RRK03 | first stage | P, MRR@10 | rules 1-4 |
| Tables | TBL01-TBL02 | stack | P on `table` type; overall P | rule 5 |
| Contextual | CTX01-CTX05 | chunker, embedder | P | rules 1-4; offline hours reported; must beat CHK05 to justify the 8-9B |
| Late interaction | LI01-LI02 | first stage | P | rules 1-4; compare with RRK02 |
| Query | QRY01-QRY03b | stack | P | rules 1-4 (cost gate likely binding) |
| Stack | STK, ABL | previous stack | P | greedy; ablate; redundant components removed |
| Finalists | FIN | - | correctness, faithfulness (validated only), citation, refusal | rule 9 |

Hours of machine time to plan for (fill in with your own measured `T_idx`, `Q`, `H_run`): about 8 re-indexes (CHK01-07, TBL, EMB: `8 x T_idx`), about 40 retrieval-only runs (`40 x Q`), the contextual job (3.13 estimate), 2 re-embeddings for CTX02-03 (`2 x T_idx`), ColBERT encoding (tens of minutes), query-transform LLM batches (200 questions x 3 calls x about 5 s = about 1 h each), and 2-3 judged runs (`3 x H_run`).

--------------------------------------------------------------------------------

## Checkpoint quiz

Ask these one at a time. Answers are at the end of the guide.

1. In RRF with `k_rrf = 60`, compute the score of a document ranked 3rd in list one and absent from list two, and of a document ranked 10th in both lists. Which scores higher?
2. Why does RRF use ranks instead of normalised scores? Name one situation where ranks lose information.
3. Chunk size 1024 beats 256 on recall@5. Give two reasons this might not mean 1024 is a better chunk size.
4. In parent-child retrieval, two children of the same parent are retrieved with scores 0.71 and 0.64. What is the parent's score in your implementation, and why that rule?
5. A cross-encoder reranker over the top 50 of a retriever with recall@50 = 0.78 can reach at most what recall@5? What does that tell you about improving the first stage?
6. Why does the reranker run on `chunk.text` rather than `chunk.indexed_text()`?
7. Your contextual job has 6,000 chunks, 2,000 prompt tokens each, 200 tokens/s prefill, 50 output tokens at 20 tokens/s. Estimate hours with a 1.3 thermal factor. What single change cuts it the most?
8. Why can't you give the model the whole paper for each chunk, as Anthropic's technique describes?
9. You see a +0.015 recall@5 gain with an interval of [+0.002, +0.028]. Under your rules, adopt or not? Why?
10. You test 8 chunk sizes and the best one beats the baseline with p = 0.03. What is the winner's curse and what in your protocol limits it?
11. Compute MaxSim for query vectors [[1,0],[0,1]] and document vectors [[0.6,0.8],[0.8,0.6]].
12. Why does `OLLAMA_MAX_LOADED_MODELS=1` make a naive HyDE retriever slow, and what does `prepare` fix?
13. Your Qdrant exact-mode run matches NumPy but the HNSW run has overlap@20 of 0.96 and identical metrics. Is that a contradiction?
14. A table-chunk experiment improves table-type recall@5 by +0.12 (interval [+0.02, +0.22]) and overall by +0.01 [-0.01, +0.03]. What does decision rule 5 say?
15. Reranking improves retrieval metrics but the judged correctness shows no clear difference. Give two causes and one test for each.

--------------------------------------------------------------------------------

## Reading list

| Source | What to look for | Supports |
|---|---|---|
| Karpukhin et al., "Dense Passage Retrieval for Open-Domain QA" (2020) | Why dense beats BM25 on natural-language questions but not always on rare entities; the in-batch negatives idea you build in Phase 5 | 3.9, 3.10 |
| Cormack, Clarke, Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods" (SIGIR 2009) | Where `k = 60` comes from; the comparison with score-based fusion | 3.9 |
| Khattab and Zaharia, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT" (2020) | MaxSim definition, storage cost, why late interaction is cheaper than a cross-encoder | 3.15 |
| Santhanam et al., "ColBERTv2" (2021) and "PLAID" (2022) | Residual compression and centroid pruning: how the index shrinks token vectors | 3.15 |
| PyLate documentation and paper (check: the repository README for the paper link) | The index types and how to encode queries and documents | 3.15 |
| Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE, 2022) | The claim that a hallucinated passage still lands near real ones; conditions where it fails | 3.16 |
| Anthropic, "Introducing Contextual Retrieval" (2024 engineering post) | The prompt shape; the reported failure-rate reductions with BM25 + embeddings + reranking; the role of prompt caching in their cost estimate | 3.13, 3.14 |
| Xiao et al., "C-Pack: Packed Resources For General Chinese Embeddings" (BGE, 2023) | How the bge embedders and rerankers were trained; the query instruction | 3.10, 3.11 |
| Nogueira and Cho, "Passage Re-ranking with BERT" (2019) | The original cross-encoder reranking pattern | 3.11 |
| Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016) | The layered graph; the `M` and `ef` parameters you saw in Qdrant | 3.4 |
| Thakur et al., "BEIR" (2021) | Why BM25 is a hard baseline and when hybrid helps | 3.9 |
| Ma et al., "Query Rewriting for Retrieval-Augmented LLMs" (2023) | Rewrite-retrieve-read; when rewriting fails | 3.16 |
| Qdrant documentation: search, exact search, HNSW configuration | `exact` parameter, `hnsw_config`, payloads (check: current docs) | 3.4 |
| Efron and Tibshirani, "An Introduction to the Bootstrap", chapters on paired and percentile intervals | Why your CI method works | 3.17 |

--------------------------------------------------------------------------------

## Interview prep

1. **Walk me through how you decided whether hybrid search was worth it.**
   - Parent config, one change, hypothesis written first, paired bootstrap on P (recall@5) with CI.
   - Cite your numbers: "BM25 + dense via RRF moved recall@5 from X to Y (CI ...); it rescued N questions with rare tokens."
   - Cost: BM25 adds about Z ms; decision rule outcome.
2. **Explain RRF and why you wrote it yourself.**
   - Formula, `k = 60`, rank-based because score scales differ.
   - A worked example from your tests; tie-break determinism.
   - What it cannot do: no calibration, cannot detect "no answer".
3. **What did the reranker buy you, and what did it cost?**
   - Recall@5/MRR before and after, ceiling from recall@50, p95 latency on MPS, memory.
   - Rescued/harmed counts; truncation caveat at 512 tokens.
4. **Is contextual retrieval worth it with a small local model?**
   - Hours measured vs estimated (with no prompt caching), bounded window instead of whole paper and why.
   - Gain over baseline and over the free heading prefix; whether it survived hybrid + rerank.
   - Your adopt/optional decision with the offline cost.
5. **How do you compare chunk sizes fairly?**
   - Equal k vs equal context budget; context tokens logged; parent-child as decoupling.
   - Your numbers at both views and why they disagree.
6. **How did you prove Qdrant behaves like your NumPy index?**
   - Exact mode parity test (ids identical modulo ties, scores within 1e-5, metrics equal), then HNSW overlap@20.
   - Latency table; the honest finding about scale; when Qdrant is worth it (filtering, persistence, service).
7. **How do you avoid fooling yourself when you run dozens of experiments on one test set?**
   - Pre-registered hypotheses and decision rules, minimum effect, 3-of-4 type sign check, comparison count, judged confirmation, optional sealed set.
   - Winner's curse explanation with your chunk-size sweep.
8. **Describe ColBERT and what you built yourself.**
   - MaxSim, per-token vectors, storage numbers from your runs.
   - Your reranker versus the cross-encoder: quality, latency, storage; what worked on Mac/Python 3.12.
9. **Did query rewriting, multi-query or HyDE help?**
   - Your per-type numbers and win/loss counts; failure examples (hallucinated entities).
   - Latency of the LLM step; why a prepare/batch design; whether it broke the 3 s budget.
10. **A retrieval improvement did not improve answers. What do you do?**
    - Check the generator uses evidence (context position, top_n), judge noise and validated criteria, refusal side effects; per-question win/loss between runs.
    - Cite your finalist numbers (retrieval gain X, correctness change Y with CI).
11. **How would you run this on a real production corpus of millions of chunks?**
    - Exact search stops scaling; HNSW parameters and recall trade-offs; precomputed token stores or compressed PLAID; contextual retrieval needs caching or a hosted model; reranker depth tied to latency SLA; monitor with a fixed eval set.

--------------------------------------------------------------------------------

## Phase report template (`reports/phase3.md`)

```markdown
# Phase 3 report: Retrieval research

Date range: <...>    Test-set version (SHA-256 prefix): <...>    Judge: <model, prompt versions>
Machine: MacBook Air M5 16 GB. Python 3.12. Qdrant <tag>. PyTorch <ver> (MPS: yes/no). PyLate <ver> (or RAGatouille <ver>).

## 1. Summary (5 lines)
Final default stack: <...>. Recall@5 (overall): baseline X [lo, hi] -> final Y [lo, hi]. Judged correctness: X -> Y [CI]. p95 retrieval latency: <ms>. Biggest surprise: <...>.

## 2. Decision rules (frozen before running)
<paste rules 1-10 with the thresholds you used>   Comparisons run: <n>.

## 3. Setup and facts verified (dated)
- Torch on Python 3.12/MPS: <result>.   - OrbStack memory cap: <GB>.   - Qdrant exact parity: <identical? max score diff>.
- PyLate/RAGatouille on Mac/3.12: <what worked, what failed>.   - Hours per full eval run H_run: <h>.   - T_idx baseline: <min>.
- Documents updated at the end of the phase: <ROADMAP/design changes made and why>.

## 4. Results by technique (one row per experiment)
| ID | Change | P overall [CI] | single | multihop | table | comparison | MRR@10 | nDCG@10 | recall@20 | Verdict vs parent |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE-D | ... | | | | | | | | | reference |
(all IDs, including rejected and inconclusive ones; per-type cells are indicative (n = ...); MLflow run names in the CSV)

## 5. Cost table
| ID | p50 / p95 retrieval ms | llm_ms | rerank/other ms | index build (min) | one-off job (h) | disk / memory | context tokens |
|---|---|---|---|---|---|---|---|

## 6. Chunking study
Equal-k view vs equal-budget view (two small tables) and the explanation of the disagreement. Parent-child fairness comparisons.

## 7. Hybrid / rerank diagnostics
recall@50 of first stages; rescued/harmed counts; examples (5 each).

## 8. Contextual retrieval
Prompt versions tried, pilot scores, estimated vs actual hours, flagged contexts, gains over BASE-D and over heading prefix (CHK05), interaction with hybrid+rerank, decision.

## 9. Late interaction
Library choice and why; MaxSim vs cross-encoder (quality, latency, storage); PLAID/other index result.

## 10. Query transforms
Hypotheses (written before), outcomes, win/loss counts, worst examples, latency impact.

## 11. Tables
Extraction quality (n correct of 10 inspected), table-type result, caveats.

## 12. Stack and ablations
Greedy path table (each addition vs previous and vs baseline); ablation table; redundant components; chunk-size recheck; sealed-set result (if run).

## 13. Judged finalists
| Run | correctness | faithfulness* | citation* | refusal acc | e2e latency |
(* validated criteria only; paired differences vs baseline with CI)

## 14. Negative results kept
<every technique that did not help, with numbers and your best explanation>

## 15. Failure analysis
Two failures per question type for the final stack: what the evidence was, what was retrieved, why.

## 16. What surprised me / what I would do next
<...>
```

--------------------------------------------------------------------------------

## Definition of done

- [ ] `git tag phase2-final` exists; test-set version unchanged during the phase.
- [ ] PyTorch works on Python 3.12 with MPS (or a documented CPU fallback); `device.py` exists; ROADMAP and design docs already match.
- [ ] OrbStack memory-capped; Qdrant runs via `docker-compose.yml`; IDX01 equals baseline exactly; HNSW overlap@20 reported; three-way latency table recorded.
- [ ] Parser v2 in place; `rag eval check` still passes; table extraction spot-checked.
- [ ] All matrix experiments run (or cut-list items explicitly skipped and noted), each with an MLflow run tagged with `phase3_id` and parent.
- [ ] RRF, parent-child, section chunker, rerank retriever, MaxSim, query transforms, contextual job and `decision.py` written by you, with tests; CI green.
- [ ] Contextual job finished, with estimate versus actual hours recorded.
- [ ] Decision rules were written before results; the count of comparisons is stated.
- [ ] Final stack, ablations and (at most 3) judged finalists complete; `configs/phase3_best.yaml` committed.
- [ ] `reports/phase3.md` complete with the results table per technique per question type, latency, index time, and negative results.
- [ ] Quiz done; you can explain each technique, its cost and its measured effect in 2 minutes.

--------------------------------------------------------------------------------

## Handoff

**To Phase 4 (model internals).** `src/rag/device.py` exists; copy it into `llm_from_scratch/` (do not import across packages). Phase 4 only has to confirm MLX on Python 3.12. The ROADMAP and design document already say this.

**To Phase 5 (train retrieval models).**
- The best off-the-shelf numbers: embedder (nomic, bge-small, bge-base: EMB01/02) and reranker (RRK02), on the same chunks and test set. These are the numbers to beat.
- The retriever and index setup for hard-negative mining (the final first stage; recall@50 numbers).
- The chunk set (`data/processed/<chunk-hash>/chunks.parquet`) and contexts cache, which become training chunks (for papers not in the test set, you will need to ingest extra papers).
- `SentenceTransformerEmbedder` and `CrossEncoderScorer`: Phase 5 plugs fine-tuned models in by changing the model path in config.
- Retrieval-only evaluation is quick: Phase 5 uses the same `rag eval retrieval` and the same decision rules.

**To Phase 6 (answer-model tuning).** The finalist runs' answers and graded failures (which questions fail because of retrieval vs generation); the judged baselines for comparing fine-tuned models.

**To Phase 7-8 (agents, MCP).** `configs/phase3_best.yaml` as the default retriever tool; latency per retrieval step (each agent step adds to it); the `Preparable`/batch caches do not help interactive agents, so note live-LLM-transform latency separately; the retriever interface supports `k` and returns chunk ids with pages for citations.

**To Phase 9 (production).** Qdrant adapter and compose file (compare pgvector against it); the retrieval-only metrics run for a CI gate (needs cached embeddings: the vectors and rankings files from the final stack); the reranker's memory and latency numbers; the contextual job as the ingestion pipeline's "contextualize" stage (with the measured hours per chunk to size the queue).

**Decisions to carry forward (write them in `notes/progress.md`):** chosen chunking, which techniques were adopted/optional/rejected, final p95 retrieval latency, the offline hours the contextual job cost, which late-interaction library worked on Mac/Python 3.12, and any open question you would investigate next.

--------------------------------------------------------------------------------

## Answers (tutor only)

1. Rank 3 in one list only: 1/(60+3) = 1/63 = 0.015873. Rank 10 in both: 2 x 1/70 = 0.028571. The doc ranked 10th in both scores higher: agreement of two lists beats one decent rank.
2. Dense cosines and BM25 scores have different scales and distributions, so adding or averaging them needs calibration; ranks are scale-free. Ranks lose information when the score gap is large: a dense score of 0.95 vs 0.40 for the next result is treated like a gap of 1 rank.
3. (a) Bigger chunks contain more words, so recall@5 covers 4x more text (an unfair budget); (b) the generator's context window limits how many 1024-token chunks fit; also (c) larger chunks may match the evidence by coverage even if the generator will not use them. Compare at equal context budget.
4. The parent's score is the maximum child score, 0.71. Sum would reward parents that merely contain many small children and would depend on child size and overlap; max says "the best-matching piece inside it".
5. At most 0.78 for any k (an item not in the first-stage top 50 cannot be reranked into the top 5); in practice lower. So improving first-stage recall@50 (hybrid, better embedder, contexts, larger depth) raises the reranker's ceiling.
6. The reranker should judge relevance of the actual text the generator will read; also, the context prefix is index-only so it cannot make a chunk look like evidence. Using context in the reranker would also change what is being measured in the contextual experiments.
7. 2,000/200 = 10 s prefill plus 50/20 = 2.5 s decode = 12.5 s per chunk; x 6,000 = 75,000 s; x 1.3 = 97,500 s = 27.1 h. The most effective single change is a smaller prompt (for example window 250 tokens, about 1,300 tokens in: 6.5 + 2.5 = 9 s, about 19.5 h), or a faster model (4B), or running on a Kaggle GPU. Decoding is not the bottleneck.
8. A paper is 15,000-60,000 tokens, more than the 8,192-token context set for the project, and prefilling it for each chunk without caching would multiply cost by 10-30x. Anthropic's approach relies on a long-context frontier model with prompt caching.
9. Not adopted under rule 1: the point estimate (+0.015) is below the +0.02 minimum effect even though the interval excludes 0. It is "reject" by rule 2 only if below +0.01; here it falls between, so it is "inconclusive" (not adopted unless the point estimate reaches +0.03 for promotion). The main point: statistically detectable is not the same as worth its cost.
10. The best of many noisy estimates is biased upward: the maximum of 8 noisy numbers is likely to include positive noise. Limits: minimum effect size, sign consistency across types, family winner chosen at equal budget with the number of values reported, judged confirmation, optional sealed set.
11. q1 = [1,0]: dots with d1 = 0.6, with d2 = 0.8, max 0.8. q2 = [0,1]: dots 0.8 and 0.6, max 0.8. Score = 1.6.
12. Each query would need the 4B (HyDE generation) and then the embedder; with one loaded model allowed, Ollama unloads and reloads between calls, adding seconds each time and multiplying run time. `prepare` runs all LLM calls first in one pass, caches the outputs, and then retrieval uses only the embedder.
13. Not a contradiction. HNSW is approximate: about 1 of the 20 results differs per query on average, but the differing result is usually at the margin (rank 15-20) and so may not change recall@5, MRR@10 or nDCG@10. Exact mode parity proves the adapter's correctness; HNSW overlap measures the approximation.
14. Rule 5 (targeted technique): table-type P improved with an interval excluding 0 (+0.12 [+0.02, +0.22]) and overall P is not worse (lower bound -0.01 is above the -0.02 floor), so adopt. Caveat: n for the table type is small; confirm with the judged run.
15. Examples: (a) the generator ignores or misuses the evidence even when present (test: oracle evidence in the prompt and check correctness; or examine per-question win/loss); (b) judge noise or an unvalidated criterion (test: confirm kappa >= 0.6 and look at a sample of disagreements with your own labels); (c) retrieval gains are on questions the model already answered from memory or on questions at ranks beyond top_n (test: compute gain in recall@top_n only, and the share of questions whose evidence rank changed from outside to inside the top 5); (d) context truncation/ordering (test: check the prompt token counts and place the best chunk first vs last).
