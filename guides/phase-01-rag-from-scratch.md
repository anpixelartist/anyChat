# Phase 1: RAG from First Principles

You build the whole retrieval-augmented generation loop by hand, with no vector database and no RAG framework: parse PDFs, cut them into token windows, embed them, search them with a NumPy matrix product and a hand-written BM25, build a prompt, call Qwen3.5 4B, and parse citations and refusals out of the reply. At the end, `rag ask "..."` returns a cited answer over the 150 pinned papers, and you can explain every line of it.

This is the foundation of the whole project. Every later phase plugs into the interfaces you write here (`Chunker`, `Embedder`, `VectorIndex`, `Retriever`, `Pipeline`). Phase 2 measures this baseline, Phase 3 replaces and wraps its parts, Phase 7 re-implements `Pipeline.answer`. If you only half understand something now, you will pay for it in every later phase.

**Phase 1 ends with qualitative results only.** There is no recall@k, no judge and no confidence interval in this phase. Those are built in Phase 2, on purpose: a metric you don't trust is worse than none. In this phase you read outputs, look at failures, and write down what you see. Resist the urge to "just compute a quick recall number". If you do, you will anchor on a number that Phase 2 will probably overturn.

---

## At a glance

**Time box (about 33 hours, 2.5 to 3 weeks at 10 h/week).**

| Step | What | Mode | Hours |
|---|---|---|---|
| Primer | Read the concepts primer; do hand calculations H1 and H2 | you | 3 |
| 1.11 | Fixture PDFs and fixture questions (do this first) | AI MAY WRITE | 1.5 |
| 1.1 | Parser | YOU WRITE | 4 |
| 1.2 | Fixed token chunker | YOU WRITE | 3 |
| 1.3 | Embedding cache and query batch | YOU WRITE | 1.5 |
| 1.4 | NumPy index and BM25 | YOU WRITE | 5 |
| 1.5 | Chunk store and index build | YOU WRITE (core) + AI MAY WRITE (CLI) | 2 |
| 1.6 | Dense and BM25 retrievers | YOU WRITE | 1.5 |
| 1.7 | Answer prompt v1 | YOU WRITE | 1 |
| 1.8 | Generator and citation parsing | YOU WRITE | 2.5 |
| 1.9 | Pipeline | YOU WRITE | 1.5 |
| 1.10 | Baseline configs and `eval.yaml` | AI MAY WRITE | 0.5 |
| 1.12 | Test gap-filling and coverage | mixed | 2 |
| 1.13 | Phase report, 10 answers, 10-paper parse spot check | you | 4 |
| Review | "Explain every line" self-review | you + tutor | 2 |

**Prerequisites (Phase 0 outputs that must exist).** Run the preflight in the next section before step 1.

- `data/raw/<id>v<N>.pdf` for all 150 papers and `corpus/papers.lock.jsonl`.
- `assets/tokenizers/nomic-embed-text-v1.5.json` (committed tokenizer).
- `src/rag/{settings,types,config,llm,batch,cli}.py`, `src/rag/embedding/{base,ollama}.py`, `tests/conftest.py` with `FakeLLM`, `FakeEmbedder`, `tmp_settings`.
- Ollama running with `nomic-embed-text` pulled and `qwen3.5-4b` imported (or `qwen3.5:4b` pulled); `rag chat "Say hello in five words."` prints a clean reply.
- CI green on Ubuntu.

**What you will be able to explain afterwards.**

1. What a WordPiece token is, why chunk boundaries come from character offsets and not from decoding tokens, and what breaks if you decode.
2. Why normalised embeddings turn cosine similarity into a dot product, and why exact top-k over roughly 5,000 vectors needs no database.
3. How an inverted index works and how BM25 scores a document term by term (IDF, TF saturation with k1, length normalisation with b), with a numeric example you can do on paper.
4. When BM25 beats dense retrieval and when it loses, with examples from your own corpus.
5. How the prompt is assembled, why chunk order matters ("lost in the middle"), and why the context length limits k.
6. Why a citation in model output is text, not provenance, and how your code checks it.
7. Why the refusal sentence is fixed and checked by code, and what a paraphrased refusal costs you.
8. The main PDF extraction failure modes (two columns, ligatures, hyphenation, headers and footers, tables, equations) and how you detected them in your own corpus.
9. Where each Phase 3 idea (hybrid, rerank, contextual chunks, Qdrant) plugs into what you wrote.

**What runs overnight.** Nothing is required overnight. `rag index` embeds every chunk and may take tens of minutes on the fanless Air; run it under `taskpolicy -b` (the Makefile target does) with the charger connected, and record how long it takes. Check: if it exceeds about an hour, prefix with `caffeinate -i` and leave the lid open.

---

## Preflight (10 minutes, before step 1)

```bash
cd ~/projects/rag-project
git status                                   # clean tree on main; make a branch: git switch -c phase-1
make test                                    # Phase 0 tests pass
ls data/raw | wc -l                          # expect 150
wc -l corpus/papers.lock.jsonl               # expect 150
ls -l assets/tokenizers/nomic-embed-text-v1.5.json
ollama list                                  # nomic-embed-text and qwen3.5-4b (or qwen3.5:4b) present
uv run rag chat "Say hello in five words."   # clean reply, no thinking text
```

Two Phase 0 facts you will rely on, so verify them now:

- **`types.Paper` fields.** Each lock-file line holds the versioned id, title, authors, categories, abstract, submitted date, pages, similarity score and SHA-256, which covers every `Paper` field except `pdf_path` (derived from the id). So `parse_all()` can build a full `Paper` from the lock alone; check one line with `head -1 corpus/papers.lock.jsonl | jq 'keys'`.
- **Tokenizer vocabulary.** Run `uv run python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('assets/tokenizers/nomic-embed-text-v1.5.json'); print(len(t.get_vocab()))"`. Expect about 30,000 (BERT-style uncased WordPiece; check: the exact number is not important, but if it is much larger the file is the wrong one).

---

## Concepts primer

Read this fully before step 1. Each concept has a tiny example. The two hand-calculation exercises (H1 cosine, H2 BM25) are checked by tests in step 1.4.

### 1. The RAG loop

A language model only knows what was in its training data and what is in its prompt. The papers in this project are from September to November 2026, so the model has not seen them. Retrieval-augmented generation (Lewis et al., 2020) fixes that in four moves:

```text
question ──► retrieve top-k chunks ──► build prompt (instructions + chunks + question) ──► LLM ──► answer with citations
```

Everything in this phase is one of those four boxes. Retrieval quality caps answer quality: if the right text isn't in the prompt, a 4B model cannot answer correctly, and one that "answers" anyway is hallucinating. That is why Phase 2 measures retrieval separately from generation.

### 2. Tokens, WordPiece and offsets

A model never sees characters; it sees integer **token ids**. A tokenizer splits text into tokens from a fixed vocabulary. **WordPiece** (used by BERT and by `nomic-embed-text`) works like this:

1. Normalise: lowercase (this tokenizer is uncased), strip accents, clean control characters.
2. Pre-split on whitespace and punctuation (each punctuation mark is its own word).
3. For each word, take the **longest vocabulary entry that is a prefix** of the remaining word, emit it, and continue with the rest. Continuation pieces are written with a `##` prefix. If a word can't be split into known pieces, the whole word becomes `[UNK]`.

Illustration (the exact splits depend on the vocabulary; run it yourself in step 1.2 to see the real ones):

```text
"Retrieval-Augmented"  ->  retrieval  -  augmented
"tokenization"         ->  token  ##ization
"BM25"                 ->  bm  ##25
"ﬁne-tuning" (ligature) ->  [UNK] or odd pieces, because "ﬁ" is one character the vocab may not know
```

Why this matters for the project:

- **A "512-token window" is not 512 words.** English prose averages roughly 1.3 to 1.5 WordPiece tokens per word, so 512 tokens is about 350 words. Numbers, code, model names and math split into many tokens (`Qwen3.5-4B` becomes many pieces).
- **Counting tokens with the embedder's own tokenizer** tells you whether a chunk fits the embedder's input limit. That is why the chunker uses the `nomic-embed-text` tokenizer and not a word count.
- **Special tokens.** BERT-style models wrap input in `[CLS] ... [SEP]`. Your chunker encodes with `add_special_tokens=False`, so a window of 512 tokens means 512 content tokens. The embedder adds the special tokens and the `search_document: ` prefix itself, so the real input is a little over 512. That is fine for nomic (its limit is far larger than 512; check: `ollama show nomic-embed-text`).

**Offsets.** The `tokenizers` library returns, for each token, `(char_start, char_end)`: the span of the **original string** that produced it. Example:

```text
text    = "Dense retrieval beats BM25."
tokens  = dense | retrieval | beats | bm | ##25 | .
offsets = (0,5) | (6,15)    | (16,21)| (22,24)| (24,26)| (26,27)
```

**Why offsets and not decode.** To get chunk text for tokens `[s, e)` you have two options:

- `tokenizer.decode(ids[s:e])`. This returns the *normalised* text: all lowercase, accents stripped, spaces re-inserted around punctuation (`retrieval - augmented`), `[UNK]` where characters were unknown, and `##` pieces glued back with heuristics. You would be sending the answer model a degraded version of the paper, and quotes would no longer match the PDF text (Phase 2 matches evidence quotes against chunks).
- `text[offsets[s][0] : offsets[e-1][1]]`. This is a slice of the original string. Case, spacing, punctuation and ligature-fixed characters are exactly as parsed. This is what the design requires.

Check-your-understanding: why use `offsets[e-1][1]` (end of the last token) and not `offsets[e][0]` (start of the next)? Because the next token may start after a gap (whitespace or a newline) and you would include it in this chunk; and for the final window there is no next token.

### 3. Chunking and window arithmetic

You cannot embed a whole 20-page paper as one vector (it blurs everything together and exceeds input limits), and you cannot put whole papers in a 4B model's 8,192-token context. So you cut each paper into overlapping windows.

Baseline: `size = 512`, `overlap = 64`, so each window starts `stride = size - overlap = 448` tokens after the previous one. A document with T = 1,000 tokens:

```text
window 0: tokens [0, 512)      start 0
window 1: tokens [448, 960)    start 0 + 448           overlaps window 0 on [448, 512)
window 2: tokens [896, 1000)   start 448 + 448 = 896   the last window is shorter; it overlaps window 1 on [896, 960)
stop: window 2 already reaches the end (T = 1000), so no window 3
```

Why overlap: a sentence cut in half by a boundary appears whole in at least one window. Why not more overlap: more duplicated tokens means a bigger index and near-duplicate results crowding the top-k. Chunk size is a trade-off: small chunks are precise but lose context, large chunks keep context but blur the embedding and use more of the prompt. Phase 3 sweeps this; Phase 1 fixes 512/64.

Known imperfection you will see in your data: a window boundary can land in the middle of a word (`##ization` starts a chunk) or the middle of a sentence. The design accepts this for the baseline. Phase 3 adds section-aware chunking.

### 4. Embeddings, cosine similarity and exact top-k

An **embedding model** maps text to a vector (for `nomic-embed-text`, 768 numbers) so that texts with similar meaning have vectors pointing in similar directions. `nomic-embed-text` was trained with task prefixes: you must embed documents as `search_document: <text>` and queries as `search_query: <text>`. Forgetting the prefix silently lowers quality; nothing errors. (Phase 0's `OllamaEmbedder` already does this; you only call `embed_documents` or `embed_queries`.)

**Cosine similarity** measures the angle between two vectors:

```text
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)         range [-1, 1]; 1 = same direction
```

If you scale every vector to length 1 (**normalise**: `v / ‖v‖`), the denominator is 1 and cosine similarity is just the dot product `a · b`. Your `Embedder` returns unit vectors, so search is `scores = matrix @ query_vector`: one matrix-vector product that scores every chunk. Also on unit vectors, Euclidean distance and cosine rank identically: `‖a - b‖² = 2 - 2(a · b)`.

Worked example (3-D for readability; real vectors have 768 dimensions):

```text
q  = (1, 2, 2)      ‖q‖ = sqrt(1+4+4)   = 3
d1 = (2, 4, 4)      ‖d1‖ = sqrt(4+16+16) = 6        q·d1 = 2+8+8  = 18   cos = 18/(3·6)       = 1.0000
d2 = (3, 4, 0)      ‖d2‖ = 5                         q·d2 = 3+8+0  = 11   cos = 11/(3·5)       = 0.7333
d3 = (0, 1, 1)      ‖d3‖ = sqrt(2) = 1.4142          q·d3 = 0+2+2  = 4    cos = 4/(3·1.4142)  = 0.9428
ranking: d1 (1.0000), d3 (0.9428), d2 (0.7333)
```

Note d1 is the farthest from q in Euclidean distance (it's twice as long) but the most similar by cosine. Length of an unnormalised vector is not meaning, which is why we normalise.

**Exact top-k.** With N chunks and d = 768 dimensions, one query costs N × d multiply-adds: for N = 5,000 (150 papers give roughly that many chunks; record your real count in the report) that is about 4 million operations, well under a millisecond. The matrix is `N × 768` float32 = about 15 MB. No approximate index (HNSW, IVF) is needed at this scale; Qdrant in Phase 3 is about features and learning, not speed. To pick the k best of N scores, a full sort is O(N log N); `np.argpartition` finds the k best in O(N) but returns them **unsorted**, so you sort just those k afterwards.

> Exercise H1 (hand calculation, 10 minutes, no calculator beyond square roots). Query `q = (2, 0, 1)`. Documents `x = (4, 0, 2)`, `y = (1, 1, 1)`, `z = (0, 3, 0)`, `w = (-2, 0, -1)`.
> 1. Compute `‖q‖` and the cosine similarity of q with each document, to 4 decimals.
> 2. Normalise all five vectors to length 1, then compute the plain dot products. Confirm they equal your step 1 numbers.
> 3. Write the ranking. Which document has the *lowest possible* cosine, and what does that mean geometrically?
>
> You will paste your numbers into `tests/test_numpy_index.py::test_hand_cosine` in step 1.4. The tutor holds the reference answers; do not ask for them before you've tried.

### 5. Sparse retrieval, the inverted index and BM25

Dense retrieval matches *meaning* but can miss exact strings: a model name, a dataset, an acronym, a number. **Sparse retrieval** matches *words*. The data structure is the **inverted index**: instead of "document → words", store "word → documents that contain it, with counts" (the postings list).

```text
dense:      [D1]
retrieval:  [D1 (tf=1), D2 (tf=1), D3 (tf=2)]
bm25:       [D2 (tf=1)]
```

To answer a query you only touch the postings lists of the query's words, never the whole corpus. **BM25** (Robertson and Zaragoza, 2009) turns the postings into a relevance score. For a query Q and a document D:

```text
score(D, Q) = Σ over unique terms t in Q  of   IDF(t) · [ tf(t,D) · (k1 + 1) ] / [ tf(t,D) + k1 · (1 − b + b · |D| / avgdl) ]

IDF(t)  = ln( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )
```

with `N` = number of documents (chunks), `n(t)` = number of documents containing t, `tf(t,D)` = count of t in D, `|D|` = length of D in tokens (after stop-word removal), `avgdl` = mean `|D|`, and fixed `k1 = 1.5`, `b = 0.75`. Read it in three parts.

**IDF: rare words count more.** "retrieval" appears in almost every chunk of this corpus; "ColBERT" in a few. `ln(1 + (N − n + 0.5)/(n + 0.5))`: if a term is in every document (n = N) the ratio is `0.5/(N + 0.5)`, so IDF is near 0 but never negative. (The older form without the `1 +` goes negative for words in more than half the documents, which would make matching a common word *lower* the score. The design uses the `1 +` form, as Lucene does.) Example with N = 3: `n = 1` gives `ln(1 + 2.5/1.5) = 0.9808`; `n = 3` gives `ln(1 + 0.5/3.5) = 0.1335`.

**TF saturation (k1).** The fraction `tf·(k1+1) / (tf + k1·norm)` grows with tf but flattens out at `k1 + 1 = 2.5` as tf gets large. The 10th occurrence of a word adds much less than the 2nd. That is the point: a chunk that says "retrieval" 40 times is not 40 times more relevant than one that says it twice. `k1` controls how fast it flattens (k1 = 0 means only presence counts; large k1 means close to linear in tf). Values for k1 = 1.5 (`norm` is the length term, explained next):

| tf | doc of average length (norm = 1) | doc twice average length (norm = 1.75) | doc half average length (norm = 0.625) |
|---|---|---|---|
| 1 | 1.000 | 0.690 | 1.290 |
| 2 | 1.429 | 1.081 | 1.702 |
| 3 | 1.667 | 1.333 | 1.905 |
| 5 | 1.923 | 1.639 | 2.105 |
| 10 | 2.174 | 1.980 | 2.286 |
| 20 | 2.326 | 2.210 | 2.388 |

**Length normalisation (b).** `norm = 1 − b + b·|D|/avgdl`. A long chunk contains each word more often just because it is long, so its tf is discounted. `b = 0` ignores length; `b = 1` fully normalises; `b = 0.75` is the common default. Look at the table's columns: the same tf earns a lower term score in a long document and a higher one in a short document. With fixed-size chunks the lengths are nearly equal (except the last chunk of each paper), so b matters less here than it does on web pages; a chunk with many stop words removed is also "shorter".

**Worked example.** Three documents. Tokenisation: lowercase runs of letters and digits, then remove the stop words `is`, `a`, `with` (for this example only).

```text
D1 "dense retrieval uses dense vectors"                      -> dense retrieval uses dense vectors              |D1| = 5
D2 "bm25 is a sparse retrieval method"                       -> bm25 sparse retrieval method                    |D2| = 4
D3 "retrieval augmented generation combines retrieval with a language model"
                                                             -> retrieval augmented generation combines retrieval language model   |D3| = 7
N = 3, avgdl = (5+4+7)/3 = 5.3333, k1 = 1.5, b = 0.75
```

Query: `dense retrieval`. Unique terms: `dense`, `retrieval`.

```text
n(dense) = 1   IDF = ln(1 + 2.5/1.5) = ln(2.6667) = 0.9808
n(retrieval) = 3   IDF = ln(1 + 0.5/3.5) = ln(1.1429) = 0.1335

D1: norm = 0.25 + 0.75·5/5.3333 = 0.9531; k1·norm = 1.4297
    dense:     tf=2: 2·2.5 / (2 + 1.4297) = 1.4579   × 0.9808 = 1.4299
    retrieval: tf=1: 1·2.5 / (1 + 1.4297) = 1.0289   × 0.1335 = 0.1374
    score(D1) = 1.5673
D2: norm = 0.25 + 0.75·4/5.3333 = 0.8125; k1·norm = 1.2188
    dense:     tf=0 -> 0
    retrieval: tf=1: 2.5 / (1 + 1.2188) = 1.1268   × 0.1335 = 0.1505
    score(D2) = 0.1505
D3: norm = 0.25 + 0.75·7/5.3333 = 1.2344; k1·norm = 1.8516
    dense: 0
    retrieval: tf=2: 5 / (2 + 1.8516) = 1.2982     × 0.1335 = 0.1733
    score(D3) = 0.1733
ranking: D1 (1.5673), D3 (0.1733), D2 (0.1505)
```

Notice what happened: "dense" decided the ranking because it is rare; "retrieval" (in every document) barely moved anything; and D3 beat D2 even though both contain "retrieval", because D3 says it twice, despite being longer. Second query `sparse retrieval method` gives D2 = 2.3608, D3 = 0.1733, D1 = 0.1374. Reproduce both on paper before moving on.

**Implementation notes.** Query terms are de-duplicated (a query saying "retrieval retrieval" is not weighted twice; this is a choice, and some libraries differ). A query term that isn't in the vocabulary contributes 0. Only documents sharing at least one term with the query get a score; the rest are never returned.

> Exercise H2 (hand calculation, 20 to 30 minutes). Four documents; stop words for this exercise are `for` and `with`; tokens are lowercase runs of letters and digits; `k1 = 1.5`, `b = 0.75`, IDF as above.
> ```text
> A  "graph neural networks for retrieval"
> B  "retrieval retrieval retrieval benchmarks for neural ranking models"
> C  "neural ranking with graph attention"
> D  "sparse lexical matching"
> ```
> Query: `neural retrieval`.
> 1. Write each document's token list and length, and `avgdl`.
> 2. Compute `n` and IDF for each query term.
> 3. Compute each document's score to 4 decimals, showing the per-term contributions.
> 4. Which document ranks first? Explain in one sentence why a document that says "retrieval" three times does or doesn't win. What would change if `k1 = 0`?
>
> You paste your four scores into `tests/test_bm25.py::test_hand_calc_exercise_h2` in step 1.4.

**Dense vs sparse in practice.** Dense wins on paraphrase ("how do systems fetch relevant text" matches "retrieval"). BM25 wins on exact tokens (`"ColBERTv2"`, `"nDCG@10"`, an author's coined method name, a number). Neither is universally better; the BEIR benchmark (Thakur et al., 2021) famously found BM25 a strong baseline across domains. Phase 3 combines them (hybrid with RRF). In Phase 1 you only compare them by eye.

### 6. The prompt, the context window and "lost in the middle"

The prompt is a string you build: instructions, then the top 5 chunks, then the question. Design constraints:

- **Context budget.** `OLLAMA_CONTEXT_LENGTH=8192` covers prompt and reply together. Five chunks of up to about 520 tokens each is about 2,600 tokens; instructions and headers add a few hundred; the reply is limited by `max_tokens`. You are far under 8,192, but k = 20 chunks would not fit, which is why 20 are retrieved (for metrics) and only 5 are sent (`top_n`). Ollama truncates an over-long prompt silently; the Phase 0 client warns above 90% use.
- **Position matters.** Liu et al. (2023, "Lost in the Middle") found that models use information at the start and end of a long context far better than in the middle, with a U-shaped accuracy curve. With 5 chunks the effect is milder than with 20, but small models are more sensitive. Baseline decision: list chunks **best first** (rank 1 at the top) and put the **question last**, right before the answer. Step 1.13 asks you to test one reordering by eye.
- **Chunks need identity.** Each chunk is labelled with its paper id, title, section and page range so the model can copy the paper id and a page into a citation. The model cannot cite what it can't see.
- **Delimiting.** Number the chunks and separate them clearly so text from one chunk isn't read as part of another. Paper text may contain braces and instructions; build the prompt with `str.replace` (not `str.format`, which crashes on `{` in LaTeX-ish text).
- **Determinism.** temperature 0 and seed 0 (set in `LLMClient`), thinking off. Qwen3.5 would otherwise emit `<think>...</think>` first; `LLMClient.chat` already handles this.

### 7. Citation grounding and refusal

A citation like `[2610.01234v1, p. 3]` in the model's reply is **just generated text**. The model can copy it correctly from a chunk header, mix up two chunks, or invent one. Nothing in the architecture guarantees provenance. Your code therefore does two things:

1. **Parse** every citation with a strict grammar (paper id with version, page number) into `Citation(paper_id, page)` objects.
2. **Check grounding**: a citation is *grounded* if its paper id matches one of the five chunks sent and its page lies inside that chunk's `[page_start, page_end]`. An ungrounded citation is a red flag (hallucinated or from memory). Whether a *grounded* citation actually supports the claim is a different question that only Phase 2's judge can assess.

Page numbers are the **1-based PDF page index**, not the number printed on the page (arXiv PDFs often start at page 1 but appendix or supplementary numbering differs). Use the PDF index everywhere.

**Refusal.** If the retrieved chunks don't answer the question, the correct behaviour is to say so. Small models tend to answer anyway, mixing retrieved text with memory. The prompt instructs the exact sentence `The provided papers do not contain the answer.` and code checks for it (`is_refusal`). The sentence is fixed so refusal can be detected without a judge. A model that refuses in its own words ("I could not find...") will not be counted as a refusal; Phase 2 measures how often that happens. Expect it, and note examples.

### 8. PDF text extraction pitfalls

PDF is a drawing format, not a text format: it places glyphs at coordinates. "Text" is reconstructed by tools. Things that go wrong, all of which you will see in your 150 papers:

| Pitfall | What happens | Mitigation in this phase |
|---|---|---|
| **Two-column layout** | Reading order interleaves columns: line 1 of the left column, line 1 of the right, and so on. Sentences get glued to unrelated text. | PyMuPDF `sort=True` orders blocks by position; but **sorting by y then x can itself interleave columns**. Test both settings on two-column papers (experiment E1). Many LaTeX PDFs are already in correct stream order without sorting. |
| **Ligatures** | `ﬁ`, `ﬂ`, `ﬀ`, `ﬃ`, `ﬄ` come out as single Unicode characters. BM25 sees `ﬁne` instead of `fine`; WordPiece may emit `[UNK]`. | Map them to their letters in the parser. |
| **Hyphenation** | A word broken across lines (`retriev-` / `al`) becomes two tokens. | PyMuPDF's de-hyphenate flag joins them. Side effect: genuine compounds broken at the hyphen (`long-` / `term`) can lose their hyphen. |
| **Headers and footers** | Running titles, venue lines and page numbers repeat on every page and pollute every chunk and BM25's term counts. | Drop lines that, after replacing digits with `#`, appear on more than half the pages. |
| **Headings** | Section structure is only visible through font size and numbering, not through tags. | Font-size and numbering heuristics. |
| **Tables** | Cells come out as a stream of numbers with no row structure; embeddings of number streams are weak. | Left as plain text until Phase 3. Record failures in the spot check. |
| **Equations** | Symbols scatter into one character per line or private-use characters. | Accept; note in the spot check. |
| **Footnotes, captions, margin text** | Land mid-paragraph. | Accept; note. |
| **References and appendices** | References are thousands of tokens of citations that match many queries by author name or title. | Stop at a `References` or `Bibliography` heading. This also drops appendices placed after the references. |
| **arXiv stamp** | A rotated `arXiv:2610.01234v1 [cs.CL] 3 Oct 2026` appears in the margin of page 1. | Check how it appears in the text; it is harmless noise. |

### 9. Reading the design's interfaces

Keep this map of who calls whom while you work:

```text
rag ingest  ->  corpus.parse.parse_all            data/raw/*.pdf  -> data/processed/documents-p1.jsonl
rag index   ->  index.build.build_indexes         documents -> chunks.parquet, dense/{vectors.npy,ids.json}, bm25.pkl
rag ask     ->  pipeline.build_pipeline(cfg).answer(question)
                 RetrieveThenGenerate:
                   Retriever.retrieve(question, k=20)  -> list[ScoredChunk]
                   Generator.generate(question, top_5) -> reply, citations, refused
                   -> Answer(...)
```

---

## Steps

**Build order.** Do **1.11 first** (fixtures; AI generates them, 1.5 hours) because every other step's tests use them. Then 1.1 through 1.10 in order, then 1.12 and 1.13. Write each step's tests as you go; 1.12 only closes gaps and checks coverage.

**Rules for the whole phase.**

- Work on a branch `phase-1`; commit after each step (`git commit` message like `phase 1.4: numpy index and bm25`); keep `make lint` and `make test` green. CI must stay green on Ubuntu.
- Unit tests never call a real model: use `FakeEmbedder` and `FakeLLM` from `tests/conftest.py`.
- For YOU WRITE steps the tutor gives signatures and hints and reviews your code; it does not hand you the solution.

---

### Step 1.11: Fixture PDFs and fixture questions (do first)

- **Goal:** three small generated PDFs and ten fixture questions so every later test runs offline in seconds.
- **Why:** CI has no models and no network. A tiny corpus with known contents lets you assert exact outcomes (a footer was removed, a heading was found, a chunk spans pages 1 to 2). It is also the end-to-end test bed for ingest, index, retrieve in CI.
- **Mode:** AI MAY WRITE. Read what it generates; you will lean on these files for the whole phase.
- **Files:** `tests/fixtures/make_fixtures.py`, `tests/fixtures/paper_a.pdf`, `paper_b.pdf`, `paper_c.pdf`, `tests/fixtures/questions.jsonl`.
- **Instructions.** `make_fixtures.py` generates the PDFs with PyMuPDF (`pymupdf.open()`, `page.insert_text` / `insert_textbox`), so no licensing question arises, and writes `questions.jsonl`. Commit the generated files too (small). Requirements the generated PDFs must meet, because later tests assert them:
  - Paper ids (fixture): `2601.00001v1`, `2601.00002v1`, `2601.00003v1` (must match the regex `\d{4}\.\d{4,5}v\d+`).
  - 2 to 3 pages each; body text 10 pt, headings 14 pt bold, numbered (`1 Introduction`, `2 Method`, `2.1 Details`, `3 Results`), then a `References` heading with a few reference lines.
  - **Every page** has a header line (the same short title on each page) and a footer such as `Fixture Proceedings 2026 - 1`, `... - 2` (the page number changes, so the digits-to-`#` rule is exercised).
  - `paper_a`: a hyphenated word at a line end, and the ligature character `ﬁ` inside a word (for example "ﬁne-tuning").
  - `paper_b`: one page in **two columns** (two text boxes side by side) so you can see ordering behaviour.
  - `paper_c`: a small table (4 rows, 3 columns of numbers as separate text items) and a paragraph long enough that a 32-token window spans a page break (tests use small `size`/`overlap` such as 32/8).
  - Each paper contains a few **distinctive facts** in plain sentences that BM25 and dense search can find (for example paper_a: "The FooBar retriever reaches 0.73 recall"), so retrieval tests can assert which paper ranks first.
  - `questions.jsonl`: 10 questions in the Phase 2 schema (`qid`, `type` in `single|multihop|table|comparison|unanswerable`, `question`, `reference_answer`, `evidence: [{paper_id, page, quote}]`, `source: "hand"`, `source_passage_ids: []`, `reviewed: true`, `closed_book_correct: null`); quotes must appear verbatim in the generated text on that page. Two are `unanswerable` with empty evidence.
- **Hints for the tutor:** explain that fixtures are generated (not copied) to avoid licences and to control contents. Ask the learner: "Which pitfall from the primer table does each fixture exercise?"
- **Acceptance check:**
  ```bash
  uv run python tests/fixtures/make_fixtures.py
  ls -l tests/fixtures/            # three PDFs and questions.jsonl, each small
  uv run python -c "import pymupdf; d=pymupdf.open('tests/fixtures/paper_a.pdf'); print(len(d)); print(d[0].get_text())"
  ```
  Expect 2 or 3 pages and readable text including the header, footer and heading lines. `wc -l tests/fixtures/questions.jsonl` prints 10.
- **Common pitfalls:** generating non-deterministic PDFs (timestamps in metadata make byte-different files each run; harmless for tests, but don't hash fixture PDFs); fixture ids that don't match the citation regex; forgetting to commit the generated files so CI can't find them.

---

### Step 1.1: Parser (`src/rag/corpus/parse.py`)

- **Goal:** turn each PDF into a `Document` (paper, pages in reading order, a section per page) with headers, footers and references removed.
- **Why:** everything downstream (chunks, BM25 terms, embeddings, citations' page numbers) inherits what the parser outputs. Garbage in the parse is garbage in retrieval, invisibly. This is also the first time you meet real data.
- **Mode:** YOU WRITE the functions. AI MAY WRITE the `rag ingest` CLI wiring (`parse_all` call, progress output).
- **Files:** `src/rag/corpus/parse.py`; `tests/test_parse.py`; wiring in `src/rag/cli.py`.
- **Instructions.**
  - Constants: `PARSER_VERSION = 1`.
  - `parse_pdf(path: Path, paper: Paper) -> Document`.
  - `parse_all() -> Path`: reads `corpus/papers.lock.jsonl`, builds a `Paper` per line (pdf_path under `data/raw/<id>.pdf`, sha256 from the lock), parses each, writes `data/processed/documents-p1.jsonl` (one `Document.model_dump_json()` per line), returns the path. Process papers one at a time; a failing PDF should log the paper id and continue, then the function reports how many failed (expect zero).
  - Per page:
    1. Extract text in reading order with `page.get_text("text", sort=True, flags=pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE)` (check: the constant names in the PyMuPDF docs for your installed version, "Text extraction flags").
    2. Replace ligatures with letters (`ﬁ ﬂ ﬀ ﬃ ﬄ` to `fi fl ff ffi ffl`). This is an addition to the design's list, needed so the WordPiece tokenizer and BM25 see real words. Do not use blanket NFKC normalisation: it also rewrites math symbols and superscripts.
    3. Split into lines.
  - **Header/footer removal (document level).** For each page, the set of normalised lines is `line.strip()` with every digit replaced by `#`; skip empty lines. Count, over pages, how many pages contain each normalised line (count a page once). Remove from every page the lines whose normalised form appears on **more than half** of the pages. Note for 2-page fixtures "more than half" means both pages. Keep the original (digit-bearing) text of lines you keep.
  - **Heading detection.** Use `page.get_text("dict")` to get spans with `size`. Body size = the most common span size by character count over the **document** (pick doc-level, not page-level; a page full of a figure caption would otherwise confuse it). A line is a heading if its largest span size is more than about 1.1 × the body size and the line is short (under about 100 characters), **or** it matches a numbered-heading pattern such as `^\d+(\.\d+)*\.?\s+[A-Z]` with the line under about 80 characters and not ending in a period (so "3 samples were drawn..." doesn't match). Tune the two thresholds on real papers, and write them down. Match heading lines to the text lines by stripped string equality.
  - **Sections.** Define `Page.section` as the text of the last heading seen on that page, or the section carried over from the previous page if the page has no heading; pages before the first heading get `"Front matter"`. This is a simplification (a page can contain several sections); Phase 3 introduces proper section-aware chunking.
  - **Stop at references.** A heading line matching `^(\d+\.?\s*)?(references|bibliography)\s*$` (case-insensitive) ends the document: keep the text before it on that page, drop the rest of the page and all later pages. If no such heading exists, keep everything (and log it).
  - `Page.number` is the 1-based PDF page index (`page.number + 1`). Page text is the remaining lines joined with `\n`. Keep pages that became empty out of the list **only if** they come after the references cut; otherwise keep empty pages, so page numbers stay aligned (a figure-only page is still page 7).
  - Do not collapse newlines inside paragraphs yet; the chunker works on the joined page text and tokenisers treat newlines as whitespace.
- **Hints for the tutor.**
  - Explain that PDF text is reconstructed from glyph positions, and show the learner `page.get_text("dict")` for one page so they see blocks, lines and spans with sizes.
  - `sort=True` and two columns: have the learner find out, not be told (experiment E1). Ask: "What does sorting blocks by (y, x) do when the right column's first block is slightly higher than the left column's second block?"
  - Misconception: "the PDF page number is the printed page number". It is not.
  - Check-your-understanding: why do we replace digits with `#` before counting repeated lines? (Footer `Page 3` and `Page 4` must count as the same line.) Why "more than half" and not "every page"? (Page 1 often has a different header; some pages are figure-only.)
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_parse.py -q
  make ingest                                   # or: taskpolicy -b uv run rag ingest
  wc -l data/processed/documents-p1.jsonl       # 150
  uv run python - <<'EOF'
  import json
  docs=[json.loads(l) for l in open('data/processed/documents-p1.jsonl')]
  d=docs[0]; print(d['paper']['id'], len(d['pages']))
  for p in d['pages'][:2]: print(p['number'], p['section'], '|', p['text'][:300].replace('\n',' / '))
  print(sum(len(p['text']) for d in docs for p in d['pages'])/1e6, 'M characters total')
  EOF
  ```
  Tests (`tests/test_parse.py`, using the fixtures): the footer with changing page numbers is gone from every page; header lines are gone; text after `References` is absent and later pages dropped; headings are found for the numbered ones (assert the section names); a ligature is replaced; the hyphenated word is joined; page numbers are 1-based. Manually: open three real PDFs next to their parse (this is a mini version of the 1.13 spot check).
- **Common pitfalls.**
  - `sort=True` silently scrambling two-column pages (see E1).
  - Counting repeated lines per occurrence instead of per page, so a legitimately repeated line on one page (a table with the same row label) is removed.
  - Stripping a "header" that is really a repeated section title in a short paper; check the removed-lines list on 5 papers (log it at debug level).
  - The References heading appearing in the table of contents or in running text ("see References for details") and truncating the paper early. Anchor the regex to the whole line.
  - Using `page.number` as the page number (it is 0-based).
  - Appendices after references are dropped; accept this and mention it in the report.
  - Writing a 150-paper JSONL in one `json.dumps` list; write line by line.

---

### Step 1.2: Fixed token chunker (`src/rag/chunking/base.py`, `fixed.py`)

- **Goal:** cut each document into overlapping 512-token windows, with chunk text sliced from the original string by character offsets and each chunk labelled with its page range and section.
- **Why:** chunking decides what retrieval can find and what the model sees. Slicing by offsets keeps the original text and makes `char_start`/`char_end` meaningful, so later chunkers (Phase 3) and the evidence matcher (Phase 2) can reason about positions.
- **Mode:** YOU WRITE. AI MAY WRITE the parquet read/write helper and the CLI wiring.
- **Files:** `src/rag/chunking/base.py`, `src/rag/chunking/fixed.py`, `tests/test_chunking.py`.
- **Instructions.**
  - `base.py`: `class Chunker(Protocol): def chunk(self, document: Document) -> list[Chunk]: ...`.
  - `fixed.py`: `FixedTokenChunker(size: int, overlap: int, tokenizer_path: str | Path, chunk_config_hash: str)`. Validate `0 <= overlap < size`.
  - Load the tokenizer once: `Tokenizer.from_file(path)`, then `tok.no_truncation()` and `tok.no_padding()` (long documents must not be cut to 512).
  - Build the document string: `text = "\n\n".join(page.text for page in pages)`. Record `page_starts[i]` = character offset where page i's text begins. Use `bisect.bisect_right(page_starts, offset) - 1` to find the page index of any offset. (Empty pages must still have an entry so indices line up.)
  - Encode: `enc = tok.encode(text, add_special_tokens=False)`; use `enc.offsets` (list of `(char_start, char_end)`).
  - Windowing (pseudocode, stride = size − overlap):
    ```text
    T = len(offsets); if T == 0: return []
    s = 0
    loop:
        e = min(s + size, T)
        emit window [s, e)
        if e == T: break
        s += stride
    ```
    This never emits a final window that contains only already-covered tokens, and the last window always has at least `overlap + 1` tokens.
  - For a window: `char_start = offsets[s][0]`, `char_end = offsets[e-1][1]`, `text = full_text[char_start:char_end]` (never `decode`). `n_tokens = e - s`. `page_start` = page of `char_start`; `page_end` = page of `char_end - 1`. `section` = the `section` of the page at `char_start`.
  - Chunk id = first 16 hex characters of `sha256(f"{paper_id}|{char_start}|{chunk_config_hash}")`. Document order is preserved.
  - Parquet: `write_chunks(chunks, path)` and `read_chunks(path)` via pandas/pyarrow, columns exactly the `Chunk` fields. The file lives at `data/processed/<chunk-hash>/chunks.parquet`, where `<chunk-hash>` is `chunk_config_hash(cfg)` from Phase 0 (it covers the chunker section plus `PARSER_VERSION`, so changing the retriever or generator never invalidates chunks, but a parser change always does).
- **Hints for the tutor.**
  - Have the learner print `tok.encode("Retrieval-Augmented Generation (RAG) with Qwen3.5-4B.").tokens` and `.offsets` before writing any code; they should see `##` pieces and punctuation tokens. Then print `tok.decode(ids)` and compare with the original (lowercase, spaced punctuation): that is the "why offsets" demonstration.
  - Walk the T = 1,000 example from the primer through the loop on paper before coding it.
  - Misconception: "overlap means each chunk repeats 64 tokens at both ends". Only the start overlaps the previous window's end.
  - Off-by-one trap: window end is exclusive; the last character is `offsets[e-1][1]`.
  - Check-your-understanding: with `size = 512, overlap = 64`, how many chunks for T = 449, T = 512 and T = 513? (One, one, two: at T = 512 the first window already ends at T, so no second window; at 513 the second window is `[448, 513)`.) Make the learner derive this from the loop rather than hand it over.
  - Verify the tokenizer's offsets are character offsets on non-ASCII input: check with a string containing `é` and an emoji (`assert text[s:e]` is the token's text).
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_chunking.py -q
  uv run python - <<'EOF'
  import json
  from rag.chunking.fixed import FixedTokenChunker
  from rag.types import Document
  doc = Document.model_validate_json(open('data/processed/documents-p1.jsonl').readline())
  ch = FixedTokenChunker(512, 64, 'assets/tokenizers/nomic-embed-text-v1.5.json', 'dev').chunk(doc)
  print(len(ch), [c.n_tokens for c in ch][:4], ch[0].page_start, ch[0].page_end)
  print(repr(ch[1].text[:200]))
  EOF
  ```
  Expect most `n_tokens` equal to 512, the last smaller, text with original capitalisation. Tests (small `size`/`overlap` such as 32/8 on fixtures): the text keeps original case and contains no `[UNK]`; window starts step by exactly `size − overlap` tokens (re-encode the full text in the test and check that chunk i's first token is token `i × (size − overlap)`); `text == full_text[char_start:char_end]`; a chunk spanning a page break has `page_start < page_end` with the correct pages; the last window ends at the document's final token; an empty document returns `[]`; chunk ids are unique and stable across two runs and change when `chunk_config_hash` changes.
- **Common pitfalls.**
  - Forgetting `no_truncation()`, so only the first 512 tokens of each paper are chunked. Symptom: exactly one chunk per paper.
  - `add_special_tokens=True`: the offsets of `[CLS]`/`[SEP]` are `(0, 0)` and corrupt your slices.
  - Using `decode`.
  - Building page boundaries from `len(page.text)` without counting the `"\n\n"` separators, so pages are mis-assigned.
  - Looping forever or emitting a duplicate tail chunk when `e == T`.
  - Windows starting mid-word: expected. Look at a few and note it in the report; don't "fix" it here.

---

### Step 1.3: Embedding cache and query batch (`src/rag/embedding/cache.py`)

- **Goal:** embed all chunks once, store them on disk, and reuse them only if the chunk ids match exactly; embed evaluation questions once per run and serve them from memory.
- **Why:** embedding thousands of chunks takes real time on the Air. A cache keyed by the exact id list makes re-runs free and makes it impossible to silently use vectors for a different chunking. The query batch becomes important in Phase 2, when 200+ questions are embedded in one go before any answer model loads (one model in memory at a time).
- **Mode:** YOU WRITE.
- **Files:** `src/rag/embedding/cache.py`, `tests/test_embedding_cache.py` (the Phase 0 `tests/test_embedding.py` already covers prefixes and normalisation).
- **Instructions.**
  - `embed_chunks_cached(chunks: list[Chunk], embedder: Embedder, cache_dir: Path, batch_size: int = 32) -> np.ndarray`.
    - `cache_dir` is `data/processed/<chunk-hash>/<embedder.name>/dense/`.
    - If `vectors.npy` and `ids.json` exist and `ids.json == [c.id for c in chunks]` (exact list equality, same order), load and return.
    - Otherwise embed `chunk.text` in batches via `embedder.embed_documents`, stack to `float32`, write `vectors.npy` and `ids.json` **atomically** (write to a temp file in the same folder, then `os.replace`) so an interrupted run never leaves a half-written cache.
    - Print or log progress (chunks done, elapsed) every few batches; return shape `(n_chunks, dim)`.
    - Assert the result's row norms are close to 1 (a cheap guard that the embedder normalised).
  - `QueryBatch(embedder, questions: list[str])`: embeds all questions once with `embed_queries` and stores `{question: vector}`. It exposes `embed_queries(texts) -> np.ndarray` returning stored vectors in the order requested, and raises `KeyError` for an unknown question (so a bug that sends a different string fails loudly). It also has a `name` equal to the wrapped embedder's. That lets `DenseRetriever` take either a real embedder or a `QueryBatch` without code changes.
- **Hints for the tutor.** Ask why the cache validates the id list instead of just the file's existence ("What would happen after you change `overlap` to 32 but the cache folder name stayed the same?"). In fact the folder name includes the chunk hash, so two layers protect you; the id check is the second. Discuss why vectors are `float32` (half the memory of `float64`, no quality loss for ranking).
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_embedding_cache.py -q
  ```
  Tests (with `FakeEmbedder`, which counts calls): first call embeds everything and writes both files; second call with the same chunks makes **zero** embedder calls and returns identical vectors; changing one chunk id (or order) re-embeds; a truncated or missing `ids.json` re-embeds; `QueryBatch` returns the same vectors as direct embedding, and an unseen question raises.
- **Common pitfalls.** Comparing id lists in a different order; writing `vectors.npy` before `ids.json` and crashing in between, leaving a mismatch (write both to temp files, replace vectors first, ids last, and treat a missing ids file as "no cache"); not re-normalising after a dtype cast (casting a unit float64 vector to float32 keeps norm 1 within 1e-6; fine, but assert it); embedding one text per request (slow) instead of batches.

---

### Step 1.4: NumPy index and BM25 (`src/rag/index/base.py`, `numpy_index.py`, `bm25.py`, `stopwords.txt`)

- **Goal:** exact cosine search in NumPy and a hand-written BM25 with an inverted index, both checked against calculations you did by hand.
- **Why:** this is the heart of "build it yourself first". Phase 3 replaces the dense side with Qdrant and wraps both in hybrid search; it will only make sense if you know exactly what these two classes compute. Phase 2's evidence matcher also reuses your tokeniser.
- **Mode:** YOU WRITE `NumpyIndex` and `BM25Index`. AI MAY WRITE `base.py` (the protocol) and `stopwords.txt`.
- **Files:** `src/rag/index/base.py`, `src/rag/index/numpy_index.py`, `src/rag/index/bm25.py`, `src/rag/index/stopwords.txt`, `tests/test_numpy_index.py`, `tests/test_bm25.py`.
- **Instructions.**

  **`base.py`**
  ```python
  class VectorIndex(Protocol):
      def add(self, ids: list[str], vectors: np.ndarray) -> None: ...
      def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...
      def save(self, dir: Path) -> None: ...
      def load(self, dir: Path) -> None: ...   # or a classmethod; keep it consistent with save
  ```

  **`NumpyIndex`**
  - `add`: store `ids` (list) and `vectors` (`float32` matrix). Reject mismatched lengths. Raise `ValueError` if any row norm is not within 1e-3 of 1 (the index promises cosine via dot product, so unnormalised input would be a silent bug).
  - `search(vector, k)`: `scores = self.matrix @ vector` (vector as `float32`, 1-D). Cap `k = min(k, n_rows)`; `k <= 0` returns `[]`. Use `np.argpartition` to find the top-k, then order those k by score descending with a **deterministic tie-break on row index** (for example `np.lexsort((indices, -scores[indices]))`). Return `[(id, float(score)), ...]` best first.
  - `save(dir)` / `load(dir)`: `vectors.npy` and `ids.json` under the given folder. Since step 1.3 already writes those two files in the same layout, you may have `load` read what the cache wrote; keep both consistent.
  - Complexity to state out loud: one query = N × d multiply-adds.

  **`bm25.py`**
  - `tokenize(text: str, stopwords: frozenset[str]) -> list[str]`: `re.findall(r"[a-z0-9]+", text.lower())` then drop stop words. This function is the single source of truth for "tokens": Phase 2's evidence matcher imports it, so keep it a module-level function with this exact behaviour. (Consequences to notice: `GPT-4` becomes `gpt`, `4`; `don't` becomes `don`, `t`; `Qwen3.5` becomes `qwen3`, `5`; non-ASCII letters are dropped.)
  - `stopwords.txt`: one lowercase word per line, a standard English list of roughly 100 to 180 function words (the, of, and, a, an, in, to, is, are, was, were, be, been, it, its, this, that, these, those, for, with, as, by, on, at, from, or, not, but, we, our, they, their, which, who, can, also, ... plus single letters `s`, `t`). Do **not** include content words like `model`, `using`, `method`: IDF already down-weights them. Add `load_stopwords(path=None) -> frozenset[str]` reading the packaged file (use `importlib.resources` or a path relative to the module so it works from an installed package and in CI).
  - `class BM25Index` with `__init__(self, k1=1.5, b=0.75, stopwords: frozenset[str] | None = None)` (None loads the committed list).
  - `build(ids: list[str], texts: list[str]) -> None`: tokenise every text; compute `doc_len` per document (tokens after stop-word removal), `N`, `avgdl`; build `postings: dict[str, list[tuple[int, int]]]` mapping term to `(doc_index, tf)`; keep `ids`.
  - `idf(term) -> float`: `ln(1 + (N − n + 0.5)/(n + 0.5))` with `n = len(postings[term])` (return 0.0 for unknown terms, or raise; document your choice and test it).
  - `search(query: str, k: int) -> list[tuple[str, float]]`: tokenise the query with the same function, **de-duplicate** the terms, and for each term in the vocabulary add `idf · tf·(k1+1)/(tf + k1·(1 − b + b·dl/avgdl))` into a score array (or dict) for each posting. Return the top-k documents by score, best first, ties broken by document index; only documents with score > 0 are candidates, so fewer than k results can come back. Empty or all-stop-word query returns `[]`.
  - Give it a method `score_all(query) -> np.ndarray` (length N) for tests and debugging.
  - `save(path)` / `load(path)`: pickle a **plain dict** of state (`k1`, `b`, `ids`, `doc_len`, `postings`, `stopwords`, `N`, `avgdl`), not the class instance, so a code change doesn't break old pickles. Pickle can execute code on load: only ever load files your own code wrote.
  - Do not use `rank_bm25` or any library; the point is that you write it. (You may compare your output to it in a throwaway script to double-check; don't depend on it.)

  **Hand-calculation tests (Exercises H1 and H2).**
  - `tests/test_numpy_index.py::test_hand_cosine`: construct the five vectors from H1, normalise them in the test, add the four documents to a `NumpyIndex`, search with the normalised query, and assert each returned score equals **your hand-computed value** with `pytest.approx(abs=5e-4)`, and assert the order.
  - `tests/test_bm25.py::test_hand_calc_worked_example`: build the primer's three-document corpus with `stopwords=frozenset({"is","a","with"})` and assert the scores `1.5673`, `0.1505`, `0.1733` for the query `dense retrieval` (and `0.1374`, `2.3608`, `0.1733` for `sparse retrieval method`).
  - `tests/test_bm25.py::test_hand_calc_exercise_h2`: the four H2 documents with `stopwords=frozenset({"for","with"})`; assert **your** four scores.
  If your code disagrees with your hand calculation, one of them is wrong. Find which by computing one term by hand against a print of the code's `idf`, `avgdl` and `doc_len`. Do not edit the expected numbers to match the code until you know why they differ.

- **Hints for the tutor.**
  - H1/H2 are the most valuable 45 minutes of the phase. Make the learner do them on paper first, then show you the working. Review the working, not just the final numbers.
  - Check-your-understanding questions: "Why can BM25 return fewer than k results while dense search always returns k?" "What happens to the score of a document if you double its length by repeating it?" "Why is `np.argpartition` not enough on its own?" "If every chunk contained the word `model`, what would its IDF be and why is that sensible?"
  - Misconception: BM25 is "TF-IDF". It's related but adds saturation and length normalisation; contrast the two on the H2 documents.
  - Discuss the stop-word list: BM25's IDF already makes stop words nearly worthless, so removal mostly saves index space and speeds search; but "not" matters for meaning, which sparse retrieval ignores anyway.
  - Discuss the inverted index vs scanning every document: ask for the cost of each for about 5,000 chunks and a 5-term query.
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_numpy_index.py tests/test_bm25.py -q
  ```
  Also assert in tests: NumPy results equal a brute-force full `argsort` over random unit vectors for several k (ties aside), `k` larger than the row count returns all rows, `k = 0` returns `[]`, `add` rejects an unnormalised vector, BM25 save/load round-trips identical scores, an unknown query term is ignored, a query of only stop words returns `[]`, and a duplicate query term does not change the score.
- **Common pitfalls.**
  - `np.argpartition(scores, -k)` returns the top k **unsorted**; sort them.
  - `k` greater than `N` makes `argpartition` raise.
  - Using the old IDF `ln((N − n + 0.5)/(n + 0.5))` (negative for common words) instead of the design's `1 +` form.
  - Computing `avgdl` before or after removing stop words inconsistently with `doc_len`.
  - Scoring every query occurrence (not de-duplicated) so the result differs from the hand calculation.
  - Float64 vs float32 mismatch making a `==` test fail: use tolerances.
  - Putting stop-word removal in the query path but not the document path (or the reverse). Both go through `tokenize`.
  - Unnormalised vectors: if the index accepts them, "cosine" becomes "dot product" and long vectors win.

---

### Step 1.5: Chunk store and index build (`src/rag/index/chunk_store.py`, `build.py`)

- **Goal:** `rag index CONFIG` chunks all documents, embeds the chunks through the cache, and saves the NumPy index and the BM25 index; `ChunkStore` gives you a chunk by id.
- **Why:** indexes return ids and scores; the pipeline needs text. Building both indexes in one command from the same chunks guarantees dense and BM25 searches refer to the same chunk ids, so later you can fuse their rankings.
- **Mode:** YOU WRITE `ChunkStore` and the build logic. AI MAY WRITE the `rag index` Typer command (reads the config path, calls `build_indexes`, prints timings).
- **Files:** `src/rag/index/chunk_store.py`, `src/rag/index/build.py`, `tests/test_build.py`; wiring in `cli.py`.
- **Instructions.**
  - `ChunkStore(path)`: loads `chunks.parquet` once into `list[Chunk]` plus `dict[id, Chunk]`. Methods: `get(id) -> Chunk`, `ids() -> list[str]` (in file order), `__len__`.
  - `build_indexes(config: PipelineConfig, settings: Settings, embedder: Embedder | None = None) -> BuildReport` (the optional embedder lets tests inject a `FakeEmbedder`):
    1. Locate `data/processed/documents-p<PARSER_VERSION>.jsonl`; fail with a clear message ("run `rag ingest` first") if absent.
    2. `chunk_dir = data/processed/<chunk_config_hash(config)>/`. If `chunks.parquet` exists, skip chunking; else chunk every document and write it.
    3. Embed through `embed_chunks_cached` into `chunk_dir/<embedder.name>/dense/`.
    4. Build `NumpyIndex` from the cached vectors and `ids` and save it in that folder; build `BM25Index` from chunk texts (same ids, same order) and save as `chunk_dir/bm25.pkl`.
    5. Return a small report: n_documents, n_chunks, seconds for chunking, embedding, indexes, and whether the embedding cache was reused. Print it (this feeds the report's build times).
  - Both baseline configs have the same chunker section, so they share one `<chunk-hash>` folder; building the second config reuses everything.
  - Add the Makefile target `index CONFIG=configs/baseline_dense.yaml` (it exists from Phase 0; it runs under `taskpolicy -b`).
- **Hints for the tutor.** Have the learner draw the folder tree and say which config fields change which folder. Ask: "You change `retriever.k` from 20 to 30; which files are rebuilt? What if you change `chunker.overlap`?" Ask why BM25 is indexed on chunk text rather than on whole papers (BM25 documents are the retrieval units).
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_build.py -q
  make index CONFIG=configs/baseline_dense.yaml       # full corpus; record the printed timings
  make index CONFIG=configs/baseline_bm25.yaml        # second run: should finish in seconds, embeddings cache reused
  ls -lh data/processed/*/ data/processed/*/*/dense/
  ```
  Expected: `chunks.parquet`, `bm25.pkl`, and `dense/vectors.npy` + `ids.json`; the vectors file is roughly `n_chunks × 768 × 4` bytes (check: compute it from the report's chunk count). `test_build.py` runs on the fixture corpus with `FakeEmbedder`: all files exist; a second run makes zero embedder calls; the dense and BM25 index ids are identical and in the same order; changing `overlap` creates a different `<chunk-hash>` folder.
- **Common pitfalls.** Embedding cache directory not including the embedder name (two embedders overwrite each other); building BM25 from a different chunk order than the dense ids; running the full index with the laptop on battery and in the foreground (use `make index`, which sets `taskpolicy -b`; if Ollama is also loaded with the 4B answer model, the Mac will be slow, so run `ollama stop qwen3.5-4b` first); an interrupted embedding run leaving a half-written cache (the atomic write from 1.3 prevents this, so check it works).

---

### Step 1.6: Dense and BM25 retrievers (`src/rag/retrieval/base.py`, `dense.py`, `sparse.py`)

- **Goal:** one interface, `retrieve(query, k) -> list[ScoredChunk]`, with a dense and a BM25 implementation.
- **Why:** this interface is what Phase 2's harness, Phase 3's hybrid/rerank/HyDE wrappers and Phase 8's MCP server all call. Keep it small and boring.
- **Mode:** YOU WRITE. AI MAY WRITE `build_retriever`.
- **Files:** `src/rag/retrieval/base.py`, `dense.py`, `sparse.py`, `tests/test_retrievers.py`.
- **Instructions.**
  - `Retriever` protocol: `retrieve(self, query: str, k: int) -> list[ScoredChunk]` (best first), plus a `name` attribute (`"dense"` or `"bm25"`).
  - `DenseRetriever(embedder, index, store)`: `vec = embedder.embed_queries([query])[0]`; `hits = index.search(vec, k)`; return `ScoredChunk(chunk=store.get(id), score=score, retriever="dense")`.
  - `BM25Retriever(index, store)`: same, using `index.search(query, k)` and `retriever="bm25"`.
  - `build_retriever(config: PipelineConfig, settings: Settings, client=None) -> Retriever`: reads the config, locates `data/processed/<chunk-hash>/`, loads the `ChunkStore` and the right index, constructs the `OllamaEmbedder` for dense. A missing index raises a clear error that says to run `rag index <config>`.
  - Scores of the two retrievers are **not comparable** (cosine in [-1, 1] vs BM25 unbounded). Put a one-line comment saying so; it is the reason Phase 3 fuses by rank (RRF), not by score.
- **Hints for the tutor.** Ask: "Why must a Phase 3 hybrid retriever not add a cosine score to a BM25 score?" Ask why `retrieve` takes the query string, not a vector (so every retriever, including HyDE and rerankers, shares one signature).
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_retrievers.py -q
  uv run python - <<'EOF'
  from rag.config import load_config
  from rag.settings import get_settings
  from rag.retrieval.base import build_retriever
  for cfg in ("configs/baseline_dense.yaml", "configs/baseline_bm25.yaml"):
      r = build_retriever(load_config(cfg), get_settings())
      for h in r.retrieve("What is retrieval-augmented generation?", 3):
          print(r.name, round(h.score, 3), h.chunk.paper_id, h.chunk.page_start, h.chunk.text[:80].replace("\n", " "))
  EOF
  ```
  Tests (fixtures, `FakeEmbedder` for dense): a BM25 query containing a distinctive fixture fact returns the right paper first; dense retriever returns `k` `ScoredChunk`s with `retriever == "dense"`; `k` greater than corpus size is fine; the returned chunk text matches the store.
- **Common pitfalls.** Loading the whole index inside every `retrieve` call (load once in the constructor); `FakeEmbedder` vectors are hash-derived, so a dense test can only assert *shape and plumbing*, not semantic ranking; forgetting that the query needs the `search_query:` prefix (use `embed_queries`, never `embed_documents`).

---

### Step 1.7: Answer prompt v1 (`prompts/answer_v1.txt`)

- **Goal:** the first version of the prompt that tells Qwen to answer only from numbered chunks, cite in a fixed form, refuse with a fixed sentence, and stay short.
- **Why:** the prompt is half of generation quality and the contract between the model and your parsers. Versioned prompt files make every score traceable to an exact prompt (Phase 2 logs the prompt version).
- **Mode:** YOU WRITE (it is short and you should own the wording); the tutor reviews it against the checklist.
- **Files:** `prompts/answer_v1.txt`.
- **Instructions.** One file holding both a system part and a user part, separated by a line containing only `---USER---`. Placeholders `{chunks}` and `{question}` are replaced with `str.replace` (never `str.format`). Content requirements (from the design):
  - Answer **only** from the numbered chunks below; do not use outside knowledge.
  - Cite every claim as `[<paper_id>, p. <page>]` using the paper id and a page from the header of the chunk you used; several citations may be combined as `[a, p. 3; b, p. 5]`. Do not cite a paper or page that is not shown. (Because a chunk can span two pages, tell the model to cite a page from the range shown for that chunk.)
  - If the chunks do not contain the answer, reply with exactly: `The provided papers do not contain the answer.` and nothing else.
  - Keep the answer under 200 words.
  - Each chunk is rendered by code as (the generator builds this block; the prompt only documents it):
    ```text
    [1] paper: 2610.01234v1 | title: <title> | section: <section> | pages: 3-4
    <chunk text>
    ```
    (single-page chunks print `pages: 3`).
  - Layout: rules first, then `Chunks:` and the chunk block, then `Question: {question}` last (see "lost in the middle" in the primer), then `Answer:`.
  - Never edit this file after it has produced results you rely on; improvements go in `answer_v2.txt` and a new config.
  - Keep it short (under about 250 tokens). Small models follow short, concrete rules better than long ones; put the refusal rule in its own line.
- **Hints for the tutor.** Review the learner's wording for ambiguity ("cite sources" is vague; the exact bracket form is not). Ask: "Which instruction would a 4B model most likely ignore, and how would you notice?" (Typically the refusal rule and the word limit.) Explain why the exact refusal sentence is quoted (code compares to it) and why the answer comes after the question.
- **Acceptance check.** `grep -c "The provided papers do not contain the answer." prompts/answer_v1.txt` prints at least 1, and the file contains exactly one `---USER---` line, one `{chunks}` and one `{question}`. Final acceptance happens with the generator in 1.8 and the pipeline in 1.9.
- **Common pitfalls.** Curly braces in the template other than the two placeholders; telling the model to "cite page numbers" without stating the format; contradicting yourself (answer in under 200 words but "explain in detail"); including an example answer that the model then copies verbatim.

---

### Step 1.8: Generator and citation parsing (`src/rag/generation/generator.py`, `citations.py`)

- **Goal:** build the prompt from the top-n chunks, call the answer model, and parse the reply into text, citations and a refusal flag.
- **Why:** this is the model-facing half of the system. Citations and refusals are checked by code, not by the judge, so the parser must be right and strict.
- **Mode:** YOU WRITE `citations.py` and `generator.py`.
- **Files:** `src/rag/generation/citations.py`, `src/rag/generation/generator.py`, `tests/test_citations.py`, `tests/test_generator.py`.
- **Instructions.**

  **`citations.py`**
  - `REFUSAL = "The provided papers do not contain the answer."`
  - `parse_citations(text: str) -> list[Citation]`:
    - Find every bracket group (`\[[^\[\]]*\]`).
    - Split a group's content on `;`.
    - Each part must match `^\s*(\d{4}\.\d{4,5}v\d+)\s*,\s*p\.\s*(\d+)\s*$` (versioned arXiv id, comma, `p.`, integer page). Parts that don't match are ignored (and, optionally, counted by a separate function `count_malformed`).
    - Return citations in order of first appearance, with duplicates removed.
  - `is_refusal(text: str) -> bool`: normalise both strings (lowercase, remove punctuation, collapse whitespace, strip) and test **equality** with the normalised `REFUSAL`. A reply that refuses and then adds anything else is not counted; those are the "paraphrased or extended refusals" Phase 2 reviews. (Try `startswith` as an experiment; record what it changes.)
  - `check_grounding(citations: list[Citation], context: list[Chunk]) -> tuple[list[Citation], list[Citation]]`: returns `(grounded, ungrounded)`, where a citation is grounded if some chunk in `context` has the same `paper_id` and `page_start <= page <= page_end`. This is an addition beyond the design; it is cheap and it shows hallucinated citations in `rag ask` output.

  **`generator.py`**
  - `Generator(client: ChatClient, prompt_path_or_text, model: str, top_n: int, max_tokens: int, titles: Mapping[str, str])`.
  - `render_chunks(chunks) -> str` builds the numbered block shown in 1.7 (1-based numbering, best first). Title from `titles[paper_id]`.
  - `build_messages(question, chunks) -> list[dict]`: split the template on `---USER---`; system message = first part, user message = second part with `{chunks}` and `{question}` replaced via `str.replace`. Replace `{chunks}` **last**, so a paper that contains the literal text `{question}` can't inject into the template (an easy habit that matters again in Phase 9).
  - `generate(question, retrieved: list[ScoredChunk]) -> GenerationResult` (a small dataclass): takes `retrieved[:top_n]` as the context, calls `client.chat(messages, model=..., max_tokens=...)`, then `parse_citations`, `is_refusal`. Returns the `ChatResult`, citations, refused flag, and the context chunks.
  - Warn (log) if `prompt_tokens` exceeds 90% of the context length (the client already does; don't duplicate, but do not swallow it).
- **Hints for the tutor.**
  - Talk through the citation grammar: why `v1` is required (the lock pins versions), why `p.` (so `[2610.01234v1, 3]` is rejected and you find out the prompt is being ignored).
  - Misconception: "if the citation parses, it is correct". Show a grounded-but-wrong example and an ungrounded example. Check: "Can code alone tell whether the cited page supports the claim?" (No; that is what Phase 2's citation-accuracy grader is for.)
  - Ask why refusal uses equality, and what would be lost with a looser rule (false refusals when the model quotes the sentence while still answering).
  - Explain `str.replace` vs `str.format` with a LaTeX example such as `\frac{a}{b}`.
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_citations.py tests/test_generator.py -q
  ```
  Citation tests must include: a single citation; a grouped citation `[2610.01234v1, p. 3; 2611.00002v2, p. 5]`; the same citation twice (deduplicated); a citation inside a sentence (`... as shown [2610.01234v1, p. 3].`); malformed forms that are ignored (`[2610.01234, p. 3]` no version, `[2610.01234v1]` no page, `[2610.01234v1, page 3]`, `[1]`, empty brackets, nested brackets); text with no citations; refusal detection with different case and trailing punctuation, and the non-refusal `The provided papers do not contain the answer, but ...`; `check_grounding` with a page inside and outside a chunk's range. Generator tests with `FakeLLM`: the messages contain all `top_n` chunks and none beyond; the chunk text appears verbatim; the question is in the user message; a chunk whose text contains `{question}` and `{chunks}` doesn't break rendering; a reply with `<think>` text is handled by the client (Phase 0 test) and parsed correctly here.
- **Common pitfalls.** A regex that requires exactly one citation per bracket; greedy `.*` matching across brackets; accepting any digits as an id (so `[1, p. 2]` list markers count as citations); mutating the retrieved list when slicing for `top_n`; not preserving rank order in the prompt; a title containing `---USER---`.

---

### Step 1.9: Pipeline (`src/rag/pipeline.py`)

- **Goal:** `RetrieveThenGenerate.answer(question) -> Answer` and `build_pipeline(config_path)`.
- **Why:** this is the interface the evaluation harness (Phase 2) and the agent (Phase 7) depend on. Every `Answer` field must be filled correctly because metrics read them.
- **Mode:** YOU WRITE `RetrieveThenGenerate`. AI MAY WRITE `build_pipeline` wiring and the `rag ask` CLI command.
- **Files:** `src/rag/pipeline.py`, `tests/test_pipeline.py`; `rag ask` in `src/rag/cli.py`.
- **Instructions.**
  - `class Pipeline(Protocol): def answer(self, question: str) -> Answer: ...`.
  - `RetrieveThenGenerate(retriever, generator, k, top_n, config_hash)`. `answer`:
    1. Start a timer. `retrieved = retriever.retrieve(question, k)` (k = 20).
    2. `gen = generator.generate(question, retrieved)` (sends the first `top_n` = 5).
    3. Fill `Answer`: `question`, `text` (the model reply with thinking already stripped), `citations`, `refused`, `retrieved` (all 20 as returned), `context_ids` (ids of the 5 chunks sent), `latency_ms` (total, including retrieval), `prompt_tokens`, `completion_tokens`, `config_hash`.
  - `build_pipeline(config_path) -> Pipeline`: `load_config`, `get_settings`, `LLMClient`, `build_retriever`, titles from the documents file (`{paper.id: paper.title}`), `Generator`, `config_hash(cfg)`.
  - `rag ask [--config C] QUESTION`: default config `configs/baseline_dense.yaml`; prints the answer text, then the citations (marking any ungrounded with `!`), then the 5 context chunk ids with paper id and pages, then latency and token counts.
- **Hints for the tutor.** Ask: "Why does `Answer` keep all 20 retrieved chunks when only 5 reach the model?" (Phase 2's retrieval metrics read the 20.) Ask what the pipeline should do when retrieval returns nothing (BM25 with a stop-words-only query): make a decision (send an empty context and let the model refuse, or return a refusal directly) and write the test for it.
- **Acceptance check.**
  ```bash
  uv run pytest tests/test_pipeline.py -q
  uv run rag ask "What are the main approaches to reranking in retrieval-augmented generation?"
  uv run rag ask --config configs/baseline_bm25.yaml "<a question whose answer you know from a paper>"
  uv run rag ask "What is the capital of France?"        # should refuse (or you have found a failure to record)
  ```
  The answer to a real question has at least one citation, in the right form, that is grounded in the five chunks shown; latency is printed. Tests with `FakeLLM` and a fixture index: every `Answer` field is filled; `len(retrieved) == k` (or the corpus size); `context_ids` equals the first `top_n` ids of `retrieved`; a scripted refusal sets `refused`; a scripted reply with two citations parses to two; `config_hash` equals `config_hash(cfg)`.
- **Common pitfalls.** Latency measured only around the model call; `context_ids` computed from a re-sorted list; mutable default arguments; building the pipeline (loading indexes) on every call instead of once; Ollama has the embedding model and answer model both loaded: with `OLLAMA_MAX_LOADED_MODELS=1` they swap in and out per question, so the first `rag ask` after a swap is slow (the small embedding model is cheap to reload, but it is worth knowing why latency varies; record cold and warm latency separately in the report).

---

### Step 1.10: Baseline configs and `eval.yaml`

- **Goal:** `configs/baseline_dense.yaml`, `configs/baseline_bm25.yaml`, `configs/eval.yaml` exactly as the design specifies.
- **Why:** configs are the experiment record: their hash names every output folder and MLflow run in Phase 2 onwards. The two baselines differ only in `retriever.kind`.
- **Mode:** AI MAY WRITE. Read them and compare with the design (step 1.10) field by field.
- **Files:** `configs/baseline_dense.yaml`, `configs/baseline_bm25.yaml`, `configs/eval.yaml`.
- **Instructions.** Both baseline files:
  ```yaml
  chunker:   {kind: fixed, size: 512, overlap: 64, tokenizer: assets/tokenizers/nomic-embed-text-v1.5.json}
  embedder:  {kind: ollama, model: nomic-embed-text}
  retriever: {kind: dense, k: 20}          # bm25 in the other file
  generator: {prompt: answer_v1, model: qwen3.5-4b, top_n: 5, max_tokens: 1024}
  ```
  (use `qwen3.5:4b` as the model name if you used the `ollama pull` fallback in Phase 0). `configs/eval.yaml` holds the Phase 2 fields: `qgen_model` (the 8 to 9B candidate you pull first; leave a clear placeholder and a comment if not yet pulled, because the file must load), `judge_candidates` (2 to 3 models of at most 9B at 4-bit, at least one not from the Qwen family), `judge_model: null`, `qgen_prompt_version: v1`, `judge_prompt_version: v1`, `seed: 0`. Model names for the Phase 2 candidates are decided in Phase 2: check: `ollama list` and the Ollama library page, don't guess names now. If you don't want to decide now, write the file with the fields and a TODO value that `EvalConfig` accepts, and fix it at the start of Phase 2.
- **Hints for the tutor.** Ask: "Which of these fields changes the chunk hash, and which only change the config hash?" Remind that unknown keys are rejected, so a typo fails at load.
- **Acceptance check.**
  ```bash
  uv run python - <<'EOF'
  from rag.config import load_config, config_hash, chunk_config_hash
  a = load_config("configs/baseline_dense.yaml"); b = load_config("configs/baseline_bm25.yaml")
  print(config_hash(a), config_hash(b), chunk_config_hash(a) == chunk_config_hash(b))
  EOF
  ```
  Prints two different config hashes and `True`. The `EvalConfig` loads from `eval.yaml` without error.
- **Common pitfalls.** Tab characters or a typo (`overlaps`) in YAML; paths that only work from a different working directory (paths are relative to the repo root; run from there); putting model names in `.env`.

---

### Step 1.12: Test gap-filling and coverage

- **Goal:** the design's required test list is complete, CI is green and coverage stays at or above 80%.
- **Why:** these tests are your safety net for Phases 2 and 3, where you will refactor the same code. They also encode your understanding (hand calculations).
- **Mode:** mixed. YOU WRITE the assertions for parse, chunking, BM25, NumPy index and citations (you wrote most as you went). AI MAY WRITE missing boilerplate and fixtures plumbing.
- **Files:** `tests/test_parse.py`, `test_chunking.py`, `test_bm25.py`, `test_numpy_index.py`, `test_citations.py`, `test_pipeline.py`, `test_build.py` (plus `test_embedding_cache.py`, `test_retrievers.py`, `test_generator.py` from the steps above).
- **Instructions.** Make sure each file covers the design's list:
  - **Parse:** footers with changing page numbers removed; references dropped; headings found by font size and by numbering.
  - **Chunking:** text preserves original case; windows step by `size − overlap`; page ranges correct across page breaks.
  - **BM25:** scores match a hand calculation on a three-document corpus (and H2).
  - **NumPy index:** results match a brute-force sort; `k` larger than the number of rows works (and H1).
  - **Citations:** grouped, versioned, malformed; refusal detection.
  - **Pipeline:** all `Answer` fields filled (with fakes).
  - **Build:** a second run reuses the cache.
  Then run the full suite as CI does, and add one end-to-end test that runs ingest (fixture PDFs), chunk, index (with `FakeEmbedder`), BM25 retrieve and `RetrieveThenGenerate` with `FakeLLM`, in under a few seconds.
- **Hints for the tutor.** Mutation exercise: the tutor proposes five small bugs (change `1 +` out of the IDF; change `stride` to `size`; swap `offsets[e-1][1]` for `offsets[e][0]`; remove the digit-to-`#` step; make `check_grounding` ignore pages). The learner applies each, confirms a test fails, and reverts. Any bug that no test catches means a missing test.
- **Acceptance check.**
  ```bash
  uv run ruff check && uv run ruff format --check
  uv run pytest --cov=src/rag --cov-fail-under=80 -q
  git push && gh run list --limit 1        # CI green on Ubuntu (check: gh CLI authenticated)
  ```
- **Common pitfalls.** Tests that read `data/` (real corpus) so CI fails; tests that depend on a running Ollama; asserting exact floating-point equality; relying on `os.getcwd()` instead of `tmp_settings`; macOS-only path assumptions (Ubuntu CI is case-sensitive).

---

### Step 1.13: Phase report and 10-paper parse spot check (`reports/phase1.md`)

- **Goal:** `reports/phase1.md` with what you built, 10 example answers, failure cases, a parse-quality spot check on 10 papers, and index build times. Qualitative only.
- **Why:** rule 3 (write it down). The spot check is also your only defence against a bad parse silently capping every later score; the failures you document here are exactly what Phase 3's table and section work will target.
- **Mode:** you write the report. AI MAY WRITE a small helper to print a page (`scripts/show_page.py`) if you want one.
- **Files:** `reports/phase1.md`, `notes/phase1-questions.md` (your 10 questions, see below), optional `notes/phase1-experiments.md`.
- **Instructions.**

  **A. The 10-paper parse spot check.** Choose 10 papers, not at random only: pick 3 you know are two-column (most are), 3 with large result tables, 2 with heavy math, 2 chosen by `random.Random(0).sample(range(150), 2)`. For each, open the PDF and your parsed text side by side at three pages (page 1, a middle page, a page with a table or figure). A helper:
  ```bash
  uv run python - <<'EOF'
  import json, sys
  pid, pg = "<paper id>", 3
  for l in open("data/processed/documents-p1.jsonl"):
      d = json.loads(l)
      if d["paper"]["id"] == pid:
          p = d["pages"][pg-1]; print(p["section"], "\n", p["text"])
  EOF
  open data/raw/<paper id>.pdf
  ```
  Score each paper 0 (broken), 1 (minor issues), 2 (clean) for: reading order, header/footer removal, hyphenation and ligatures, heading detection, reference cut, tables, equations. Record one line of evidence for every score below 2 (paste a 1 to 3 line excerpt). Also report: papers whose parse has no `References` heading found, papers with unusually few characters per page (a possible scanned or figure-heavy PDF), and total characters. Decide, in writing, whether the parse is good enough to proceed, and list the 3 worst problems ranked by how much they would hurt retrieval.

  **B. Ten example answers.** Write 10 questions yourself, by reading the papers (not by asking a model): 4 single-fact, 2 table/number, 2 comparing two papers, 2 the papers cannot answer (on topic but absent, such as a method that no paper in the corpus covers). Keep them in `notes/phase1-questions.md` with, for each, your own reference answer, the paper id, page and a verbatim quote of at most 50 words from the page. (Phase 2 splits the papers into evaluation and training sets afterwards; when you reuse these as hand questions there, keep only the ones whose paper is an evaluation paper and rewrite the others.) This costs 20 extra minutes now and saves time in Phase 2, where you must write 50 hand questions before seeing any generated ones. Run all 10 through both baselines (`rag ask --config ...`). For each answer record: the answer text; retrieved paper ids and pages for the top 5; whether the evidence page was among the 5 (yes/no, by eye); whether citations parsed and were grounded; whether it refused. Classify each result as one of: correct and cited; correct but badly cited; wrong because retrieval missed; wrong despite good retrieval; hallucinated citation; refused wrongly; answered an unanswerable question; paraphrased refusal.

  **C. Failure cases.** Pick the 3 most instructive failures and for each write: the question, what was retrieved, why you think it failed (parse, chunk boundary, dense vs lexical mismatch, prompt, model), and what you would change. These are hypotheses for Phase 3, not conclusions.

  **D. Dense vs BM25 notes.** For 5 of the questions, say which retriever put the evidence higher and why (a model name, a number, a paraphrase).

  **E. Build times.** From the `rag index` report: chunking, embedding (chunks per second), index build, total, cache-reuse time on the second run; the number of chunks; the size of `vectors.npy` and `bm25.pkl`; cold and warm `rag ask` latency.

  **Phase 1 reports no accuracy number.** If you catch yourself writing "dense is 70% accurate", delete it. With 10 questions chosen by hand you have anecdotes, and that is what this phase produces.

- **Hints for the tutor.** Push the learner to quote evidence, not impressions. Ask for each failure: "Is this a retrieval failure, a parsing failure, or a generation failure? How would you tell?" (Look at whether the evidence text is in the retrieved chunks; whether it is in the parsed text at all; whether the model ignored it.)
- **Acceptance check.** `reports/phase1.md` exists and contains the five sections above, the 10-row spot-check table with evidence excerpts for each score below 2, the 10 answers with classifications, and the timing table; `notes/phase1-questions.md` has 10 questions with quotes of at most 50 words each.
- **Common pitfalls.** Writing questions after reading the model's answer (you'll write ones it can answer); using only well-parsed papers; calling a retrieval miss a "model failure"; skipping the unanswerable questions (they are the most informative about refusal behaviour).

---

## Experiments to run and record

Phase 1 has no metrics, so these are **informal, qualitative experiments**. They teach you what the knobs do, and they feed the "failures and hypotheses" part of the report. Don't log them to MLflow and don't state results as numbers. Put configs for variants in `configs/scratch_*.yaml` (variants change one field; never edit the baselines) and write observations in `notes/phase1-experiments.md`. Use the same 10 questions from 1.13 each time.

| ID | What changes | What stays fixed | What you look at | Decision rule (qualitative) |
|---|---|---|---|---|
| E1 | Parser: `sort=True` vs `sort=False` on 3 two-column papers (and 2 single-column) | everything else | Read 5 pages of each: are sentences intact, are columns interleaved? | Keep whichever reads correctly on two-column pages. If `sort=False` wins, change the parser, bump `PARSER_VERSION` to 2 (re-ingest, re-index) and say so in the report, because it deviates from the design's `sort=True`. |
| E2 | BM25 `k1` in {0.5, 1.5, 3.0} and `b` in {0, 0.75, 1} on the H2 corpus, then on 5 real queries | corpus, chunks | Printed scores and top-5 ids | Describe in words how rankings move. Do not change the fixed parameters (k1 = 1.5, b = 0.75); this is for intuition. |
| E3 | Dense vs BM25 on the 10 questions | chunking, prompt | Which retriever puts the evidence page in the top 5 (by eye)? | A table of wins, ties, losses with one-line reasons. No percentage. |
| E4 | Chunk order in the prompt: best first (baseline) vs best last vs best at both ends | retriever, k, n | Does the answer change on the questions where evidence is rank 1 and rank 5? | Note any visible effect. A hint of a "lost in the middle" effect with 5 chunks is plausible but you can't claim it from 10 questions. |
| E5 | `top_n` in {3, 5, 8} | everything else | Answer quality, citation quality, `prompt_tokens`, latency | Report the latency cost per extra chunk. Check the prompt stays under 90% of 8,192 tokens. |
| E6 | Chunk `size` in {256, 512, 1024} (overlap 64 or 12% of size) | embedder, prompt | Chunk count, index build time, what retrieved chunks look like | Describe what you see. Phase 3 measures this properly. 1,024-token chunks times 5 is about 5,200 tokens of context: check it still fits. |
| E7 | Refusal: add a stricter line to a copy of the prompt (`answer_v2.txt`, new config) | retriever, model | How many of your 2 unanswerable questions now refuse, and do answerable ones start refusing? | Note the trade-off. Only 2 questions: this is a probe. Phase 2 measures refusal accuracy. |

---

## Checkpoint quiz

Ask these one at a time (tutor: answers are in the final subsection; don't show them before the learner answers).

1. A document has 1,000 tokens. With `size = 512` and `overlap = 64`, what are the token ranges of each chunk, and which tokens appear in two chunks?
2. You decode the token ids of a chunk instead of slicing by offsets. Name three differences in the resulting text and one downstream consequence.
3. Two embedding vectors have cosine similarity 0.8. One is rescaled to twice its length. What happens to the cosine similarity? What happens to the dot product? Why do we normalise?
4. Why does `NumpyIndex` raise on unnormalised vectors, and what would happen to rankings if it didn't?
5. The code `top = np.argpartition(-scores, k)[:k]` is written to find the top k. List two bugs or omissions in it.
6. Compute BM25's IDF for a term in 1 of 3 documents and in 3 of 3 documents (k1, b not needed). What does the second tell you about the word?
7. For BM25 with k1 = 1.5 and an average-length document, what is the term-frequency factor `tf(k1+1)/(tf+k1)` for tf = 1 and tf = 10, and what is its limit as tf grows? What does that say about keyword stuffing?
8. What does b = 0 do? Which kind of corpus makes b matter least, and is that the case here?
9. Look at this code and say what's wrong: `score = sum(idf[t] * tf * (k1 + 1) / (tf + k1) for t in query_tokens)`. (Give at least two issues relative to the design's BM25.)
10. Why can a BM25 retriever return fewer than k results, and what happens downstream in `RetrieveThenGenerate`?
11. A user asks about "ColBERTv2 latency". Which retriever is likelier to find the right chunk and why? Give a question where the other wins.
12. Why is the question placed after the chunks in the prompt? What does "lost in the middle" predict about chunk 3 of 5?
13. The model replies `... [2610.01234v1, p. 9]` but none of the five chunks came from page 9 of that paper. What is this called in your code, can the judge-free check detect it, and can it detect a grounded citation that doesn't support the claim?
14. The model answers an unanswerable question with "I could not find this in the provided text." What does `is_refusal` return, and what are the consequences for Phase 2's refusal accuracy?
15. You find two-column pages whose sentences are interleaved. Which pipeline stages are affected (list at least four), and which files must be rebuilt after fixing the parser?

### Answers (tutor only)

1. Windows: `[0, 512)`, `[448, 960)`, `[896, 1000)`. Tokens 448 to 511 are in chunks 1 and 2; tokens 896 to 959 are in chunks 2 and 3. Stride is 448; the last window is short (104 tokens) and there is no fourth chunk because the third already reaches the end.
2. `decode` returns lowercase text (uncased tokenizer), strips accents, puts spaces around punctuation (`retrieval - augmented`), may emit `[UNK]` for unknown characters (e.g. unreplaced ligatures), and loses original whitespace and newlines. Consequences: the answer model reads degraded text; Phase 2 quote matching and any later offset-based logic (parent-child chunks, highlighting in the UI) break; `char_start`/`char_end` would no longer describe real positions.
3. Cosine stays 0.8 (it depends only on the angle). The dot product doubles to 1.6 if the other is unit length, so the dot product depends on length. Normalising removes length so a dot product equals cosine, and a single matrix product gives cosine for all chunks.
4. A raw dot product on unnormalised vectors favours long vectors, so ranking would no longer be by angle; results would silently change meaning. The check turns a silent error into a loud one.
5. The k results come back in arbitrary order (they must be sorted by score afterwards); it raises if `k >= n` (cap k at n first, since `kth` must be smaller than the array length); ties are broken arbitrarily without an explicit tie-break. Any two are acceptable; the unsorted result is the key point.
6. `n=1, N=3`: `ln(1 + 2.5/1.5) = 0.9808`. `n=3`: `ln(1 + 0.5/3.5) = 0.1335`. A word in every document has almost no discriminating power and is nearly ignored (but not negative).
7. tf=1: 1·2.5/2.5 = 1.0. tf=10: 25/11.5 = 2.174. Limit: `k1 + 1 = 2.5`. Repeating a keyword gains very little after a few occurrences, so keyword stuffing doesn't scale linearly.
8. b = 0 disables length normalisation (`norm = 1`). A corpus whose documents are all nearly the same length (like fixed-size chunks) makes it matter least; here chunks are nearly equal in token count (before stop-word removal) except each paper's last chunk, and stop-word removal makes lengths vary somewhat, so b matters less than for web pages but is not zero.
9. It has no length normalisation (the denominator should be `tf + k1·(1 − b + b·|D|/avgdl)`); it iterates over `query_tokens` without de-duplicating (the design de-duplicates); `tf` is not tied to a specific document; there is no guard for terms missing from the index; and `idf[t]` must use the `ln(1 + (N−n+0.5)/(n+0.5))` form. Any two are acceptable.
10. Only documents sharing at least one non-stop-word term with the query have a nonzero score and are returned. Downstream, `retrieved` can be shorter than 20 (even empty), `context_ids` has fewer than 5 entries, and the generator must handle fewer chunks or none (decision made in step 1.9).
11. BM25: `ColBERTv2` is a rare exact token with high IDF (note: tokenised as `colbertv2`, so it matches only if written the same way). Dense may map it to generic "retrieval latency" text. Dense wins for a paraphrase ("how do systems fetch relevant passages quickly" where the paper says "retrieval").
12. The most recent text before generation is used well; the question is the thing the model must answer, so it sits right before `Answer:`. Lost in the middle predicts accuracy is lowest for information in the middle positions (chunk 3 of 5), higher at the start and end.
13. An ungrounded citation. `check_grounding` detects it (paper id and page not within any context chunk). It cannot detect a grounded citation whose passage doesn't support the claim; that needs the Phase 2 citation-accuracy grader.
14. `False` (not the exact sentence). Refusal accuracy computed by code would count it as a failure to refuse, understating refusals; Phase 2's report counts uncited non-standard answers and reviews them manually; possible fixes are a stricter prompt (answer_v2) or structured output (Future Improvements).
15. Chunks (text is wrong), embeddings (vectors encode scrambled text), BM25 (terms from different sentences co-occur), the prompt context (the model reads interleaved text), and Phase 2 evidence matching. Rebuild: bump `PARSER_VERSION` and re-run `rag ingest` (new `documents-p<v>.jsonl`), then `rag index` for each config. The chunk hash includes `PARSER_VERSION`, so the new parse gets a fresh `<chunk-hash>` folder and old chunks and embeddings are never reused; you can delete the stale folders to reclaim disk.

### Hand-calculation reference answers (tutor only; reveal after the learner shows working)

**H1.** `‖q‖ = sqrt(5) = 2.2361`. Cosines: x = 1.0000 (same direction, `q·x = 10`, `‖x‖ = 4.4721`); y = 0.7746 (`q·y = 3`, `‖y‖ = 1.7321`, `3/(2.2361·1.7321)`); z = 0.0000 (`q·z = 0`, orthogonal); w = -1.0000 (opposite direction). Ranking: x, y, z, w. The lowest possible cosine is -1 (w): the vector points exactly opposite to q. Normalised dot products give the same four numbers.

**H2.** Tokens: A = graph, neural, networks, retrieval (4); B = retrieval x3, benchmarks, neural, ranking, models (7); C = neural, ranking, graph, attention (4); D = sparse, lexical, matching (3). `avgdl = 18/4 = 4.5`, N = 4. `n(neural) = 3`, IDF = ln(1 + 1.5/3.5) = 0.3567. `n(retrieval) = 2`, IDF = ln(1 + 2.5/2.5) = ln 2 = 0.6931.
Per term: A neural 0.3754, A retrieval 0.7296; B neural 0.2853, B retrieval 1.0144 (tf = 3); C neural 0.3754.
Scores: A = 1.1051, B = 1.2997, C = 0.3754, D = 0 (not returned). B ranks first: three occurrences of "retrieval" give a TF factor of 1.4634 against 1.0526 for A, and B's length penalty (7 tokens vs avgdl 4.5) only partly cancels it, because TF saturates. With k1 = 0 the TF factor is 1 for any tf above 0 (only presence counts, so length normalisation vanishes too): A would score 0.3567 + 0.6931 = 1.0498 and B the same, a tie, because both contain both terms.

---

## Reading list

| Source | What to look for | Supports |
|---|---|---|
| Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020) | The retriever plus generator framing; what they train and what you do not; the DPR retriever they use. | Primer 1 |
| Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009) | Where TF saturation and length normalisation come from; the IDF derivation. Read sections on BM25 only. | Step 1.4 |
| Kamphuis et al., "Which BM25 Do You Mean? A Large-Scale Reproducibility Study of Scoring Variants" (2020) | The variants of BM25's IDF (including the `1 +` form), and that they rank almost identically. | Step 1.4 IDF choice |
| Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (2023, published in TACL 2024) | The U-shaped accuracy curve over position; which tasks they test. | Step 1.7, E4 |
| Hugging Face LLM Course, the "WordPiece tokenization" and "Fast tokenizers' special powers" (offset mapping) chapters | The longest-prefix algorithm; how offsets map back to the original string. | Step 1.2 |
| Wu et al., "Google's Neural Machine Translation System" (2016), WordPiece section; Devlin et al., BERT (2018) | Where WordPiece and `[CLS]`/`[SEP]` come from. Skim. | Primer 2 |
| Nussbaum et al., "Nomic Embed: Training a Reproducible Long Context Text Embedder" (2024) | The training recipe and the task prefixes. Skim the prefix and evaluation sections. | Primer 4, step 1.3 |
| Manning, Raghavan and Schütze, "Introduction to Information Retrieval", chapters 1 (inverted index) and 6 (tf-idf, vector space model) (free online) | Postings lists, cosine similarity and length normalisation in classical IR. | Primer 5 |
| Thakur et al., "BEIR" (2021) | Results table: how BM25 compares to dense models out of domain. | Primer 5 |
| PyMuPDF documentation: "Text" appendix (extraction flags, `sort`, `dict` output) | What `sort`, `TEXT_DEHYPHENATE` and the `dict` structure do exactly; check: flag names for your installed version. | Step 1.1 |
| Elastic blog, "Practical BM25" series, parts 2 and 3 (check: current URL by searching the title) | Plots of the effect of k1 and b. | Primer 5, E2 |

---

## Interview prep

Use your own numbers and examples from `reports/phase1.md` where marked. In Phase 1 your "numbers" are counts, timings and observed failures, not metrics.

1. **Explain how BM25 works and write its formula.**
   - IDF (rare terms weigh more; the `1 +` form never goes negative), TF saturation controlled by k1, length normalisation controlled by b.
   - Use your three-document worked example: "dense" was rare and decided the ranking; "retrieval" appeared everywhere and barely mattered.
   - Mention you wrote it, with an inverted index, and tested it against a hand calculation.
2. **Why store normalised vectors and use a dot product?**
   - Cosine equals dot product for unit vectors, so one matrix product scores all chunks; Euclidean and cosine rank the same on the unit sphere.
   - Your index is N × 768 float32: state your actual N and file size and the search time you observed.
3. **When would you use exact search vs an approximate index?**
   - Exact is fine at tens of thousands of vectors (a few ms per query on your Mac); approximate (HNSW) trades recall for speed at millions.
   - Say what you plan to measure when you move to Qdrant in Phase 3.
4. **How does your chunker work, and why slice by offsets?**
   - 512-token windows, stride 448, offsets from the tokenizer, original text preserved; decode would lowercase and respace.
   - Name a boundary problem you saw (a chunk starting mid-word) and the Phase 3 fix.
5. **What goes wrong when extracting text from research-paper PDFs?**
   - Two columns, ligatures, hyphenation, repeated headers and footers, tables, equations.
   - Cite your spot check: the three worst problems you found in 10 papers and how you handled each.
6. **Dense vs sparse retrieval: when does each win?**
   - Dense for paraphrase, sparse for exact names, numbers and rare terms; scores aren't comparable, so hybrid fusion uses ranks.
   - Cite one question from your 10 where each won, and why.
7. **How do you make an LLM cite its sources and refuse when it doesn't know?**
   - Numbered chunks with ids and pages in the prompt, strict output format, a fixed refusal sentence, parsing in code.
   - A citation is generated text, so you check grounding in code and plan an LLM judge (Phase 2) for support.
   - Give your observed behaviour on your two unanswerable questions.
8. **What is "lost in the middle" and how does it affect your design?**
   - Models use the start and end of long contexts better than the middle; you rank best-first, put the question last, and send only 5 chunks.
   - Be honest that you saw no clear effect with 10 questions (or what you saw), and that you'll test it properly with a metric.
9. **Why build this without a framework?**
   - You can see each failure's cause (parse vs chunk vs retrieval vs prompt); you know what every framework call hides.
   - Mention the interfaces that make later swaps cheap.
10. **How do you keep an LLM pipeline reproducible?**
    - Configs hashed to name outputs, versioned prompts, temperature 0 and seed 0, pinned corpus by SHA-256, parser versioned.
    - Mention what would invalidate a cache and how your code prevents silently reusing it.
11. **What are the limits of what you've measured so far?**
    - Ten hand-picked questions; no confidence intervals; observations are hypotheses.
    - That's why Phase 2 builds a 200-question test set, retrieval metrics, a validated judge and bootstrap intervals before any change is called an improvement.

---

## Phase report template

Copy to `reports/phase1.md` and fill in.

```markdown
# Phase 1 report: RAG from first principles

Date: <date>   Branch/commit: <hash>   Hours spent: <n>

## 1. What I built
- Components and files (one line each): parser, chunker, embedding cache, NumpyIndex, BM25Index, retrievers, prompt answer_v1, generator, citation parser, pipeline.
- Fixed parameters used (size/overlap, k, top_n, k1/b, models). Anything that deviates from the design, and why:

## 2. Build facts
| Item | Value |
|---|---|
| Documents / pages / characters | |
| Chunks (count), tokens per chunk (min / typical / last-chunk size) | |
| vectors.npy size, bm25.pkl size | |
| Chunking time / embedding time (chunks per second) / index build time | |
| Second-run time (cache reused) | |
| `rag ask` latency, cold / warm (retrieval ms, generation ms, prompt tokens, completion tokens) | |

## 3. Parse spot check (10 papers)
| Paper id | Layout | Reading order | Headers/footers | Hyphen/ligature | Headings | References cut | Tables | Equations | Notes (excerpt) |
|---|---|---|---|---|---|---|---|---|---|
(score 0/1/2 per column)
- Three worst problems, ranked by expected harm to retrieval:
- Decision: parse good enough to proceed? Yes/No, because:
- E1 outcome (sort=True vs False) and whether PARSER_VERSION changed:

## 4. Ten example answers
| # | Type | Question | Config | Evidence page in top 5? | Citations parsed / grounded | Refused? | Classification | Note |
|---|---|---|---|---|---|---|---|---|

## 5. Failure analysis
For each of 3 failures: question, what was retrieved, suspected cause (parse / chunk / retrieval / prompt / model), evidence for that cause, change to try in Phase 3.

## 6. Dense vs BM25 (qualitative)
5 examples, which retriever ranked the evidence higher and why. No percentages.

## 7. Informal experiments (E1 to E7)
One short paragraph each: what I changed, what I saw, what I will test properly later.

## 8. What surprised me

## 9. What I can and can't claim
Claims supported by what I've seen; claims I can't make without Phase 2 metrics.

## 10. Handoff to Phase 2
- Hand-written questions drafted: <n> in notes/phase1-questions.md
- Open issues and known parser defects to keep in mind when writing evidence quotes:
```

---

## "Explain every line" self-review (the roadmap's done criterion)

The roadmap says Phase 1 is done when it answers with citations and **you can explain every line**. This is how to check, with the tutor as examiner. Budget 2 hours.

**1. Inventory.** List every file you wrote (`wc -l src/rag/{corpus/parse,chunking/fixed,embedding/cache,index/numpy_index,index/bm25,index/chunk_store,index/build,retrieval/*,generation/*,pipeline}.py`). The core is probably 500 to 800 lines. You will be asked about all of it.

**2. Random function drill.** The tutor picks 6 functions at random (always including `BM25Index.search`, `FixedTokenChunker.chunk`, `NumpyIndex.search`, `parse_citations`, one of `parse_pdf`/`build_indexes`, and `RetrieveThenGenerate.answer`). For each, close the file. Explain what the function takes, what it returns, then every line in order: what it does, why it is there, what breaks if it is removed. The tutor then opens the file and checks you didn't skip or invent lines. A line you can't justify goes on a list.

**3. Trace one query end to end.** Pick the question "Which paper reports X?" from your 10. Say, without running anything, what each stage produces with approximate shapes and sizes: the query string with prefix, the 768-vector, the score vector length N, the top-20 ids, how the 5 chunks are rendered, the prompt token count, what the model returns, what `parse_citations` yields, what the `Answer` object contains, and which of those fields Phase 2 will read. Then run it with prints and compare.

**4. Numbers from memory.** Without notes, give: the BM25 formula and IDF, the worked example's three scores, H1's cosine values, the chunk window arithmetic for T = 1,000, the size of the vector matrix for your N.

**5. Break-it drills (the tutor plays the bug).** The tutor changes one thing at a time without telling you; you must find it using tests and prints. Suggested bugs: IDF without the `1 +`; stride = size; end offset `offsets[e][0]`; `embed_documents` instead of `embed_queries` in `DenseRetriever`; stop words removed from documents but not queries; `str.format` in the prompt builder; citation regex without the version; `argpartition` result not sorted; header/footer count per occurrence instead of per page. For each, say which test caught it, or write the test that would have.

**6. Rewrite from memory.** Close `bm25.py` and rewrite `BM25Index` (build, idf, search) in 30 minutes using only the formula. Compare with your original; differences are either bugs or style, and you should be able to say which.

**7. Explain it out loud in 2 minutes** as if in an interview: the pipeline from PDF to cited answer, then one thing that surprised you.

**Sign-off checklist (tutor marks each):**
- [ ] I explained 6 random functions line by line with no unexplained lines.
- [ ] I traced a query through every stage with correct shapes and sizes.
- [ ] I reproduced H1 and H2 on paper and my tests encode my own numbers.
- [ ] I found 5 of 5 injected bugs, or wrote the missing tests.
- [ ] I rewrote BM25 from memory and it passes the tests.

---

## Definition of done

- [ ] `make ingest` produces `data/processed/documents-p1.jsonl` with 150 documents; `rag ingest` runs under `taskpolicy -b`.
- [ ] `make index CONFIG=configs/baseline_dense.yaml` builds chunks, the NumPy index and `bm25.pkl`; the second baseline reuses the embedding cache; timings recorded.
- [ ] `uv run rag ask "..."` answers a real question over the corpus with parsed, grounded citations in the form `[2610.01234v1, p. 3]`, and prints the five chunk ids and latency.
- [ ] `rag ask --config configs/baseline_bm25.yaml "..."` works.
- [ ] An unanswerable question is refused with the exact sentence, or the failure is recorded in the report.
- [ ] H1 and H2 are done on paper and checked by tests with your own numbers.
- [ ] All tests pass locally and in CI on Ubuntu; coverage at least 80%; `ruff check` and `ruff format --check` clean.
- [ ] No third-party search or RAG library was used for BM25, vector search or chunking.
- [ ] `reports/phase1.md` is complete: spot check on 10 papers, 10 answers, failures, build times. No accuracy numbers.
- [ ] `notes/phase1-questions.md` contains 10 hand-written questions with evidence quotes of at most 50 words.
- [ ] Checkpoint quiz done; "explain every line" sign-off done.
- [ ] Reading done: RAG (Lewis et al.), BM25 (Robertson and Zaragoza), "Lost in the Middle", with 5-line notes each in `notes/`.
- [ ] Work merged to `main` (or a tagged commit `phase-1`).

---

## Handoff

What Phase 2 needs from Phase 1:

- **Interfaces that must not change shape:** `Retriever.retrieve(query, k) -> list[ScoredChunk]`; `Pipeline.answer(question) -> Answer` with `retrieved` (20), `context_ids` (5), `citations`, `refused`, `latency_ms`, token counts and `config_hash` all filled; `Embedder.embed_documents/embed_queries`; `VectorIndex.add/search/save/load`.
- **`rag.index.bm25.tokenize` and `load_stopwords`:** Phase 2's evidence matcher (80% word coverage over the top-k chunks of the evidence paper) must use exactly this normalisation. Don't change either after Phase 2 starts.
- **`QueryBatch`:** Phase 2 embeds all questions once before the answer model loads and passes the batch as the retriever's embedder.
- **`documents-p1.jsonl`:** Phase 2 samples passages from page text and validates evidence quotes against it. Note any parser change (and bump `PARSER_VERSION`); `rag eval check` re-validates quotes after a parse change.
- **Two baseline configs and their hashes:** `baseline_dense` and `baseline_bm25` are the first two runs Phase 2 evaluates. Record both config hashes in the report.
- **`prompts/answer_v1.txt`:** frozen. Phase 2 logs its version with every run.
- **From the report:** the known parser defects (tables, equations, two-column pages), the build and latency numbers (they set Phase 2's time budget), and the 10 hand-written questions with evidence quotes (the start of Phase 2's 50 hand questions, 10 per type, keeping only those on evaluation papers once the split exists; you'll need to write the rest before seeing generated ones).
- **Decisions to carry forward:** chosen `sort` setting and `PARSER_VERSION`; the pipeline's behaviour when retrieval returns fewer than 5 chunks; the model name used in the configs (`qwen3.5-4b` or `qwen3.5:4b`).
- **Free-tier and tool facts:** nothing in Phase 1 uses a cloud service. Your timings are Mac-only; Phase 3's Qdrant comparison will need these baselines.
