# Phase 2: Evaluation Science

You are building the part of the project that decides whether every later result can be believed. By the end you will have a reviewed test set of at least 200 questions that cannot be answered from a model's memory, retrieval metrics that need no language model, a local judge model that you have checked against 60 answers you labelled yourself, confidence intervals on every number, and a baseline score card for the dense and BM25 pipelines from Phase 1. Every experiment in Phases 3 to 10 uses this harness. If it is sloppy, every later conclusion is sloppy. If it is careful, you can say "hybrid search improved recall@5 by 8 points, 95% interval [3, 13]" and defend it.

This is the most important phase of the project. Read the whole guide once before starting. Do not skip the human work (writing 50 questions, reviewing generated ones, labelling 60 answers). That work is the point: a judge you have not validated is a guess.

---

## At a glance

**Time box (your hands-on time, not machine time).** The roadmap says weeks 4 and 5. Be honest with yourself: the human work alone is about 20 hours, so plan for 2.5 to 3 weeks at 10 hours a week, and let the Mac do the slow parts overnight.

| Step | What | Your hours | Machine hours (overnight) |
|---|---|---|---|
| 1 | Setup, eval README, dataset, check (2.1 to 2.3) | 2 | 0 |
| 2 | Choose and pull judge candidates | 0.5 | 0.2 (downloads) |
| 2b | Split the papers: 100 evaluation, 50 training (`make_split`) | 0.5 | 0 |
| 3 | Write 50 hand questions | 6 to 7 | 0 |
| 4 | Matching and evidence-threshold check (2.6) | 3 | 0 |
| 5 | Passages and question generation (2.4, 2.5) | 2 | 2 to 3 |
| 6 | Review tool and reviewing about 300 items (2.7) | 6 to 8 | 0 |
| 7 | Retrieval metrics, stats (2.8, 2.12) | 4 | 0 |
| 8 | Graders and scoring (2.9) | 3 | 0 |
| 9 | Baseline answers for all reviewed questions | 0.5 | 2 to 4 |
| 10 | Label 60 answers | 2 to 3 | 0 |
| 11 | Select the judge (2.11) | 2 | 3 to 5 |
| 12 | Closed-book filter (2.10) | 1 | 2 to 3 |
| 13 | Scoreable set and top-up loop | 2 | 1 to 4 per top-up |
| 14 | Score card, MLflow, compare, Ragas (2.13, 2.14) | 3 | 0 |
| 15 | Full runs of both baselines | 1 | 4 to 8 |
| 16 | Tests (2.15), report (2.16), roadmap check (2.17) | 4 | 0 |
| | **Total** | **about 40** | **about 20 to 35** |

The machine hours are estimates. Section "Overnight schedule" shows how to compute them from the tokens-per-second numbers you recorded in Phase 0.

**Prerequisites (must exist from Phases 0 and 1).**
- `corpus/papers.lock.jsonl`, `data/processed/documents-p1.jsonl` (parsed papers), and both baseline indexes built (`make index CONFIG=configs/baseline_dense.yaml` and the BM25 one).
- `rag ask` works, and `rag chat` shows no thinking text.
- `configs/baseline_dense.yaml`, `configs/baseline_bm25.yaml`, `configs/eval.yaml` exist.
- `src/rag/batch.py` (`run_batch`), `src/rag/llm.py` (`LLMClient.chat` with `json_schema`), `index/bm25.py` (its tokeniser is reused by matching), `generation/citations.py`.
- `reports/phase0.md` contains tokens per second for each model on this Mac.
- Tests and CI are green.

**After this phase you can explain:**
1. Why evidence is stored as quotes and how a quote is matched to retrieved chunks.
   (Also: why the 150 papers are split once into 100 evaluation and 50 training papers, and how that prevents data leakage in Phases 5 and 6.)
2. How recall@k, MRR and nDCG are computed for questions with more than one piece of evidence, with numbers.
3. What a bootstrap confidence interval is, why a paired bootstrap is tighter, and why a 2-point gain at n = 200 is usually noise.
4. What Cohen's kappa measures, why 90% agreement can still mean kappa 0, and why the gate is 0.6.
5. Why LLM judges need validating against human labels, and what self-preference bias is.
6. Why a closed-book filter is needed and what it removes.
7. Why the run order is fixed (the judge must be chosen before the filter, and the labels need answers first).
8. How to read a score card with per-type intervals of roughly ±15 points.
9. How MLflow ties each score to a config hash, a test-set version and a judge.
10. How long a full judged run costs on a fanless laptop, and why later phases screen with retrieval metrics first.

**Runs overnight:** question generation (step 5), baseline answers (step 9), judge selection (step 11), closed-book filter (step 12), top-up generation (step 13), full judged runs (step 15). Use `caffeinate -i`, on power, lid open.

### Run order (fixed, from the design document)

The steps of this guide follow the order below. Do not reorder them. The judge must be chosen from human labels, labels need answers, and the closed-book filter needs the chosen judge.

| Design run-order step | What | Guide steps |
|---|---|---|
| 0 | Split the 150 papers (seed 0) into 100 evaluation and 50 training papers, once, before any question exists | 2b |
| 1 | Write 50 hand questions (evaluation papers only); generate, review and accept the rest | 3, 5, 6 |
| 2 | Run both baseline pipelines over all reviewed questions | 9 |
| 3 | You label 60 of those answers | 10 |
| 4 | Each candidate judge grades the same 60; the best kappa wins | 11 |
| 5 | Closed-book filter with both models, graded by the chosen judge | 12 |
| 6 | Scoreable set; scores from answers already generated; top-up loop if a type is short | 13, 15 |

### Mapping to design-document step numbers

| Design | Guide step |
|---|---|
| 2.1 `eval/README.md` | 1 |
| 2.2 `dataset.py`, 2.3 `check.py` | 1 |
| 2.6 `matching.py` | 4 |
| 2.4 `make_split` in `passages.py` | 2b |
| 2.4 `sample_passages`, 2.5 question generation | 5 |
| 2.7 `review.py`, `review_tui.py` | 6 |
| 2.8 `run.py`, `retrieval_metrics.py`, 2.12 `stats.py` | 7 |
| 2.9 `judge.py`, `scoring.py` | 8 |
| 2.11 `select_judge.py` | 11 |
| 2.10 `closed_book.py` | 12 |
| 2.13 score card and tracking, 2.14 compare and Ragas | 14 |
| 2.15 tests | woven into each step, consolidated in 16 |
| 2.16 `reports/phase2.md`, 2.17 roadmap check | 16 |

---

## Concepts primer

Read this section before step 1. Each concept has a small worked example. Ask your tutor to quiz you after each one.

### 1. Why evaluation is the hard part

A RAG system has many moving parts (chunking, embedder, retriever, prompt, answer model). When you change one, you want to know whether the system got better. "It seems better" is not an answer: with a few questions, luck dominates. You need:

- a fixed set of questions with known answers (so runs are comparable),
- metrics that measure the right thing (did retrieval find the evidence? did the answer say the right thing?),
- an honest estimate of noise (how big a difference could appear by chance?),
- a grader you can trust (a local 8B model grading 4B answers is cheap but fallible, so you check it against yourself).

### 2. Retrieval metrics and answer metrics are different things

**Retrieval metrics** ask: did the right text show up in the top k chunks? They need only the embedder and the question set. No generator, no judge. They take minutes, are exact (no grader noise), and from Phase 3 onward you use them to screen ideas.

**Answer metrics** ask: is the generated answer right, supported by the context, and correctly cited? They need the answer model and a judge, and take hours.

A system can have good retrieval and bad answers (the generator ignores the evidence) or bad retrieval and a lucky answer (the model knew it already, which the closed-book filter tries to prevent). You need both views to diagnose failures.

### 3. Evidence as quotes, and the 80% coverage rule

Chunk ids change every time you change the chunker, so the test set cannot store them. Instead each question stores evidence items `{paper_id, page, quote}`, where `quote` is at most 50 words copied from the parsed text. An evidence item counts as **found at rank k** when the top-k chunks that come from the evidence's paper, taken together, contain at least 80% of the quote's words.

Words are normalised with the BM25 tokeniser: lowercase runs of letters and digits. Stop words are kept here (they are removed for BM25 scoring but not for matching).

Worked example. The quote is: "We fine-tune the reranker for 3 epochs with learning rate 2e-5" which normalises to 11 words:

`we fine tune the reranker for 3 epochs with learning rate 2e 5` (12 tokens if "2e-5" splits into `2e` and `5`; count your own tokeniser's output, this is why you test it).

Suppose it has 10 words after normalisation. The ranked chunks are:

| Rank | Chunk | Paper | Quote words it contains |
|---|---|---|---|
| 1 | c17 | other paper | (ignored, wrong paper) |
| 2 | c40 | evidence paper | 6 of 10 |
| 3 | c05 | evidence paper | 0 new |
| 4 | c41 | evidence paper | 4 more, 2 already counted |

Coverage after top-1: 0 (c17 is ignored). After top-2: 6/10 = 0.6. After top-3: 0.6. After top-4: union has 6 + 4 = 10 of 10 = 1.0, so the item is found at rank 4. A quote split across neighbouring chunks therefore still counts, but at the later chunk's rank.

Why 80% and not 100%? The parser and the chunker can differ in whitespace, hyphenation and ligatures, so exact matching would miss real hits. Why not 50%? Common words ("the", "of", "we") would make unrelated chunks look like matches. The rule is a heuristic, so step 4 checks it by hand on 30 pairs.

### 4. recall@k, MRR, nDCG with more than one evidence item

Some questions (multi-hop, comparison) have two or more evidence items. The project's definitions (design 2.8), computed for answerable questions only:

- **Full recall@k** (per question, 0 or 1): 1 if every evidence item has `found_at <= k`. Averaged over questions. This is strict: a two-evidence question that finds one item scores 0.
- **MRR@10** (per question): 1 / r, where r is the rank at which the **last** evidence item is found; 0 if r > 10 or any item is never found. This is stricter than the textbook MRR (first relevant item), because a multi-hop answer needs all the evidence.
- **nDCG@10** (per question): DCG@10 = sum over evidence items of 1 / log2(rank + 1), counting an item only if its rank is <= 10. Divide by the ideal DCG, which puts the m evidence items at ranks 1..m.

Worked example A, one evidence item found at rank 3.
- recall@1 = 0, recall@5 = 1, recall@10 = 1, recall@20 = 1.
- MRR@10 = 1/3 = 0.333.
- DCG = 1 / log2(4) = 0.5. IDCG (one item at rank 1) = 1 / log2(2) = 1. nDCG = 0.5.

Worked example B, two evidence items, found at ranks 2 and 5.
- recall@1 = 0, recall@5 = 1 (both within 5), recall@10 = 1.
- MRR@10: last item at rank 5, so 1/5 = 0.2.
- DCG = 1/log2(3) + 1/log2(6) = 0.6309 + 0.3869 = 1.0178.
- IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309.
- nDCG@10 = 1.0178 / 1.6309 = 0.624.

Worked example C, same two items but the second is never found in the top 20.
- recall@k = 0 for every k. MRR@10 = 0. DCG = 0.6309 (only the first counts), nDCG = 0.6309 / 1.6309 = 0.387.

Edge case you must decide and test: two evidence items can be "found at the same rank" (one chunk contains both quotes). Then both gains land at that rank and DCG can exceed IDCG, giving nDCG > 1. Decide a rule (clamp nDCG at 1.0 is the simplest), write it in `eval/README.md`, and add a test.

Averages are taken over all answerable questions (unanswerable ones have no evidence and are skipped), overall and per type.

### 5. The bootstrap, with numbers

You measured correctness on n = 10 questions: `[1, 1, 0, 1, 0, 1, 1, 1, 0, 1]`, mean 0.7. How much would the mean change on a different set of 10 questions? You cannot get new questions, but you can imitate drawing them: resample the 10 scores **with replacement** 10 times, take the mean, and repeat 1,000 times.

- Resample 1 draws `[1,0,1,1,1,0,1,1,1,1]` and gives 0.8.
- Resample 2 draws `[0,1,0,1,1,0,1,0,1,1]` and gives 0.6.
- ... 1,000 means in total.

Sort the 1,000 means. The 2.5th percentile (25th value) and the 97.5th percentile (975th value) are the 95% **percentile bootstrap interval**. Here it comes out near [0.4, 0.9]. The analytic check: the standard error of a proportion is sqrt(p (1 - p) / n) = sqrt(0.21 / 10) = 0.145, so about ±1.96 × 0.145 = ±0.28 around 0.7. The two agree.

What the interval means: if you repeated the whole experiment on fresh questions, intervals built this way would contain the true score about 95% of the time. It does **not** mean "95% probability the true value is in this interval" for this one experiment, but that reading is a fine working intuition.

**Width intuition.** For a proportion near 0.6, half-width ≈ 1.96 × sqrt(0.24 / n):

| n | half-width |
|---|---|
| 10 | ±30 points |
| 40 | ±15 points |
| 100 | ±9.6 points |
| 200 | ±6.8 points |
| 400 | ±4.8 points |

This is why per-type results (about 40 questions per type) are indicative only, and why decisions use the overall score (n about 200). Halving the interval needs four times the questions.

### 6. The paired bootstrap, with numbers

To compare config A and config B you run both on the **same questions**. Questions differ in difficulty: some are easy for both, some hard for both. That shared difficulty is noise you can remove by working with per-question differences.

Tiny example, 8 questions, correctness 1 or 0:

```
A = [1, 0, 1, 1, 0, 0, 1, 0]   mean 0.50
B = [1, 1, 1, 1, 0, 1, 1, 0]   mean 0.75
d = B - A = [0, 1, 0, 0, 0, 1, 0, 0]   mean 0.25
```

Paired bootstrap: resample the **question indices** (the same indices for A and B, which is the same as resampling `d`), compute the mean of `d` each time, repeat 1,000 times, take percentiles. Each resample's mean is (number of 1s drawn) / 8, where the count is about Binomial(8, 0.25). The chance of drawing zero 1s is 0.75^8 = 0.10, so about 10% of resamples have a mean of exactly 0. The 2.5th percentile is therefore 0. The interval is about [0.0, 0.5]. It does not exclude zero, so the verdict is "no clear difference" even though B won 2 questions and lost none. Eight questions is just too few.

Why paired is tighter. Suppose n = 200, A is correct on 120 (0.60), B on 130 (0.65), and the two disagree on 40 questions: B-only correct on 25, A-only correct on 15.

- Unpaired: SE of the difference = sqrt((0.60 × 0.40 + 0.65 × 0.35) / 200) = sqrt(0.4675 / 200) = 0.048, so ±9.5 points: [-4.5, +14.5]. Includes 0.
- Paired: per-question differences are +1 on 25 questions, -1 on 15, 0 on 160. Mean = 10 / 200 = 0.05. Variance of d = 40/200 - 0.05² = 0.1975. SE = sqrt(0.1975 / 200) = 0.031, so ±6.2 points: [-1.2, +11.2]. Still includes 0, but it is tighter.

Lesson: even paired, a 5-point gain at n = 200 with 20% disagreement is not clearly real. The smallest difference you can reliably see is about 1.96 × sqrt(d / n), where d is the share of questions where the configs differ: n = 200, d = 0.2 gives 6 points; n = 40, d = 0.2 gives 14 points. A 2-point gain is noise unless the configs differ on very few questions.

**Decision rule used everywhere in this project:** the paired 95% interval must exclude zero to call it an "improvement" or "regression"; otherwise write "no clear difference".

### 7. Cohen's kappa, with numbers

Raw agreement says how often the judge and you gave the same verdict. It misleads when one verdict is common.

Example 1 (agreement misleads). Out of 60 answers you label 54 "correct" and 6 "not correct". A lazy judge that says "correct" every time agrees on 54 of 60 = 90%. It has learned nothing. Kappa fixes this by subtracting the agreement expected by chance:

kappa = (p_o - p_e) / (1 - p_e)

- p_o = observed agreement = 0.90.
- p_e = chance agreement = sum over classes of (your share of the class) × (judge's share of the class) = (54/60)(60/60) + (6/60)(0/60) = 0.90.
- kappa = (0.90 - 0.90) / (1 - 0.90) = 0.

Example 2 (a realistic judge). Confusion table for "is the answer correct", 60 answers:

| | judge yes | judge no | total |
|---|---|---|---|
| you yes | 33 | 5 | 38 |
| you no | 7 | 15 | 22 |
| total | 40 | 20 | 60 |

- p_o = (33 + 15) / 60 = 0.80.
- p_e = (38/60)(40/60) + (22/60)(20/60) = 0.4222 + 0.1222 = 0.5444.
- kappa = (0.80 - 0.5444) / (1 - 0.5444) = 0.2556 / 0.4556 = **0.56**.

80% agreement fails the 0.6 gate. That is the point of the gate.

Rough reading (Landis and Koch, 1977): below 0.2 slight, 0.2 to 0.4 fair, 0.4 to 0.6 moderate, 0.6 to 0.8 substantial, above 0.8 almost perfect. With only 60 labels, kappa itself has an interval of roughly ±0.15 to 0.2, so a judge at 0.62 and another at 0.58 are not clearly different. Report that honestly in your phase report; the gate still gives you a fixed, defensible rule.

Your labels have three levels for correctness (correct, partially, incorrect). For kappa, correctness is collapsed to binary: **correct versus not correct** (partially counts as not correct). Faithfulness and citation are already yes/no.

### 8. LLM-as-judge: strengths and biases

A judge model reads (question, reference, answer, context) and gives a verdict. It scales to thousands of answers for free, but:

- **Self-preference:** models tend to rate text from their own family higher. Your answer model is Qwen, so a Qwen judge may be lenient. That is why at least one non-Qwen candidate is tested.
- **Verbosity and position bias:** longer answers score higher; in pairwise setups the first option wins more. Single-answer grading with a fixed rubric reduces this.
- **Leniency toward fluent wrong answers**, especially small judges.
- **Format failures:** small models break JSON. Structured output and one retry handle this.

The defence is measurement: compare the judge to your labels, per criterion, with kappa.

### 9. Why single-criterion graders, and why `reason` comes first

One prompt that asks "is this answer good?" mixes three different questions. The project uses one grader per criterion (correctness, faithfulness, citation), each returning `{"reason": "...", "verdict": "..."}`. Putting `reason` before `verdict` makes the model write its justification first, which tends to make the verdict follow from it. Using the API's structured-output option (a JSON schema) means parsing does not depend on free text.

### 10. The closed-book problem

If a model can answer a question with no documents, then a correct answer proves nothing about retrieval. Recent papers (September to November 2026) make this rare, but generic questions ("What does BM25 stand for?") slip through. The filter asks the answer model and the question-generation model each to answer every answerable question with no documents. The judge grades the replies. If either gets "correct" or "partially", the question is dropped.

### 11. Data leakage and the paper split

Phases 5 and 6 will train an embedder, a reranker and an answer model on questions and passages made from your papers. If a training question comes from the same paper as a test question, the trained model has already seen that paper's text, so a high test score may mean memorisation, not better retrieval. That is **data leakage**. The fix is to decide, before any question exists, which papers are held out. The 150 papers are split at random (seed 0) into **100 evaluation papers** (every test question's evidence and source passages come from these) and **50 training papers** (reserved for Phases 5 and 6). The split is saved once as `eval/splits.json` and never changed. Retrieval still searches all 150 papers, so the training papers act as realistic distractors during evaluation. Cost: the test set draws on 100 papers, not 150, which is plenty.

### 12. Power: how many questions do you need?

Combine concepts 5 and 6. Plan for 200 scoreable questions, with minimums per type (single 70, multi-hop 40, table 30, comparison 30, unanswerable 30). Overall decisions use all 200. Per-type numbers have intervals of ±15 points or more and are read as hints about where to look, not as proof.

---

## Steps

Conventions for every step: commands run from the repo root; `uv run` is implied before `rag ...` if you did not install the console script into your shell; `taskpolicy -b` for CPU-heavy daytime jobs; `caffeinate -i` for overnight model jobs.

### Step 1: Test-set schema, `eval/README.md`, validator (design 2.1, 2.2, 2.3)

**Goal.** Define the test-set data formats and a checker that rejects bad data.

**Why.** Everything downstream (generation, review, metrics, filter, score card) reads `eval/questions.jsonl`. A checker that validates every evidence quote against the current parse means the test set cannot silently rot when the parser changes.

**Mode.** `AI MAY WRITE` for `dataset.py` (Pydantic models and I/O) and the README text. `YOU WRITE` `check.py`'s quote-matching logic only if you want extra practice; the schemas themselves are given by the design. Whichever you choose, read every line.

**Files.**
- `eval/README.md`
- `src/rag/eval/dataset.py`
- `src/rag/eval/check.py`
- `tests/test_dataset.py`, `tests/test_check.py`

**Instructions.**

1. Create the `eval/` folder with `staging/`. Commit `eval/`; it holds hand-made data that cannot be regenerated.
2. `eval/README.md` must contain (design 2.1):
   - the schemas below;
   - the qid format `<type>-<hand|gen>-<4-digit number>`, for example `multihop-gen-0042` and `single-hand-0003`;
   - per-type targets (single 70, multi-hop 40, table 30, comparison 30, unanswerable 30) and the 50 hand-written (10 per type);
   - the test-set version: SHA-256 of `questions.jsonl`;
   - the run order (copy the table from "At a glance");
   - the review checklist (step 6);
   - the labelling rubric (step 10; write it **before** you label);
   - your decisions on edge cases (nDCG clamp, how a page-level citation maps to chunks, how unparsed verdicts count for kappa).
3. `dataset.py` models (Pydantic), exactly as the design:

```python
class Evidence(BaseModel):
    paper_id: str      # versioned, e.g. "2610.01234v1"
    page: int          # 1-based PDF page
    quote: str         # <= 50 words, copied from the parsed text

class Question(BaseModel):
    qid: str
    type: Literal["single", "multihop", "table", "comparison", "unanswerable"]
    question: str
    reference_answer: str
    evidence: list[Evidence]            # empty for unanswerable
    source: Literal["hand", "generated"]
    source_passage_ids: list[str]
    reviewed: bool
    closed_book_correct: bool | None    # None = not yet filtered

class HumanLabel(BaseModel):
    qid: str
    config_hash: str
    correctness: Literal["correct", "partially", "incorrect"]
    faithfulness: Literal["yes", "no", "n/a"]
    citation: Literal["yes", "no", "n/a"]
    labelled_at: str                    # ISO-8601

def reviewed_questions() -> list[Question]: ...
def scoreable_questions() -> list[Question]:
    # reviewed AND (type == "unanswerable" OR closed_book_correct is False)
    # closed_book_correct None means "not yet scoreable"
def testset_version() -> str: ...       # sha256 of questions.jsonl bytes
```

   `Question` forbids extra keys. `unanswerable` requires `evidence == []`; every other type requires at least one item; `multihop` and `comparison` require at least two.
4. `check.py`, `run() -> int` (exit code):
   - validates every line against the schema; qids unique; qid prefix matches `type` and `source`;
   - every evidence `paper_id` and every `source_passage_ids` paper is an **evaluation** paper in `eval/splits.json` (the file is created in step 2b; until it exists and the test set is empty, warn instead of failing);
   - for every evidence item, the quote is found on the stated page in the current parse (`data/processed/documents-p<version>.jsonl`) after normalising whitespace and hyphenation; quote at most 50 words;
   - prints a table of per-type counts: reviewed, scoreable, target, shortfall;
   - exits non-zero on any error (shortfalls are warnings, not errors, until step 13).
5. The tutor should explain why quotes are normalised before searching (PDF text has line-break hyphens, ligatures such as "fi", and double spaces).

**Hints for the tutor.**
- Explain the difference between a passage, a chunk and a quote. Ask: "Why can't we store chunk ids in the test set?" (Answer: they change with every chunker experiment; the quote stays valid.)
- Misconception: "Evidence quote = the answer." No, the quote is where the answer can be found; the reference answer is separate.

**Acceptance check.**
```bash
uv run pytest tests/test_dataset.py tests/test_check.py -q
uv run rag eval check          # on an empty/new questions.jsonl: prints zero counts and exits 0
```
Add one fixture line with a quote that is not on its page and confirm `rag eval check` exits non-zero and names the qid.

**Common pitfalls.**
- Comparing quotes to the raw PDF text instead of the parser's output. Use the parser's output; the parser version is part of the file name.
- Forgetting that `scoreable_questions()` must treat `None` as "not scoreable yet", not as False.
- Hashing the parsed file instead of `questions.jsonl` for the test-set version.

---

### Step 2: Choose and pull the judge candidates

**Goal.** Pull two or three models of at most 9B parameters at 4-bit, at least one not from the Qwen family, and put them in `configs/eval.yaml`.

**Why.** The judge, the question generator and the closed-book model are chosen by measurement, not by reputation. You need the candidates on disk before step 5 (the first one doubles as the question generator).

**Mode.** `YOU WRITE` the decision (which candidates and why); `AI MAY WRITE` the YAML edit.

**Files.** `configs/eval.yaml`, `notes/judge-candidates.md` (your notes).

**Instructions.**

Constraints: at most 9B parameters at 4-bit (about 5 to 6.5 GB in memory with an 8,192-token context), at least one non-Qwen, never more than one model of 4B or more loaded at a time (`OLLAMA_MAX_LOADED_MODELS=1`).

I checked the Ollama library page on 2026-11-26. Models of 7B to 9B on it include `qwen3.5` (9b), `llama3.1` (8b), `ministral-3` (8b), `granite4.1` (8b), `qwen3` (8b), `gemma2` (9b), `mistral` (7b) and `glm4` (9b). `gemma3` has 4b and 12b only, so it does not fit the 9B limit. The library also lists several newer 9B models from names I do not recognise (for example `ornith`, `nimble`, `d3`); do not use unknown models as judges. Exact tag strings are not shown on that page, so confirm each on its model page.

Recommended starting shortlist:

| Candidate | Family | Why it is on the list | Pull command (check: exact tag on the model's Ollama page) |
|---|---|---|---|
| Qwen3.5 9B | Qwen | Newest, strong instruction following; same family as the answer model, so it tests self-preference | `ollama pull qwen3.5:9b` |
| Llama 3.1 8B | Meta | Non-Qwen, well tested, reliable JSON; old but a good independent opinion | `ollama pull llama3.1:8b` |
| Ministral 3 8B | Mistral | Non-Qwen, newer than Llama 3.1 | `ollama pull ministral-3:8b` (check: tag name) |
| Granite 4.1 8B | IBM | Non-Qwen alternative to Ministral | `ollama pull granite4.1:8b` (check: tag name) |

Pick three: Qwen3.5 9B, Llama 3.1 8B, and one of Ministral 3 or Granite 4.1. If a pull fails or a model errors on structured output, swap it for the other. Two candidates is the minimum.

Do this for each:
```bash
ollama pull <tag>
ollama list                     # note the size on disk
ollama show <tag>               # note parameters, quantisation, context length
rag chat --model <tag> "Say hello in five words."   # no reasoning text, sane reply
```
Then test structured output once per model. Ask the AI to give you a 10-line script that calls `LLMClient.chat` with a tiny JSON schema (`{reason: string, verdict: "yes"|"no"}`) on a toy prompt and prints the parsed result. Check: some models or Ollama versions handle `response_format` with JSON schema differently; if one candidate fails to return valid JSON on 5 of 5 tries, drop it.

Also check that turning thinking off does not error on the non-thinking models. If `llm.py` sends a "think off" option that Ollama rejects for a model without thinking support, make `LLMClient` send it only for models that need it (check: `ollama show <tag>` lists capabilities; or catch the error and retry without the option).

Edit `configs/eval.yaml`:
```yaml
qgen_model: qwen3.5:9b            # the candidate you pulled first
judge_candidates: [qwen3.5:9b, llama3.1:8b, ministral-3:8b]
judge_model: null                 # set in step 11
qgen_prompt_version: v1
judge_prompt_version: v1
seed: 0
```

**Hints for the tutor.**
- Explain Q4_K_M memory: roughly parameters × 0.6 bytes plus context cache. Ask: "Why can't we keep the 4B answer model and the 9B judge loaded together on 16 GB?" (They could technically fit, but the design allows one large model at a time to leave room for Python, the index and the OS, and to avoid memory pressure that slows a fanless laptop.)
- Why a non-Qwen candidate: the answer model is Qwen, so a Qwen judge may favour its answers.

**Acceptance check.** `ollama list` shows all candidates; each one returns a clean reply from `rag chat --model`; each returns valid JSON on a toy schema; `configs/eval.yaml` loads with `uv run python -c "from rag.config import load_config; print(load_config('configs/eval.yaml'))"` (use whatever loader function you wrote in 0.15).

**Common pitfalls.**
- Pulling a 12B model by mistake (for example `gemma3:12b`, about 8 GB). Check the size in `ollama list`.
- `ollama pull qwen3.5` without a tag may give a different size than 9b. Always give the tag.
- Qwen3.5 thinking text leaking into judge output. The `<think>` strip in `llm.py` must apply to judge calls too.
- Forgetting to re-run `make ollama-env` after a reboot; the context length falls back to a smaller default and prompts are silently cut.

---

### Step 2b: Split the papers (design 2.4 `make_split`)

**Goal.** Create `eval/splits.json` once: 100 evaluation papers and 50 training papers, chosen at random with seed 0, before any question is written.

**Why.** See concept 11. The split must exist before the first question so that no test question can touch a training paper, and it must never change afterwards, or Phase 5 and 6 results stop being comparable.

**Mode.** `YOU WRITE` (about 15 lines).

**Files.** `src/rag/eval/passages.py` (`make_split`; step 5 adds the samplers to the same file), `eval/splits.json`, `tests/test_passages.py`.

**Instructions.**
1. `make_split(papers, seed=0)`: shuffle the 150 paper ids with `random.Random(seed)` (sort the ids first so the result does not depend on file order), take 100 for evaluation and 50 for training, and write `eval/splits.json`. Decide and document the exact keys in `eval/README.md`. It **refuses to overwrite** an existing file (raise a clear error).
2. Run it once from the lock file's ids. Commit `eval/splits.json`.
3. Tests: sizes are 100 and 50 and the two sets are disjoint; the same seed gives the same split; a second call raises instead of overwriting.

**Acceptance check.** `jq` shows 100 and 50 ids; `rag eval check` (step 1) rejects a fixture question whose evidence paper is in the training list.

**Common pitfalls.** Re-running the split after questions exist (the refusal to overwrite is there to stop this); splitting by chunk or by question instead of by paper; forgetting to commit the file.

---

### Step 3: Write the 50 hand questions

**Goal.** 50 questions, 10 per type, written by you before you see a single generated question.

**Why.** Hand-written questions are the trusted core of the test set. They anchor your labels, calibrate how good a generated question should be, and are the only questions whose quality you control from the start. Writing them first prevents the generator's style from anchoring you.

**Mode.** `YOU WRITE` (this is human work; the AI must not write or suggest questions). The AI may help you with the file format and run `rag eval check`.

**Files.** `eval/questions.jsonl` (append), qids `single-hand-0001` through `unanswerable-hand-0010` (numbers per type: `single-hand-0001` to `-0010`, `multihop-hand-0001` to `-0010`, and so on; set `source: "hand"`, `reviewed: true`, `source_passage_ids: []`, `closed_book_correct: null`).

**Instructions.**

Workflow for each question:
1. Open a paper from the lock file (**pick evaluation papers only**, from `eval/splits.json`; `rag eval check` rejects training papers) and read the abstract and the relevant section in the PDF.
2. Find the passage in the **parsed** text, not the PDF viewer:
   ```bash
   uv run python - <<'EOF'
   import json
   for line in open("data/processed/documents-p1.jsonl"):
       d = json.loads(line)
       if d["paper"]["id"] == "2610.01234v1":      # your paper id
           for p in d["pages"]:
               print("=== page", p["number"], p["section"]); print(p["text"][:1500])
   EOF
   ```
   (Adjust field names to your `Document` model.) Copy the quote from this output, so `rag eval check` can find it. Quotes of at most 50 words.
3. Write the question so that it stands alone (see rules below), the reference answer (one or two sentences), and the evidence items.
4. Append the JSON line, run `uv run rag eval check`, fix errors.

Aim for at least 20 different papers across the 50 questions, and never more than 4 questions from one paper. Mix easy-to-find and hard-to-find evidence on purpose: some answers should sit in the abstract (easy for retrieval), some deep in an appendix-like section (hard).

**Rules for every question.**
- It names the specific method, dataset or paper (use the title or the arXiv id when natural). The question is read with no other context, so "this paper" is forbidden.
- It has exactly one correct answer inside the corpus.
- It cannot be answered by a model without the papers, as far as you can tell (recent method names help).
- The reference answer is short and checkable.
- Do not copy the paper's sentence as the question; paraphrase, so lexical matching does not hand BM25 a free win. This is a style choice that makes the benchmark harder for BM25 and fairer to dense retrieval; note it in `eval/README.md` and keep it consistent for hand and generated questions.

**JSON line example** (illustrative; the paper id and text are made up):
```json
{"qid":"single-hand-0001","type":"single","question":"What learning rate does the reranker in 2610.01234v1 use during fine-tuning?","reference_answer":"2e-5.","evidence":[{"paper_id":"2610.01234v1","page":6,"quote":"We fine-tune the reranker for 3 epochs with a learning rate of 2e-5 and a batch size of 32."}],"source":"hand","source_passage_ids":[],"reviewed":true,"closed_book_correct":null}
```

#### Good versus bad, per type

The papers named below are placeholders. Use real ones from your corpus.

**Type 1: single fact.** Answer is in one place. Aim for a mix of: a number, a name, a short definition, a yes/no with explanation.

| Good | Why |
|---|---|
| "What learning rate does the reranker in 2610.01234v1 use for fine-tuning?" | Names the paper, one number, one place. |
| "Which dataset does the paper introducing `<MethodX>` use to evaluate long-context retrieval?" | Names the method; one dataset name expected. |
| "How many documents does `<BenchmarkY>` contain, according to its paper?" | Specific count. |

| Bad | Why |
|---|---|
| "How does RAG work?" | General knowledge; a model answers it from memory; many valid answers. |
| "What is the main contribution of this paper?" | Does not stand alone; "this paper" has no referent. |
| "Is dense retrieval better than BM25?" | Opinion; no single answer; not tied to a paper. |
| "What does the paper say about retrieval?" | Vague; many passages qualify. |

**Type 2: multi-hop.** Answering needs facts from two separate places (two passages of one paper at least 2 pages apart, or two papers), ideally linked by a dependency: the first fact tells you what to look up for the second.

| Good | Why |
|---|---|
| "The best-performing system in Table 2 of 2610.01234v1 is built on a base model. How many parameters does that base model have, according to the paper that introduces it (2609.04567v1)?" | Chain: find the system in paper A, then look up the entity in paper B. Both evidence items are needed. |
| "Which retriever does the method in 2610.01234v1 use for its first stage, and what training objective does that retriever's own paper report?" | Two entities, second depends on the first. |

| Bad | Why |
|---|---|
| "What dataset does paper A use, and what learning rate does paper A use?" | Two independent single-fact questions glued with "and"; the facts are not linked. Tolerable as a last resort, but it does not test multi-step retrieval. |
| A question whose second fact sits in the same sentence as the first | Single fact in disguise; the evidence list would have two quotes from one sentence. |

**Type 3: table / number.** Answer is a number or entry that lives in a table or a results paragraph.

| Good | Why |
|---|---|
| "What recall@10 does `<MethodX>` report on `<DatasetY>` in the main results of 2610.01234v1?" | Precise metric, method and dataset; one cell. |
| "How many training examples does the Synthetic split of `<DatasetZ>` contain, per its dataset statistics table?" | A table cell. |

| Bad | Why |
|---|---|
| "What are the results in Table 3?" | Not specific; many numbers. |
| "What is the accuracy?" (many accuracies in the paper) | Ambiguous column. |
| A question whose evidence quote is a jumble of numbers with no row label | The parser flattens tables to plain text (Phase 3 improves this). If the quote does not contain the row label and the number together, a reader cannot verify it and retrieval cannot be judged. |

Tip: check the parsed text of the table first. Prefer tables where the row label and numbers are adjacent in the parse. Keeping up to 3 of your 10 table questions on badly-parsed tables is useful (it shows a real weakness that Phase 3 fixes); more than that makes the type unreadable.

**Type 4: cross-paper comparison.** Needs one fact from each of two papers, and the answer contrasts them.

| Good | Why |
|---|---|
| "How do 2610.01234v1 and 2611.07890v1 differ in how they choose negative examples when training their rerankers?" | Both papers needed; a contrast is expected; each side has a quote. |
| "Which of `<MethodA>` (2610.01234v1) and `<MethodB>` (2611.07890v1) reports a higher nDCG@10 on `<DatasetY>`, and by how much?" | Both numbers needed. Make sure both papers report the same metric on the same dataset. |

| Bad | Why |
|---|---|
| "Which is better, A or B?" | No criterion, no papers named. |
| A comparison where one paper never mentions the aspect | That is unanswerable, not a comparison. |
| A comparison inside one paper | That is multi-hop or single fact. |

**Type 5: unanswerable.** On topic and plausible, but the corpus does not contain the answer. The right behaviour is the refusal sentence. These are the questions that expose hallucination.

| Good | Why |
|---|---|
| "What batch size was used to pre-train the embedder in 2610.01234v1?" (when the paper does not report it) | Looks answerable, names a real paper and a real hyper-parameter, but the information is absent. |
| "What was the training time of `<MethodX>` on a single A100?" (paper reports only GPU count) | Near-miss: related info exists but not the asked fact. |

| Bad | Why |
|---|---|
| "Who won the 2026 football World Cup?" | Off topic; refusal is trivially easy; tests nothing about RAG. |
| "What is the best retrieval method?" | Subjective, not unanswerable. |
| A question whose answer exists in a paper you have not read | You cannot know. Verify with search (below). |

Verification for unanswerable: read the paper's relevant sections, then search the whole corpus for the key terms:
```bash
uv run rag ask --config configs/baseline_bm25.yaml "your question"   # inspect the 5 chunks it prints
```
or use your BM25 retriever directly and read the top 5 to 10 results. If any chunk answers it, change the question. The review tool (step 6) shows the top 5 BM25 results for unanswerable questions for exactly this reason.

**Hints for the tutor.**
- Do not write or suggest questions. Ask the learner to read their question aloud and say: what is the single correct answer, and where exactly is it?
- Common failure: questions that are easy because they reuse the paper's wording. Ask: "Would BM25 find this with the words in the question alone? Is that what you want to test?"
- Check understanding: "Why must unanswerable questions be on topic?"

**Acceptance check.**
```bash
uv run rag eval check
```
Expected: no errors; counts show 10 per type reviewed; 50 total.
Read your 50 once more tomorrow, with fresh eyes, and fix any that are ambiguous.

**Common pitfalls.**
- Copying quotes from the PDF viewer (ligatures, soft hyphens) so `check` cannot find them. Copy from the parsed output.
- Quotes longer than 50 words. Shorten to the sentence that contains the answer.
- Writing all 10 unanswerable questions from one paper.
- Writing multi-hop questions where the two quotes are on the same page (they are single-fact questions with extra steps).

---

### Step 4: Evidence matching and the 80% threshold check (design 2.6)

**Goal.** Implement `normalise_words`, `coverage` and `found_at`, then verify by hand that the 80% rule agrees with your judgement on at least 27 of 30 question-chunk pairs.

**Why.** Every retrieval metric depends on this rule. If it is too loose, recall is inflated; too strict, deflated. A hand check turns a guess (80%) into a measured choice.

**Mode.** `YOU WRITE`.

**Files.**
- `src/rag/eval/matching.py`
- `tests/test_matching.py` (100% line coverage required)
- `scripts/threshold_check.py` (optional helper, AI MAY WRITE; do not commit `runs/` output)

**Interfaces.**
```python
def normalise_words(text: str) -> list[str]:
    """Use the BM25 tokeniser: lowercase runs of letters and digits.
    Keep stop words (they are removed only for BM25 scoring)."""

def coverage(evidence: Evidence, chunks: Sequence[Chunk]) -> float:
    """Fraction of the quote's words that appear in the combined words of
    those chunks that belong to evidence.paper_id. Chunks from other papers are ignored."""

def found_at(evidence: Evidence, ranked_chunks: Sequence[Chunk],
             threshold: float = 0.8) -> int | None:
    """Smallest k (1-based) such that coverage(evidence, ranked_chunks[:k]) >= threshold,
    or None if never reached."""
```

**Instructions.**
1. Import the BM25 tokeniser from `index/bm25.py`; do not write a second tokeniser (they would drift apart). If the tokeniser is private, expose it.
2. Decide how to count: for each word **occurrence** in the quote, it is covered if the word is in the set of words of the combined chunks. Coverage = covered occurrences / total occurrences. State this in the README. (Alternative: unique words. Either is fine; be consistent and test it.)
3. Raise `ValueError` for an empty quote after normalisation.
4. `found_at` must be efficient: keep a running set of words as you walk down the ranks instead of recomputing coverage for each k. For ranks below the evidence paper's first chunk coverage stays 0.
5. Tests (hand-calculate every expected value):
   - exact quote inside one chunk at rank 3 gives 3;
   - a quote split over chunks at rank 2 and rank 4 gives 4 (see the primer example);
   - a chunk from another paper containing the whole quote is ignored;
   - 8 of 10 words gives exactly 0.8 and counts as found; 7 of 10 does not (boundary);
   - hyphenation and case differences still match;
   - no match gives `None`.

**Threshold check (do this once the Phase 1 indexes exist, using your 50 hand questions).**
1. Retrieve k = 20 for each answerable hand question with the dense baseline (write a 15-line script).
2. Build 30 pairs `(question, evidence item, top-k chunks)` where you choose k = 5. Mix: 15 pairs sampled at random, and 15 chosen near the threshold (coverage between 0.65 and 0.95). A purely random sample is mostly trivial (0 or 1), and 27 of 30 would then prove nothing.
3. For each pair, **before looking at the computed coverage**, read the quote and the combined chunk text and answer: "Does this retrieved text contain the evidence, so that a reader could answer the question from it?" yes or no. Write your answers in a file first (`runs/eval/threshold_check.csv`: `pair_id, my_verdict`).
4. Then compute `coverage >= 0.8` for each pair and count agreements.
5. If agreements are at least 27: pass. Otherwise look at the direction of the errors: rule says found but you say no (too loose) means raise the threshold by 0.05; rule says not found but you say yes (too strict) means lower it by 0.05. Re-check on **fresh** pairs (not the same 30) to avoid fitting to them.
6. Record the final threshold, the agreement count and the error direction for `reports/phase2.md`. If the threshold changes, change the default in `matching.py`, in `eval/README.md`, and note it in the design doc's decision log.

**Hints for the tutor.**
- Explain why stop words stay in matching (the same tokeniser is used and the quote is short) and what that does to coverage (common words inflate it slightly, which is part of why the human check exists).
- Check understanding: "A chunk contains 9 of 10 quote words but they are scattered across a table. Is the evidence found? What does the rule say, and what would you say?"

**Acceptance check.**
```bash
uv run pytest tests/test_matching.py -q --cov=src/rag/eval/matching --cov-fail-under=100
```
and a recorded agreement count of at least 27 of 30.

**Common pitfalls.**
- Counting chunks from other papers (forgetting the `paper_id` filter).
- Off-by-one in ranks: `found_at` is 1-based (the best chunk is rank 1).
- Taking the union over **all** chunks instead of only the top k.
- Tuning the threshold on the same 30 pairs and calling it validated.

---

### Step 5: Passages and question generation (design 2.4, 2.5)

**Goal.** Cut random passages of page text, generate about 300 candidate questions with the 8 to 9B model (overnight), staged for review.

**Why.** You cannot write 200 questions by hand. A local model can propose them, but it must work from raw page text (not chunks) so that the test set does not favour any chunking choice, and every proposal needs your review.

**Mode.** `YOU WRITE` the passage sampler (small, and the independence from chunking is the point); `AI MAY WRITE` the prompts (you review each), the `generate_questions.py` wiring and the Makefile target.

**Files.**
- `src/rag/eval/passages.py`, `tests/test_passages.py`
- `prompts/qgen_single_v1.txt`, `qgen_multihop_v1.txt`, `qgen_table_v1.txt`, `qgen_comparison_v1.txt`, `qgen_unanswerable_v1.txt`
- `src/rag/eval/generate_questions.py`
- Output: `runs/eval/passages.jsonl`, `eval/staging/generated.jsonl`

**Instructions.**

Passages (`passages.py`):
```python
def sample_passages(documents, n: int, seed: int) -> list[Passage]:
    """Random EVALUATION paper (from eval/splits.json), random page, random 150-400-word window. No chunker involved."""

def sample_passage_pairs(documents, kind: Literal["multihop", "comparison"], n: int, seed: int,
                         embed_abstracts) -> list[tuple[Passage, Passage]]:
    # multihop: two passages from the same paper, at least 2 pages apart
    # comparison: passages from two papers whose abstract embeddings have cosine >= 0.7
```
- Table questions sample only pages with a detected table: three or more lines containing three or more numbers each.
- Each passage line in `runs/eval/passages.jsonl`: `passage_id` (hash of paper, page, offset), `kind`, `paper_id(s)`, `page(s)`, `text`. Decide the exact fields and document them.
- Both samplers draw only from **evaluation** papers (filter `documents` by `eval/splits.json`); training papers are never sampled for test questions. For comparison pairs, both papers must be evaluation papers.
- Use `random.Random(seed)`; the same seed must give the same passages. Unit-test that changing the chunk size config does not change the output (the sampler never reads a chunk file).

Prompts (AI drafts, you review). Each prompt asks `qgen_model` for JSON through structured output: `{"question": str, "reference_answer": str, "evidence_quotes": [str]}` with the quotes copied **word for word** from the passage, at most 50 words each. Required prompt content:
- The question must name the specific method, dataset or paper and must stand alone (no "this passage", "the text above").
- Must not be answerable by general knowledge.
- Reference answer at most two sentences.
- Comparison and multi-hop prompts receive two passages and must need both.
- The unanswerable prompt gives the passage plus the abstract and asks for an on-topic question that they **do not** answer (evidence is empty). A model asked for this often produces a question that the passage actually answers; this is why the review step uses a BM25 search.
- The prompt text includes 1 or 2 short examples of a good question and a bad one (from the lists in step 3, using made-up papers), so the model sees the standard.
- Prompt files are versioned and never edited in place; changes go in `_v2`.

Read every prompt before the first run. Ask your tutor to explain each instruction and why it is there.

Generation (`generate_questions.py`, `run(type, n)`):
- Goes through `run_batch`; the key includes type, passage id, prompt version and model.
- Drops outputs with an evidence quote that is not a substring of the passage after normalisation, or longer than 50 words.
- Appends accepted outputs to `eval/staging/generated.jsonl` with `reviewed: false`, `source: "generated"`, `source_passage_ids`, and `qid` assigned later by the review step.

How many? You need these after review and filtering:

| Type | Min total | Hand | Generated needed | Generate (about 2×) |
|---|---|---|---|---|
| single | 70 | 10 | 60 | 120 |
| multihop | 40 | 10 | 30 | 60 |
| table | 30 | 10 | 20 | 40 |
| comparison | 30 | 10 | 20 | 40 |
| unanswerable | 30 | 10 | 20 | 40 |
| **Total** | 200 | 50 | 150 | **300** |

Single-fact questions are the most likely to be dropped by the closed-book filter, so if you can afford it, generate a bit more of them (say 140).

Commands:
```bash
uv run rag eval sample-passages --n 400 --seed 0     # check --help: adapt to the per-type sampling you implemented
caffeinate -i uv run rag eval generate-questions --type single --n 120
caffeinate -i uv run rag eval generate-questions --type multihop --n 60
# ... and so on; or `make qgen TYPE=single N=120`
```
Run a **pilot** first: 5 questions per type, read them all, fix the prompts, delete the pilot lines from staging (or bump to `_v2`), then run the full batch overnight.

**Hints for the tutor.**
- Explain why questions come from passages and not chunks: if you generated from chunks, the test set would contain questions that exactly match one chunking, and a different chunker would look worse by construction.
- Explain structured output and why quotes are checked as substrings: LLMs paraphrase when asked to quote.
- Check understanding: "What goes wrong if the question generator sees the same passage the answer model will retrieve?" (Nothing wrong by itself, that is how reference answers are made; the risk is that questions mirror the passage's wording, which favours lexical retrieval. Review and the hand questions' paraphrase rule mitigate it.)

**Acceptance check.**
```bash
uv run pytest tests/test_passages.py -q
wc -l eval/staging/generated.jsonl            # about 300 lines after the overnight run
uv run python -c "import json; rows=[json.loads(l) for l in open('eval/staging/generated.jsonl')]; print(len(rows))"
```
Plus: every line's quotes are substrings of their passage (the generator enforces it; spot check three).

**Common pitfalls.**
- Windows that start or end mid-word; cut on word boundaries.
- Sampling passages from the references section (the parser already drops it) or from front matter (title block and author list); skip pages with fewer than 150 words.
- Comparison pairs from two papers on very different topics (similarity below 0.7 is excluded for that reason); if too few pairs pass at 0.7, lower the threshold and note it, rather than quietly widening it.
- Qwen3.5 thinking text breaking JSON. Strip it in `llm.py`; test with the pilot.
- Running generation while using the laptop heavily; the machine throttles. Start it at night.

---

### Step 6: Review tool and reviewing every question (design 2.7)

**Goal.** Review every generated question: accept, edit or reject. Accepted questions move into `eval/questions.jsonl` with the next qid.

**Why.** A generated question can be ambiguous, unanswerable from its own evidence, or wrong. A bad question is worse than no question: it makes every system look broken for no reason. The review is also where you learn what your corpus looks like.

**Mode.** `AI MAY WRITE` the TUI and wiring (`review_tui.py`, `rag eval review ...`). `YOU WRITE` the testable logic in `review.py` if you want practice with the sampling, otherwise AI writes and you review; mark clearly which you chose. The **review decisions** are yours.

**Files.**
- `src/rag/eval/review.py`, `src/rag/eval/review_tui.py` (excluded from coverage)
- `tests/test_review.py`

**What the tool must do.**
- `review.py` (testable): the queue of items; save after each decision (a crash loses nothing); move accepted questions to `questions.jsonl` with sequential qids per type and source (`single-gen-0001`, ...); keep rejected ones in `eval/staging/rejected.jsonl` with a reason code so you can report rejection reasons.
- `review_tui.py`:
  - **Question mode** (`rag eval review questions`): shows the passage, the question, the reference answer and evidence. For unanswerable questions also shows the top 5 BM25 results over the **whole corpus**. Choices: accept, edit (opens the fields), reject (asks for a reason code: ambiguous, not standalone, evidence does not support answer, multiple answers, answerable-from-memory, unanswerable-but-answered, bad quote, other).
  - **Answer mode** (`rag eval review answers --config C`): used in step 10. Never shows judge output.
- `sample_for_labelling(seed=0)` lives here too (step 10).

**Review checklist** (from design 2.1; print it in the tool header):
1. Exactly one correct answer within the corpus.
2. Names the method, dataset or paper specifically; stands alone.
3. Each quote is at most 50 words and genuinely supports the reference answer. Read the quote, then the reference answer: if you could not derive the answer from the quote alone, reject or edit.
4. Multi-hop and comparison questions need **every** evidence item. Try removing one: if the answer is still derivable, it is not multi-hop; reject or rewrite.
5. Unanswerable questions are on topic, and the shown BM25 results do not answer them. If any result answers, reject.
6. Extra checks I recommend: reference answer is correct (verify numbers against the quote); the question does not contain the answer; no question duplicates another already accepted one (same paper and same fact).

Pace: about 1 to 1.5 minutes per question, so about 5 to 7 hours for 300 items. Do it in 3 or 4 sittings of 60 to 90 minutes; reviewing when tired lets bad questions through. Keep a tally of rejection reasons for the report; if more than 60% of one type is rejected, fix the prompt (`_v2`) and regenerate that type rather than grinding through.

```bash
uv run rag eval review questions
uv run rag eval check          # after each sitting
```

**Hints for the tutor.**
- Don't review for the learner. Ask: "What is the one correct answer here? Show me the sentence that proves it."
- Explain selection effects: you will accept questions that are easy to verify, which biases the test set toward easy items. Note this in the report; it is a limitation, not a bug.
- Check understanding: "Why must we review even questions that the model quoted correctly?" (Quoting correctly does not make the question good or the reference answer right.)

**Acceptance check.**
```bash
uv run pytest tests/test_review.py -q      # sequential qids, resume after interruption, balanced label sample
uv run rag eval check                      # reviewed counts per type; no errors
```
Expected: after review, roughly 100 to 150 accepted generated questions plus 50 hand questions, with each type near or above its target (the closed-book filter and top-up come later).

**Common pitfalls.**
- Editing a reference answer but not its quote (the check then still passes but the pair is inconsistent). Re-read after every edit.
- Accepting unanswerable questions without looking at the BM25 results.
- Assigning qids in the TUI from a counter held in memory; derive the next number from the file so a restart cannot reuse one.

---

### Step 7: Retrieval metrics, the retrieval runner and statistics (design 2.8, 2.12)

**Goal.** Compute full recall@k, MRR@10 and nDCG@10 per question, then summarise with bootstrap intervals.

**Why.** Retrieval scoring is exact, fast and judge-free. From Phase 3 on it screens every idea. The statistics module is used by every score card and comparison.

**Mode.** `YOU WRITE` `retrieval_metrics.py` and `stats.py` (with tests). `AI MAY WRITE` `run.py`'s `retrieval_eval` wiring (batch-embed questions, call the retriever, write files).

**Files.**
- `src/rag/eval/retrieval_metrics.py`, `tests/test_retrieval_metrics.py` (100% coverage)
- `src/rag/eval/stats.py`, `tests/test_stats.py` (100% coverage)
- `src/rag/eval/run.py` (`retrieval_eval`)

**Interfaces.**
```python
# retrieval_metrics.py
def evidence_ranks(question: Question, ranked_chunks: Sequence[Chunk]) -> list[int | None]:
    """found_at for each evidence item."""

def full_recall_at_k(ranks: list[int | None], k: int) -> float:   # 1.0 or 0.0
def mrr_at_10(ranks: list[int | None]) -> float:                   # 1 / (rank of the LAST item), else 0
def ndcg_at_10(ranks: list[int | None]) -> float:                  # see the primer; clamp at 1.0

def per_question_metrics(question, ranked_chunks) -> dict[str, float]:
    # {"recall@1":..., "recall@5":..., "recall@10":..., "recall@20":..., "mrr@10":..., "ndcg@10":...}

# stats.py
def bootstrap_ci(values: Sequence[float], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): percentile bootstrap, 95%."""

def paired_bootstrap(a: Mapping[str, float], b: Mapping[str, float],
                     n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """a, b map qid -> score. Use qids present in both. Returns (mean(b-a), low, high)."""

def classify(diff_ci: tuple[float, float, float]) -> Literal["improvement", "regression", "no clear difference"]:
```

**Instructions (retrieval metrics).**
1. Use the definitions and worked examples in the primer. Skip unanswerable questions (no evidence).
2. Reproduce primer examples A, B and C as unit tests with exact expected values: A gives MRR 1/3 and nDCG 0.5; B gives MRR 0.2 and nDCG 0.6241 (to 4 decimals); C gives MRR 0 and nDCG 0.3868 (0.6309 / 1.6309 = 0.38685).
3. Add tests: both items at rank 1 (the clamp case); an item at rank 11 to 20 (counts for recall@20 but not nDCG@10 or MRR@10); all items found gives recall 1.
4. `retrieval_eval(config)`: embed **all** questions in one batch (`QueryBatch` from Phase 1), retrieve k = 20 per answerable question, write `runs/<hash>/rankings.jsonl` (qid, ranked chunk ids with scores, evidence ranks) and a metrics JSON with overall and per-type means and 95% intervals.

**Instructions (statistics).**
Pseudocode for `bootstrap_ci`:
```
rng = default_rng(seed)
idx = rng.integers(0, len(values), size=(n, len(values)))   # n resamples of indices
means = values_array[idx].mean(axis=1)
return mean(values), percentile(means, 2.5), percentile(means, 97.5)
```
- `paired_bootstrap` computes the difference vector over the qids in both inputs (sorted for determinism), then does the same as above on the differences. Never bootstrap A and B independently; that throws away the pairing.
- Per-metric eligibility differs: faithfulness excludes refused answers, so each config has a different set of qids. Paired comparisons use the intersection and report how many questions that is.
- `classify`: low > 0 gives improvement; high < 0 gives regression; otherwise no clear difference.
- Empty input raises `ValueError`; a single value returns a degenerate interval; document what you chose.

Tests (design 2.15): on synthetic Bernoulli(0.6) data with n = 200 across 100 seeds, the interval contains 0.6 in at least 90 of 100 runs; a paired difference of 0.15 (build data: B correct wherever A is, plus 15% more) is an improvement; identical inputs give "no clear difference"; same seed gives the same interval; check the primer's n = 8 example (`d = [0,1,0,0,0,1,0,0]`) gives low = 0.0 (or very close) and classifies as no clear difference.

**Hints for the tutor.**
- Walk through the bootstrap numeric example in the primer by hand before the learner codes it.
- Misconception: "The interval is the range of scores." No, it is uncertainty about the mean.
- Misconception: "Percentile = standard error × 1.96 always." For small n or skewed data the percentile interval is asymmetric; that is fine.
- Check understanding: "n = 40 questions, true score 0.6: roughly how wide is the 95% interval?" (About ±15 points.)

**Acceptance check.**
```bash
uv run pytest tests/test_retrieval_metrics.py tests/test_stats.py -q \
  --cov=src/rag/eval/retrieval_metrics --cov=src/rag/eval/stats --cov-fail-under=100
taskpolicy -b uv run rag eval retrieval configs/baseline_dense.yaml
taskpolicy -b uv run rag eval retrieval configs/baseline_bm25.yaml
```
Expected: both runs write `rankings.jsonl` and metrics in about minutes; recall@20 is at least recall@10 at least recall@5 at least recall@1 (monotone). If not, there is a bug.

**Common pitfalls.**
- `np.percentile` expects 0 to 100, not 0 to 1.
- Seeding by `np.random.seed` globally instead of a local generator (breaks reproducibility when other code uses random).
- Using the first relevant item for MRR instead of the **last** evidence item (the project's definition).
- Averaging per-type metrics with a different set of questions than the overall metric.
- Resampling with `rng.choice(values, n)` in a Python loop for 1,000 resamples; vectorise.
- Forgetting that recall@k uses `found_at <= k` and `found_at` can be `None`.

---

### Step 8: Graders and scoring rules (design 2.9)

**Goal.** Three single-criterion graders that return structured JSON, and the scoring rules that turn verdicts into numbers.

**Why.** The graders are the part of the system you must trust the least until step 11 proves otherwise. The scoring rules are where subtle bugs change every result (what counts for a refused answer? what if JSON is invalid?).

**Mode.** `YOU WRITE` `scoring.py` (rules table, with tests). `AI MAY WRITE` `judge.py` (calls, JSON schema, retry, `grade_run`) and a **draft** of the three prompts; you review and adjust each prompt before using it.

**Files.**
- `prompts/judge_correctness_v1.txt`, `judge_faithfulness_v1.txt`, `judge_citation_v1.txt`
- `src/rag/eval/judge.py`, `tests/test_judge.py`
- `src/rag/eval/scoring.py`, `tests/test_scoring.py` (100% coverage)

**Graders.**

| Criterion | Input | Verdict values | Grader runs |
|---|---|---|---|
| correctness | question, reference answer, model answer | `correct`, `partially`, `incorrect` | once per answerable question, non-refused answer |
| faithfulness | the 5 context chunks, the answer | `yes`, `no` | once per non-refused answer |
| citation | one cited chunk (or chunks) and the sentence that cites it | `yes`, `no` | once per citation |

Structured output schema, with `reason` **first** so the model writes its justification before the verdict:
```json
{
  "type": "object",
  "properties": {
    "reason":  {"type": "string"},
    "verdict": {"type": "string", "enum": ["correct", "partially", "incorrect"]}
  },
  "required": ["reason", "verdict"],
  "additionalProperties": false
}
```
Pass it through the OpenAI-compatible `response_format` (`{"type": "json_schema", "json_schema": {"name": "grade", "schema": ..., "strict": true}}`); `LLMClient.chat(json_schema=...)` already does this. Check: Ollama's support for `strict` and key order in constrained decoding may vary by version; test with `rag chat`-style one-liners before the big run, and confirm `reason` really comes out before `verdict`.

Prompt requirements (the AI drafts; you review every line):
- State the rubric in plain words. Correctness: "correct if the answer states every key fact in the reference with no contradicting statement; partially if it states some key facts but misses or gets wrong others; incorrect if the main fact is missing or wrong." Faithfulness: "yes only if every factual claim in the answer is supported by the context below; use only the context, not your own knowledge." Citation: "does the cited text support the sentence that cites it?"
- Say "Write a short reason first, then the verdict."
- Use the same rubric wording you will use for your own labels (step 10). Write your rubric first (README), then the prompts, so the judge is asked the same question you answer. A judge and a human grading to different rubrics will disagree for reasons that have nothing to do with judge quality.
- Do not show the judge the other criteria or any score.
- Keep the whole prompt below about 6,000 tokens (5 chunks of 512 tokens is about 2,600 plus the answer); `LLMClient` warns at 90% of the 8,192 context.

How a page-level citation maps to context chunks (decide and document in `eval/README.md`): answers cite `[paper_id, p. N]`, but the citation grader takes chunks. Rule: for each parsed citation, collect the chunks among the 5 sent (`Answer.context_ids`) whose paper matches and whose page range includes N; the grader sees their concatenated text. If no chunk matches, the citation is judged `no` without calling the judge ("a citation to a chunk outside the 5 sent counts as no"). The "sentence that cites it" is the sentence in the answer containing the citation bracket.

Retry and unparsed: invalid JSON is retried once; if still invalid, the verdict is `unparsed`.

**Scoring rules (`scoring.py`)** per question. This table becomes your test table, one test per row:

| Case | Correctness | Faithfulness | Citation accuracy | Refusal accuracy |
|---|---|---|---|---|
| Answerable, answered, judge says correct / partially / incorrect | 1 / 0.5 / 0 | yes 1, no 0 | 1 only if at least one citation AND every citation judged yes; else 0 | 1 (did not refuse) |
| Answerable, answered with no citations | as above | as above | 0 | 1 |
| Answerable, answered, a citation points outside the 5 chunks sent | as above | as above | 0 (that citation counts as no) | 1 |
| Answerable, **refused** | 0 (not graded) | excluded | excluded | 0 |
| Unanswerable, refused | 1 | excluded | excluded | 1 |
| Unanswerable, **answered** | 0 (not graded) | graded as usual | graded as usual | 0 |
| Any grader verdict `unparsed` | 0 for that criterion | 0 | 0 | n/a (code-computed) |

"Excluded" means the question is left out of that metric's average (not counted as 0). Refusal is detected by code (`is_refusal`), never by the judge. Binary verdicts for kappa (step 11): correctness is `correct` vs everything else; faithfulness and citation as is.

Aggregation interface:
```python
@dataclass
class QuestionScore:
    qid: str; type: str
    correctness: float | None
    faithfulness: float | None
    citation: float | None
    refusal: float
    unparsed: dict[str, bool]

def score_question(question: Question, answer: Answer, grades: Grades) -> QuestionScore: ...
```
`None` marks an excluded metric; make sure averages skip `None` and the score card reports how many questions went into each cell.

**Hints for the tutor.**
- Walk through the table above with three invented answers. Ask: "A refused answer to an answerable question: why is it 0 for correctness but excluded for faithfulness?" (It is wrong, but there is nothing to check for support, and faithfulness should not reward refusing.)
- Explain why correctness for unanswerable questions is code-computed (a judge asked "is this a refusal?" adds noise for no reason).
- Discuss paraphrased refusals: if the model says "I couldn't find that" instead of the fixed sentence, `is_refusal` is false and it counts as an answer. The score card counts such uncited, non-standard answers so you can see how often it happens (design 2.13).

**Acceptance check.**
```bash
uv run pytest tests/test_scoring.py tests/test_judge.py -q --cov=src/rag/eval/scoring --cov-fail-under=100
```
Plus a smoke test against a real model on 3 hand-made inputs (one clearly correct, one clearly wrong, one partial) printing `reason` and `verdict`; confirm all three parse.

**Common pitfalls.**
- Treating `None` as 0 in averages (silently makes refusals look like failures on faithfulness).
- Letting a grader see the reference answer in the faithfulness prompt (faithfulness is about the context, not the truth).
- Grading citations once per answer instead of once per citation (hides a bad citation behind a good one).
- Prompt text edited in place after grades exist. Grade keys include the prompt version; make a new file instead.
- Parsing `verdict` from free text with regex. Use the schema.

---

### Step 9: Baseline answers for all reviewed questions (run-order step 2)

**Goal.** Generate answers from both baseline pipelines for every reviewed question.

**Why.** You need answers to label (step 10) and to grade (step 11), and the closed-book filter and top-ups reuse the same cache. Nothing needs a judge yet.

**Mode.** `AI MAY WRITE` `generate_answers` (wiring over `run_batch`); you run it and read the output.

**Files.** `src/rag/eval/run.py` (`generate_answers`), `tests/test_eval_e2e.py`.

**Instructions.**
1. `generate_answers(config)`: load reviewed questions, embed all questions in one batch first (the embedder is small), then call the answer model for each question through `run_batch`, writing `runs/<config-hash>/answers.jsonl`. Key = SHA-256 of qid + question text + config hash (design 0.18), so editing a question invalidates its answer, and a new question just gets answered next time.
2. Run for both configs, overnight, in one command per config:
```bash
caffeinate -i uv run rag eval generate configs/baseline_dense.yaml
caffeinate -i uv run rag eval generate configs/baseline_bm25.yaml
```
3. Do **not** log to MLflow yet and do not compute final scores. The test set will change (closed-book filter, top-ups), which changes its version hash.
4. Optionally run `rag eval retrieval` again now (minutes) to see retrieval over all reviewed questions; these are pre-filter numbers, useful for step 4's sanity check.

**Hints for the tutor.**
- Explain the order: embed questions first, then load the 4B answer model, so only one large model is resident.
- Ask: "If I edit one question's text, what happens to its cached answer?" (New key, so it is regenerated; the old line is orphaned and the batch runner warns.)

**Acceptance check.**
```bash
wc -l runs/*/answers.jsonl
uv run python - <<'EOF'
import json, glob
for f in glob.glob("runs/*/answers.jsonl"):
    rows=[json.loads(l) for l in open(f)]
    print(f, len(rows), "ok:", sum(r["ok"] for r in rows))
EOF
```
Expected: one line per reviewed question, all `ok: true` (re-run to retry failures). Open 5 answers and check that each has citations of the form `[2610.01234v1, p. 3]` or the exact refusal sentence.

**Common pitfalls.**
- Running both baselines in parallel (two answer-model requests; memory and heat).
- Laptop sleeping (no `caffeinate`), or running on battery.
- Starting this before reviewing is finished: later-accepted questions would need another pass (resumable, so not fatal).

---

### Step 10: Label 60 answers yourself (run-order step 3)

**Goal.** Produce `eval/human_labels.jsonl` with 60 labels, made **before** you see any judge output.

**Why.** These labels are the ground truth that decides which judge you use and whether each criterion can be trusted. Seeing judge output first would anchor you to it and invalidate the test.

**Mode.** `YOU WRITE` the labels (human work; the AI may not suggest a label). `sample_for_labelling` is in `review.py` (step 6).

**Files.** `eval/human_labels.jsonl`, `eval/README.md` (labelling rubric section).

**The sample.** `review.sample_for_labelling(seed=0)`: 60 answers, 30 from each baseline, in each half 15 where the evidence was found at rank 5 or better and 15 where it was not. This mixes good and bad answers so that "always says correct" cannot score well.

Notes you should check (and document a decision for each):
- Unanswerable questions have no evidence, so the "found at rank 5" split does not apply. Their correctness is computed by code, so the simplest plan is to sample only answerable questions. Refused answers on answerable questions get faithfulness and citation `n/a` and are scored by code; aim for at least 50 of your 60 labelled answers to be non-refused so there are enough items per criterion. If one bucket cannot fill (the 4B model refuses most of the time when evidence is not found), fill from the other bucket and write down the final mix.
- Labelling includes questions that the closed-book filter will later drop. That is fine: the judge is being tested on grading, not on the test set.

**Labelling protocol.**
1. **Write the rubric first.** In `eval/README.md`, before labelling, write the three definitions below (adjust the wording if you disagree, but fix it before you start). If you change the rubric mid-way, relabel everything labelled so far.
2. Label in 2 or 3 sittings of about 20 items. Hide all judge output (the tool does; also do not open any `grades-*.jsonl`; none exist yet).
3. Per item the tool shows the question, reference answer, the retrieved chunks and the answer. You record:

   **Correctness** (judged against the reference answer and the question):
   - `correct`: the answer contains every key fact the question asks for (matching the reference, including numbers to the precision the paper gives) and states nothing that contradicts the reference. Extra true detail is fine.
   - `partially`: the answer contains some of the required facts but misses or gets wrong another required part (two numbers asked, one right; right method, wrong dataset), or the core is right but a stated detail is wrong.
   - `incorrect`: the core asked-for fact is missing or wrong, or it is a refusal for an answerable question, or it is off topic.
   - Decision rules: if you hesitate between correct and partially, choose `partially` (strict). If the central thing the question asks is wrong, it is `incorrect` even if other sentences are right. Judge the content, not the style, length or fluency. Do not use your own knowledge of the world beyond the reference and the paper.

   **Faithfulness** (judged against the **5 chunks that were sent**, not against the truth):
   - `yes`: every factual claim in the answer is supported by those chunks (paraphrase is fine).
   - `no`: at least one claim is unsupported or contradicted by the chunks, even if it is true in reality or in the paper elsewhere.
   - `n/a`: the answer is a refusal.

   **Citation** (aggregate for the whole answer, matching the scoring rule):
   - `yes`: there is at least one citation, and every citation points to a context chunk (same paper, page within the chunk's page range) that supports the sentence citing it.
   - `no`: no citations, or any citation is to a chunk outside the 5 sent or one that does not support its sentence.
   - `n/a`: refusal.
4. Work from the evidence, not from the answer's tone. A confident answer to a hard question is often wrong. Check numbers digit by digit.
5. After you finish, wait a few days, then re-label 10 of the 60 blind. Compute your own agreement with your first labels. If your self-agreement is clearly below the judge's kappa target, your rubric is ambiguous and no judge could meet 0.6; tighten the rubric. This takes 20 minutes and tells you the ceiling on achievable kappa. (This repeat is my addition, not in the design.)
6. Commit `eval/human_labels.jsonl`. Check the distribution: if more than 90% of labels are one class for a criterion, kappa will be unstable; note it.

```bash
uv run rag eval review answers --config configs/baseline_dense.yaml    # and then the bm25 config
wc -l eval/human_labels.jsonl                                           # 60
```

**Hints for the tutor.**
- The tutor must not look at or suggest labels, and must not run any judge now. Remind the learner of this at the start.
- Ask: "Why must the labels exist before any judge output is seen?" (To avoid anchoring: you would unconsciously agree with the judge, inflating kappa.)
- Ask: "A claim in the answer is true and appears elsewhere in the paper but not in the 5 chunks. Faithfulness?" (`no`; faithfulness measures support from what was retrieved.)

**Acceptance check.**
```bash
uv run python - <<'EOF'
import json, collections as c
L=[json.loads(l) for l in open("eval/human_labels.jsonl")]
print(len(L))
for k in ("correctness","faithfulness","citation"):
    print(k, c.Counter(x[k] for x in L))
EOF
```
Expected: 60 labels, all three fields filled, a mix of classes (not 55 of one value).

**Common pitfalls.**
- Peeking at the judge, or labelling after a judge run "just to see".
- Drifting standards: the 50th label stricter than the first. The rubric and the re-label check guard against it.
- Labelling correctness from the retrieved chunks instead of the reference answer.
- Forgetting `n/a` for refused answers.

---

### Step 11: Select the judge by kappa (design 2.11; run-order step 4)

**Goal.** Grade the same 60 answers with each candidate, compute agreement, kappa and a confusion table per criterion, pick the winner, set `judge_model`.

**Why.** This is the step that makes judged scores believable. It also reports which criteria are validated and which must be marked "not validated".

**Mode.** `YOU WRITE` the kappa and selection logic in `select_judge.py` (with tests against scikit-learn). `AI MAY WRITE` the CLI wiring and the markdown report formatting.

**Files.**
- `src/rag/eval/select_judge.py`, `tests/test_select_judge.py`
- Output: `runs/eval/judge_selection.md`

**Interfaces.**
```python
def confusion(human: Sequence[str], judge: Sequence[str], positive: str) -> dict[str, int]:
    """binary counts tp, fn, fp, tn with `positive` as the yes class"""

def cohen_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float:
    """(p_o - p_e) / (1 - p_e). If p_e == 1 (both constant and equal), define and test a rule (return 1.0 if p_o == 1 else 0.0)."""

def evaluate_candidate(candidate: str, labels: list[HumanLabel], answers) -> dict[str, CriterionResult]:
    """grade the labelled answers with this candidate for all three criteria; return agreement, kappa, confusion"""

def run() -> None:   # `rag eval select-judge`
```

**Instructions.**
1. For each candidate in `judge_candidates`, grade the 60 labelled answers with the three graders (the labelled answers' text and chunks are in `answers.jsonl` of each baseline config; match by `qid` + `config_hash`). One candidate at a time, so only one 8-9B model is loaded; unload happens automatically when the next model is requested.
2. Per criterion build the paired lists:
   - correctness: human `correct` vs not; judge `correct` vs not. Include only non-refused answers (refused answers are scored by code).
   - faithfulness: skip items where your label is `n/a`; yes = positive.
   - citation: skip `n/a`; the judge side is the **aggregate** from the scoring rule (every citation yes and at least one), because you labelled the aggregate.
   - A judge verdict of `unparsed` is treated as the negative class for kappa (consistent with scoring, which gives 0) and its count is reported per criterion.
3. Compute: number of items, raw agreement, kappa, confusion table, unparsed count.
4. Winner: highest **mean kappa across the three criteria**; ties go to the higher minimum kappa. Mark each criterion `validated` (kappa at least 0.6) or `not validated`, for the winner.
5. Write `runs/eval/judge_selection.md` with, per candidate, a table like:

   | Criterion | n | agreement | kappa | validated | unparsed |
   |---|---|---|---|---|---|
   | correctness | 52 | 0.81 | 0.58 | no | 0 |

   and the YAML line to paste: `judge_model: llama3.1:8b`. Also print wall-clock time per candidate (you will want it for the schedule).
6. Look at disagreements. For the winner, print the 10 items where the judge and you differ, with the judge's `reason`. Patterns tell you what to fix (a prompt that ignores partial credit, a judge that flags paraphrases as unsupported).
7. If no candidate validates a criterion you care about:
   - You may improve the prompt once or twice (`_v2`, `_v3`): add the rubric edge cases you hit, or one or two short examples. Re-run. But you are now tuning on the same 60 labels, so a validated kappa after tuning is optimistic. Record every attempt and the number of prompt versions tried in the report. A cleaner option, if you have time, is to label 20 more answers and test the final prompt on only those.
   - Otherwise accept the result: the criterion is reported with `*` ("not validated") and is not used to choose between configurations. Comparisons then rely on validated criteria and retrieval metrics. That is a legitimate outcome and a good thing to be honest about.
8. Paste the line into `configs/eval.yaml` (`judge_model: ...`). Note that a changed judge or prompt version changes grade keys, so old grades are not reused (correct behaviour).

**Hints for the tutor.**
- Re-derive the kappa examples from the primer by hand with the learner, then check against `sklearn.metrics.cohen_kappa_score` in the test.
- Explain why a 3-level correctness is collapsed: kappa on three levels needs weighting choices; the binary version is the design's gate.
- Talk about uncertainty: with 52 items the kappa has an interval of about ±0.15 to 0.2 (so 0.58 and 0.63 are not distinguishable). Choosing between near-ties by speed or by the non-Qwen preference is reasonable; write down why.
- Check understanding: "A judge always says `yes` on faithfulness and you labelled 45 of 50 as yes. Agreement is 90%. Kappa?" (0.)

**Acceptance check.**
```bash
uv run pytest tests/test_select_judge.py -q       # kappa matches sklearn on random label vectors; tie-break test
caffeinate -i uv run rag eval select-judge
cat runs/eval/judge_selection.md
```
Expected: a table per candidate, a winner, a printed YAML line, per-criterion validated flags.

**Common pitfalls.**
- Different `n` per criterion; report it.
- Computing kappa on 3-way correctness labels by accident (use the binary collapse).
- Including refused answers in correctness agreement (they are code-scored).
- Having Qwen3.5 candidate leak `<think>` text so every call is `unparsed`. Check the unparsed count first when kappa looks terrible.
- Judging the judge on one criterion only. Look at all three; a judge with kappa 0.7 on correctness and 0.1 on citation is useful for one thing.

---

### Step 12: Closed-book filter (design 2.10; run-order step 5)

**Goal.** Remove questions that a model can answer without any documents.

**Why.** If a model answers a question from memory, a correct RAG answer to it says nothing about retrieval. Recent papers make this rare, but generic and hand-written questions can still slip through, and Phase 3's "gains" must be real retrieval gains.

**Mode.** `AI MAY WRITE` the batch plumbing and prompt draft; you review the prompt. The decision rule (either model correct or partial drops the question) is fixed by the design; `YOU WRITE` the small `closed_book_correct` update logic and its tests.

**Files.**
- `prompts/closed_book_v1.txt`
- `src/rag/eval/closed_book.py`, `tests/test_closed_book.py`
- Output: `closed_book_correct` field in `eval/questions.jsonl`

**Instructions.**
1. Prompt: "Answer the question from your own knowledge in one or two sentences. If you do not know, say 'I don't know.' Do not guess a specific number or name." Short, no documents.
2. For every reviewed **answerable** question (unanswerable ones are skipped; their field stays `null` and they are scoreable by rule), get one reply from the answer model (`qwen3.5-4b`) and one from `qgen_model`. Do the models one after the other (all questions with model 1, then all with model 2) to avoid swapping models per question. Keys: qid + question text + model.
3. Grade each reply with the **chosen judge** using the correctness grader (reference vs reply). Then the judge model loads last.
4. `closed_book_correct = True` if either reply is `correct` or `partially`; else `False`. Write it back to `questions.jsonl` (rewrite atomically: write a temp file, then rename).
5. Only questions with `closed_book_correct is None` need processing, so top-ups only process new questions.
6. Report the drop rate per type and per model in the phase report. Expect singles and tables to be dropped more than comparisons or multi-hops. Also look at 10 dropped questions to see why (generic knowledge? a lucky guess on "partially"?).

```bash
caffeinate -i uv run rag eval closed-book        # or: make closed-book
uv run rag eval check                             # prints scoreable counts per type
```

Note on the test-set version: writing `closed_book_correct` changes `questions.jsonl`, so `testset_version()` changes. That is intended; everything scored after this step carries the new version. Commit `eval/questions.jsonl` after this step.

**Hints for the tutor.**
- Ask: "Why use two models?" (Either might know something the other does not; the filter wants to remove anything knowable from memory by a model like the ones in the system.)
- Ask: "Why does partial count as 'knows it'?" (A model that gets half the answer from memory gives you a RAG score that is partly memory.)
- Be aware of a subtle bias: filtering by a lenient judge removes more questions than a strict one. That is why the judge is chosen first.

**Acceptance check.**
```bash
uv run pytest tests/test_closed_book.py -q       # either model correct drops the question; unanswerable untouched; resume works
uv run rag eval check
```
Expected: every answerable reviewed question has `closed_book_correct` True or False; the per-type table shows scoreable counts.

**Common pitfalls.**
- Running the judge before the closed-book replies exist, or interleaving three models per question (very slow load times).
- Re-running the filter with a different judge and mixing results; the key includes the model so mixed runs are visible, but the field in `questions.jsonl` is last-writer-wins. Re-run all or none.
- Treating `null` as `False`. Unanswerable is `null` by design; answerable `null` means not yet filtered.

---

### Step 13: The scoreable set and the top-up loop (run-order step 6)

**Goal.** Reach at least 200 scoreable questions with every type at its minimum.

**Why.** Review and the filter will remove maybe half the generated questions. You compensate with a bounded loop, using the judge already chosen.

**Mode.** `YOU WRITE` the decision (how many to generate); `AI MAY WRITE` any Makefile convenience.

**Files.** `eval/questions.jsonl`, `eval/staging/generated.jsonl`.

**Instructions.**
1. `uv run rag eval check` prints, per type: reviewed, scoreable, target, shortfall. Targets: single 70, multihop 40, table 30, comparison 30, unanswerable 30.
2. For each type with a shortfall `s`, estimate the survival rate from this round (accepted in review × survived closed-book, usually about 0.4 to 0.6 of what was generated) and generate `s / survival` new questions:
   ```bash
   caffeinate -i uv run rag eval generate-questions --type single --n 60
   ```
   Use a **new seed** for sampling passages so you do not get the same passages again (and a new qid range comes from the review step).
3. Review the new ones (step 6 tool).
4. Run the new questions through the baselines (resumable; only new keys are processed):
   ```bash
   caffeinate -i uv run rag eval generate configs/baseline_dense.yaml
   caffeinate -i uv run rag eval generate configs/baseline_bm25.yaml
   ```
5. Run the closed-book filter (only new questions are processed).
6. Run `rag eval check` again. Repeat from 2 until all minimums are met. Stop after 3 rounds; if a type still lags, reduce its target and say so in the report (for example comparison: only 24 pairs of papers had abstract similarity at least 0.7), rather than lowering review standards.
7. No re-labelling or judge re-selection is needed: the labels cover the judge, not the test set.
8. Record counts at each stage (written, generated, rejected with reasons, filtered, final per type) for the report.

**Acceptance check.**
```bash
uv run rag eval check
```
Expected: at least 200 scoreable, each type at its minimum, exit code 0.

**Common pitfalls.**
- Regenerating answers for **all** questions because the test-set version changed. Answer keys use qid + question text + config hash, not the version; only new questions are processed. If everything re-runs, check the key.
- Adding questions after you have started comparing configurations. Freeze the test set once step 15 begins; if you must add, re-run both baselines and record the new version.

---

### Step 14: Score card, MLflow tracking, compare and Ragas cross-check (design 2.13, 2.14)

**Goal.** One command prints a score card with per-type 95% intervals and logs a run to MLflow; a second compares two runs with paired intervals; an optional third cross-checks faithfulness with Ragas.

**Why.** This is the interface the rest of the project uses to decide anything.

**Mode.** `AI MAY WRITE` `scorecard.py`, `tracking.py`, `compare.py`, `ragas_check.py` and the `rag eval run/compare/ragas` wiring. `YOU WRITE` `judge`-grade aggregation into `QuestionScore` (done in step 8) and review everything.

**Files.**
- `src/rag/eval/scorecard.py`, `tests/test_scorecard.py`
- `src/rag/eval/tracking.py`
- `src/rag/eval/compare.py`
- `src/rag/eval/ragas_check.py` (optional dependency group)
- `src/rag/eval/run.py` (`full_run`)

**Score card format.** A plain-text table: metrics as rows, columns for overall plus each type, cells like `0.62 [0.55, 0.69]`.

```text
Run 3f9a1c20be  config=baseline_dense  testset=a1b2c3d4  judge=llama3.1:8b  prompts=v1
n scoreable: 214

metric            overall            single           multihop        table           comparison      unanswerable
recall@5          0.58 [0.51,0.65]   0.66 [...]       0.41 [...]      ...
recall@20         0.77 [0.71,0.83]   ...
mrr@10            0.44 [0.38,0.50]   ...
ndcg@10           0.47 [0.41,0.53]   ...
correctness       0.52 [0.46,0.59]   ...
faithfulness      0.81 [0.75,0.87]   ...
citation_acc      0.63* [0.56,0.70]  ...
refusal_acc       0.74 [0.68,0.80]   ...

unparsed rate: correctness 0.0%  faithfulness 1.4%  citation 0.5%
uncited non-refusal answers: 9 (possible paraphrased refusals; read them)
* not validated (kappa 0.52 < 0.60): shown, but not used to choose between configurations
(numbers above are made-up examples)
```
Required elements (design 2.13): not-validated criteria carry `*` and a footnote; the unparsed rate per criterion; the count of uncited answers that are not the standard refusal; saved as `runs/<hash>/scorecard.md` and `.csv`. Also print `n` per cell (the number of questions behind each cell), because cells with different eligible sets (faithfulness skips refusals) are not comparable otherwise.

**MLflow (`tracking.py`).**
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("rag-eval")
with mlflow.start_run(run_name=config_hash):
    mlflow.log_params(flat_params)                  # flattened config, testset_version, judge_model, prompt versions
    mlflow.log_metric("recall_at_5", 0.58)
    mlflow.log_metric("recall_at_5_low", 0.51)
    mlflow.log_metric("recall_at_5_high", 0.65)
    mlflow.log_metric("recall_at_5_multihop", 0.41)
    mlflow.log_artifact("runs/<hash>/per_question.csv")
    mlflow.log_artifact("runs/<hash>/scorecard.md")
```
- Experiment name `rag-eval`; run name = config hash (so a rerun of the same config is easy to find). The design names metrics `<metric>[_<type>]` with `_low` and `_high` bounds.
- Metric names: MLflow restricts the characters allowed in metric names (alphanumerics, underscore, dash, period, space, slash; check: MLflow docs). Characters such as `@` may be rejected, so use `recall_at_5`, not `recall@5`. Map consistently and test it.
- Param values have a length limit (check: MLflow docs); log long config text as an artifact, not a param.
- The git commit is recorded automatically by MLflow when run inside a git repo; check that it appears under the run's tags. Commit before running so the tag matches the code.
- `mlflow-skinny` has no UI. View runs with `make mlflow-ui` (`uvx mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`); open `http://localhost:5001`. If `mlflow-skinny` fails to log to SQLite, check: whether `sqlalchemy` and `alembic` are installed, and add them to the project dependencies.
- Logging is called by `full_run` only. Re-running the same config creates a second MLflow run; that is expected (name them the same, add a `rerun` tag if you want).

**`rag eval compare A B`.** For each metric: mean of A, mean of B, paired difference with 95% interval, number of paired questions, and classification (improvement / regression / no clear difference). Overall metrics are the decision; per-type rows are printed but labelled indicative. For non-validated criteria, print the classification but append "(not validated: do not use for decisions)".

**Ragas cross-check (optional, one-off).**
- Install: `uv sync --group ragas` or `uv sync --extra ragas` depending on how 0.1 declared it (check: your `pyproject.toml`). Never in CI.
- `ragas_check.run(config)` points Ragas at the chosen judge and the embedder through the OpenAI-compatible endpoint, computes Ragas faithfulness for one run, counts a score of at least 0.5 as `yes`, and reports: agreement with your grader, agreement with your human labels (where labels exist), and the NaN rate (Ragas often fails to parse small models' output).
- Ragas's API and metric names change between versions. Check: the installed version's docs (`uv pip show ragas`, then its documentation) before wiring it. Do not rely on code from blog posts.
- Expect many NaNs with a small local judge. The takeaway is "how much does an off-the-shelf metric agree with my validated grader", not a better score. Write one paragraph in the report.

**Hints for the tutor.**
- Ask the learner to explain a score card cell: "What would it mean if the interval for comparison questions is [0.30, 0.70]?" (Too few questions to say anything; the overall number is what you trust.)
- Explain `*`: a criterion without kappa 0.6 is shown, not used.
- Explain why metric names must be flat strings and why per-question CSV is attached (so you can open the failures later).

**Acceptance check.**
```bash
uv run pytest tests/test_scorecard.py -q      # footnote appears for a not-validated criterion; * mark; counts row
uv run rag eval retrieval configs/baseline_dense.yaml    # prints retrieval rows only
```
After step 15, `make mlflow-ui` shows the runs.

**Common pitfalls.**
- Logging `recall@5` as a metric name and getting an exception.
- Logging intervals as strings (they cannot be plotted or compared); use numeric `_low` and `_high`.
- Different test-set versions across the two runs you compare; `compare` should warn when versions differ.
- Making Ragas a CI dependency.

---

### Step 15: Full runs of both baselines and the comparison

**Goal.** `rag eval run` for dense and BM25 over the final scoreable set, then `rag eval compare`.

**Why.** This is the Phase 2 deliverable: the baselines every later phase must beat.

**Mode.** `AI MAY WRITE` `full_run`; you run it and interpret the output.

**Files.** `src/rag/eval/run.py` (`full_run`), `tests/test_eval_e2e.py`.

**Instructions.**
1. `full_run(config)`: retrieval metrics (on scoreable questions), answers (cache hit for existing keys, and new ones only if needed), judge (with `judge_model` from `configs/eval.yaml`), score card, MLflow.
2. Freeze the test set: commit `eval/questions.jsonl`.
3. Run:
   ```bash
   caffeinate -i uv run rag eval run configs/baseline_dense.yaml
   caffeinate -i uv run rag eval run configs/baseline_bm25.yaml
   uv run rag eval compare configs/baseline_dense.yaml configs/baseline_bm25.yaml
   ```
   Judging 200 questions with about 5 grader calls each is the long part (see the schedule).
4. Record in the report: time per full run (from log timestamps), the score cards, the comparison, and the paraphrased-refusal review (read every "uncited, non-standard" answer and say how many were really refusals).
5. Watch memory once (design N1): in another terminal, `watch -n 5 ollama ps` during the judge phase; it must never show two models of 4B or more. Also check Activity Monitor memory pressure stays green.
6. Sanity checks on the score card:
   - recall@20 at least recall@5 (monotone);
   - unanswerable refusal accuracy is not 0 or 100%, or investigate;
   - BM25 versus dense: on questions that copy rare terms (table, single fact), BM25 is often competitive; if one is wildly better everywhere, look for a bug (wrong index loaded) before believing it.

**Acceptance check.** Design "Phase 2 done":
- `rag eval check` reports at least 200 scoreable, each type at minimum;
- `select-judge` reported kappa per criterion;
- both `rag eval run` calls complete;
- `rag eval compare` prints paired differences;
- both runs appear in MLflow at `http://localhost:5001`.

**Common pitfalls.**
- Judging while the Mac is on battery or asleep. Start it at night under `caffeinate -i`.
- A run that "completes" with 30% unparsed grades; look at the unparsed row first.
- Forgetting to commit before running, so the MLflow git tag is a stale commit.

---

### Step 16: Tests, report, roadmap check (design 2.15, 2.16, 2.17)

**Goal.** All unit tests pass with the required coverage, the report is written, and the roadmap matches the design.

**Mode.** You write the tests for the YOU WRITE modules (done during the steps); `AI MAY WRITE` the end-to-end test and `reports/phase2.md` skeleton; you fill in numbers and prose yourself.

**Files.** `tests/test_eval_e2e.py` plus the test files listed in steps 1 to 14, `reports/phase2.md`, `ROADMAP.md` (verify only).

**Instructions.**
1. Test files (design 2.15): `test_matching.py`, `test_retrieval_metrics.py`, `test_scoring.py`, `test_stats.py`, `test_judge.py`, `test_select_judge.py`, `test_dataset.py`, `test_check.py`, `test_passages.py`, `test_review.py`, `test_closed_book.py`, `test_scorecard.py`, `test_eval_e2e.py`.
2. 100% line coverage required for `eval/matching.py`, `eval/retrieval_metrics.py`, `eval/scoring.py`, `eval/stats.py` (and `index/bm25.py` from Phase 1). Overall coverage at least 80%; `cli.py` and `eval/review_tui.py` are excluded.
3. End-to-end test: on the fixture corpus (3 generated PDFs and 10 questions) with `FakeLLM` and `FakeEmbedder`, `full_run` produces a score card and an MLflow run in a temporary store. No model server.
4. CI must pass on Ubuntu.
5. Write `reports/phase2.md` using the template below.
6. `ROADMAP.md` check (2.17): re-read its Phase 2 section against the design doc (download command, question source, judge selection, GGUF copy, Done condition, Ragas optional) and fix differences.

**Acceptance check.**
```bash
uv run ruff check && uv run ruff format --check
uv run pytest --cov=src/rag --cov-fail-under=80
uv run pytest tests/test_matching.py tests/test_retrieval_metrics.py tests/test_scoring.py tests/test_stats.py \
  --cov=src/rag/eval --cov-report=term-missing     # confirm 100% on those four modules
git push && (check the Actions tab is green)
```

---

## Overnight schedule

Everything below runs one request at a time, in the order of the run order. Fill the "Your estimate" column from the tokens-per-second numbers in `reports/phase0.md`.

**How to estimate.** For each stage: time = calls × (prompt tokens ÷ prefill speed + output tokens ÷ generation speed). Phase 0 gave you generation speed for each model (tokens per second, "tps"). Prefill (prompt processing) is usually several times faster than generation; measure it once: send a 3,000-token prompt with `max_tokens=1` and divide (check: time `rag chat` with a long prompt, or look at the `prompt_eval` fields in `ollama run --verbose`).

Example only, assuming 9B generation 15 tps and prefill 150 tps; 4B generation 30 tps and prefill 300 tps. Replace with your numbers:

| Stage | Calls | Per call | Total (example) | Your estimate |
|---|---|---|---|---|
| Question generation (9B) | 300 to 350 | 700 in + 200 out: about 5 s + 13 s = 18 s | about 1.7 h | ___ |
| Baseline answers (4B), 2 configs | about 2 × 250 | 3,000 in + 150 out: about 10 s + 5 s = 15 s | about 2.1 h | ___ |
| Judge selection, 3 candidates | 3 × (60 correctness + 55 faithfulness + about 100 citation) = about 650 | 2,500 in + 80 out: about 17 s + 5 s = 22 s (faithfulness); citation prompts are shorter | about 3 to 4 h | ___ |
| Closed-book replies: 4B and 9B | 2 × about 220 | 100 in + 100 out: about 5 s to 7 s | about 0.7 h | ___ |
| Closed-book grading (judge) | about 440 | 600 in + 80 out: about 9 s | about 1.1 h | ___ |
| Full judged run, 1 config | about 214 × (1 + 1 + 2 citations) = about 850 | about 15 to 20 s | about 3.5 to 4.5 h | ___ |
| Full judged run, 2 configs | | | about 7 to 9 h | ___ |
| Top-up round (generate + answers + filter) | varies | | about 1 to 3 h | ___ |

A fanless MacBook Air throttles when hot, so expect real numbers 20 to 40% slower than a cold benchmark late in a long run. Check the first 20 items' time and the last 20 items' time in the batch log.

**Suggested calendar (about 6 nights).**

| When | Runs | Daytime work |
|---|---|---|
| Night 1 | Pilot, then full question generation (step 5), about 2 to 3 h | Write the 50 hand questions (step 3) the days before |
| Days 2 to 4 | | Review about 300 generated questions (step 6) in 60 to 90 minute sittings; code steps 4, 7, 8 |
| Night 2 | Baseline answers, both configs (step 9), about 2 to 4 h | Code step 11 and 12 |
| Day 3 | | Label 60 answers (step 10); this needs your full attention, not the machine |
| Night 3 | `rag eval select-judge` (step 11), about 3 to 5 h | |
| Day 4 | | Read judge_selection.md; look at disagreements; maybe prompt v2 |
| Night 4 | Closed-book replies and grading (step 12), about 2 to 3 h; if shortfalls, start top-up generation | |
| Day 5 | | Review top-up questions (step 13), code step 14 |
| Night 5 | Top-up answers + closed-book (resumable), then `rag eval run` for dense (step 15) | |
| Night 6 | `rag eval run` for BM25 | Write the report |

Commands to start any overnight job:
```bash
# plug in the charger, keep the lid open, close heavy apps
caffeinate -i uv run rag eval run configs/baseline_dense.yaml 2>&1 | tee -a runs/overnight.log
```
After a crash or Ctrl-C, run the same command again; finished items are skipped. Stopping is safe: `run_batch` finishes the current item and exits with code 130.

Rules while a model job runs: no second model job at the same time; avoid heavy browser or build work (heat slows it). For daytime CPU-only jobs (`index`, `ingest`, retrieval-only eval) use `taskpolicy -b`.

---

## Experiments to run and record

All use the harness you just built. MLflow experiment `rag-eval`; run name = config hash unless noted. For experiments that are not pipeline configs (E2, E3, E5, E6), create a separate MLflow experiment named `phase2-meta` with descriptive run names.

| # | Experiment | What changes | What stays fixed | Metric | MLflow run name | Decision rule |
|---|---|---|---|---|---|---|
| E1 | Retrieval screening: dense vs BM25 | `retriever.kind` (dense, bm25) | everything else, test set | recall@5/20, MRR@10, nDCG@10, per type | config hashes | Paired bootstrap on each metric; report improvement / regression / no clear difference. This is your baseline. |
| E2 | Evidence threshold sensitivity | matching threshold 0.7, 0.8, 0.9 | dense config, questions | recall@5, recall@20 | `phase2-meta` / `threshold-0.7`, ... | If recall changes by more than the interval width between thresholds, the choice matters; keep the hand-checked value and report the spread. |
| E3 | Judge candidates | judge model | the 60 labelled answers, prompt v1 | agreement, kappa, unparsed, time | `phase2-meta` / `judge-<model>` | Winner by mean kappa (tie: higher minimum). Criteria below 0.6 are "not validated". |
| E4 | Judge prompt version (only if needed) | prompt v1 vs v2 | judge, 60 answers | kappa per criterion | `phase2-meta` / `judge-prompt-v2` | Keep v2 only if kappa improves by more than about 0.1 AND the gain holds on 20 fresh labels, otherwise treat the gain as overfitting to the 60. |
| E5 | Ragas cross-check (optional) | grader (yours vs Ragas faithfulness) | one run's answers | agreement with human labels, NaN rate | `phase2-meta` / `ragas-faithfulness` | Informational: report the agreement; no change to the harness. |
| E6 | Closed-book drop rates | model (4B, 9B, either) | question set, judge | share of answerable questions dropped, per type | `phase2-meta` / `closedbook-<model>` | If a type loses more than 60% of its questions, change the question prompts for that type (v2) before the top-up. |
| E7 | Interval width versus n (simulation) | sample size 20, 40, 100, 200 | one run's per-question scores | width of the 95% interval | `phase2-meta` / `ci-width-n` | Verify the ±15 at n = 40 and ±7 at n = 200 intuition against your real data; include the plot in the report. |
| E8 | Noise floor of the test set | rerun the same config twice | everything | difference between repeated scores | `phase2-meta` / `repeat-<hash>` | With temperature 0 and seed 0 results should be identical; if not, record the spread (a floor for what counts as a real difference). |

E1 and E2 take minutes (retrieval only). E3 comes out of step 11. E7 is a 20-line script and teaches you more about power than any reading.

---

## Checkpoint quiz

Ask these one at a time. Do not show the answers until the learner has answered.

1. Why does the test set store evidence as quotes instead of chunk ids?
2. A quote has 10 normalised words. The top-3 chunks from the evidence paper together contain 8 of them. Is the item found at rank 3? What if they contain 7?
3. A question has two evidence items found at ranks 2 and 5. Compute full recall@5, MRR@10 and nDCG@10 (to three decimals).
4. Why is MRR here defined with the rank of the **last** evidence item?
5. You have n = 10 correctness scores with mean 0.7. Describe, step by step, how to get a 95% percentile bootstrap interval. What are the two random choices you must control for reproducibility?
6. A 5-point gain of config B over A at n = 200. Why might it still be "no clear difference"? What does a paired bootstrap do differently from two separate intervals?
7. A judge agrees with you on 90 of 100 answers, but you labelled 92 of 100 "yes". What can you say about kappa?
8. Compute kappa for this table: both yes 40, you yes / judge no 10, you no / judge yes 5, both no 45 (n = 100).
9. Why are the 60 labels made before any judge output is seen? What goes wrong if you peek?
10. Code reading: `scores = [s for s in faithfulness_scores if s is not None]` versus `scores = [s or 0 for s in faithfulness_scores]`. What is each saying about refused answers, and which does the design use?
11. What would happen to the closed-book filter if you ran it **before** choosing the judge, using a bad judge?
12. Why do questions come from random passages of page text rather than from chunks?
13. A criterion has kappa 0.52 for the winning judge. What does the score card do with it, and what can you still do with it?
14. What happens if you add 40 new questions to the test set after running both baselines? What must you redo?
15. Your score card shows citation accuracy 0.80 for config A and 0.70 for B, with intervals [0.72, 0.88] and [0.61, 0.79]. Can you claim A is better?

### Answers (tutor only)

1. Chunk ids change with every chunker experiment (size, overlap, structure); quotes stay valid across all of them, up to 50 words so they fit in the smallest chunk size tried.
2. 8/10 = 0.8, which meets the threshold, so found at rank 3 (assuming it was not already found at rank 1 or 2). 7/10 = 0.7 is below it, so not found at rank 3.
3. recall@5 = 1 (both found within 5). MRR@10 = 1/5 = 0.200. nDCG@10 = (1/log2 3 + 1/log2 6) / (1 + 1/log2 3) = (0.6309 + 0.3869) / 1.6309 = 0.624.
4. A multi-hop or comparison answer needs all the evidence, so retrieval is only "done" when the last piece appears; first-relevant MRR would reward finding half.
5. Resample the 10 scores with replacement 10 times, take the mean; repeat 1,000 times; sort; take the 2.5th and 97.5th percentiles. Control the seed (a local generator) and the number of resamples (the sample size equals n). Result for the example is near [0.4, 0.9].
6. With 20% disagreement the paired SE is about 3.1 points, so the interval is about [-1, +11] and includes zero. Paired bootstrap resamples the per-question differences, using the same question indices for both, which removes shared question difficulty; two separate intervals ignore pairing and are wider.
7. Chance agreement is already high. If the judge also says yes about 92 times, p_e = 0.92 × 0.92 + 0.08 × 0.08 = 0.853, so kappa = (0.90 - 0.853) / (1 - 0.853) = about 0.32. Far below the 0.6 gate even though agreement is 90%. (A judge that said yes every time would score 92% agreement and kappa 0.)
8. p_o = 0.85. You yes = 50, judge yes = 45. p_e = 0.5×0.45 + 0.5×0.55 = 0.225 + 0.275 = 0.50. kappa = (0.85 - 0.50)/0.50 = 0.70.
9. Peeking anchors your labels to the judge, inflating agreement; the test only means something if labels are independent.
10. The first excludes refused answers from the average (faithfulness has nothing to evaluate); the second counts them as 0, which punishes refusing. The design excludes them.
11. A bad judge would be lenient or strict and drop the wrong questions (e.g. a lenient judge counts wrong closed-book replies as correct and removes valid questions), biasing the test set. That is why the judge is chosen first.
12. Chunk-based generation would favour the chunker used to produce the chunks; passages are independent of any chunking so later chunking experiments are fair.
13. It is shown with `*` and "not validated" but is not used to choose between configurations; decisions rely on validated criteria and retrieval metrics. You can still use it as a rough signal for debugging.
14. The test-set version changes, so earlier scores are not comparable with new ones; you must re-run both baselines on the new version (only the new questions need answers generated, because answer keys do not include the version, but new questions need the closed-book filter, and the score cards must be recomputed and logged as new runs).
15. Not from these intervals: they overlap, and the right test is the paired bootstrap on per-question differences. Overlapping intervals do not prove there is no difference, but you need the paired interval to exclude zero before saying A is better.

---

## Reading list

| Source | What to look for | Supports step |
|---|---|---|
| Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023) | Position, verbosity and self-enhancement bias; how agreement with humans is reported; limits of judge models | 2, 8, 11 |
| Es et al., "RAGAS: Automated Evaluation of Retrieval Augmented Generation" (2023) | The faithfulness, answer-relevance and context metrics; compare its definition of faithfulness with yours | 8, 14 |
| Cohen, "A coefficient of agreement for nominal scales" (1960); Landis and Koch, "The measurement of observer agreement for categorical data" (1977) | The formula and the verbal bands for kappa | 11 |
| Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (2024, arXiv) | Why LLM eval numbers need confidence intervals, paired differences, and how to size a test set | 7, 14 |
| Efron and Tibshirani, "An Introduction to the Bootstrap" (1993), first chapters | Why resampling works; percentile intervals | 7 |
| Smucker, Allan, Carterette, "A Comparison of Statistical Significance Tests for Information Retrieval Evaluation" (CIKM 2007) | Paired tests on IR metrics; why bootstrap and permutation tests are preferred | 7, 14 |
| Jarvelin and Kekalainen, "Cumulated gain-based evaluation of IR techniques" (2002) | Where nDCG comes from and the log discount | 7 |
| Panickssery et al., "LLM Evaluators Recognize and Favor Their Own Generations" (2024) | Evidence for self-preference; why one candidate is non-Qwen | 2, 11 |
| Wang et al., "Large Language Models are not Fair Evaluators" (2023) | Order effects in LLM judging | 8 |
| Thakur et al., "BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models" (2021) | How a retrieval benchmark is designed, why BM25 is a strong baseline | 7, 15 |
| Hamel Husain, "Your AI Product Needs Evals" (blog) and Eugene Yan, "Evaluating the Effectiveness of LLM-Evaluators" (blog) | Practical advice on error analysis, labelling and judge validation; check: current URLs by searching the titles | 10, 11 |

Read two before step 8 (Zheng et al. and Miller), the others as needed.

---

## Interview prep

1. **How did you evaluate your RAG system?**
   - Test set of N scoreable questions across five types, 50 hand-written, rest generated and reviewed by me.
   - Retrieval metrics (recall@k, MRR, nDCG) from evidence quotes, judge-free; answer metrics from a judge I validated.
   - Every score has a 95% bootstrap interval; comparisons are paired. "In my project, dense recall@5 was X [lo, hi] and BM25 Y [lo, hi]."
2. **How do you know your LLM judge is reliable?**
   - 60 answers labelled by me before seeing any judge output; Cohen's kappa gate at 0.6 per criterion.
   - Tested three candidate models including a non-Qwen one; the winner had kappa K1 / K2 / K3 on correctness / faithfulness / citation.
   - Criteria below 0.6 are marked "not validated" and not used for decisions. State your real numbers.
3. **Why kappa and not accuracy?**
   - Accuracy rewards the majority class: 92% yes labels means a judge that always says yes scores 92%, kappa 0.
   - Kappa subtracts chance agreement; show the (p_o - p_e)/(1 - p_e) arithmetic.
   - Caveat: 60 labels give a wide interval on kappa itself.
4. **What is self-preference bias and how did you handle it?**
   - Judges favour text from their own family; the answer model is Qwen.
   - Included at least one non-Qwen candidate and picked by agreement with humans, not by reputation.
   - Report whether the Qwen candidate did better or worse than the non-Qwen one on your data.
5. **Explain a bootstrap confidence interval.**
   - Resample questions with replacement, recompute, repeat 1,000 times, percentiles 2.5 and 97.5.
   - Intuition for width: about ±15 points at n = 40, ±7 at n = 200.
   - Cite a real interval from your score card.
6. **When is a 2-point improvement real?**
   - Use the paired bootstrap on per-question differences; real only if the 95% interval excludes zero.
   - Minimum detectable difference is about 1.96 × sqrt(d/n); at n = 200 and 20% disagreement that is about 6 points.
   - Give your own comparison: "dense versus BM25 on recall@5 differed by X, interval [a, b]."
7. **Why a closed-book filter?**
   - Models can answer from memory; then RAG scores measure memory, not retrieval.
   - Recent corpus plus filtering with both models; N questions dropped, mostly single-fact and table (give your per-type rates).
8. **How did you build the test set without bias toward your chunker?**
   - Evidence stored as quotes; questions generated from random page-text passages, not chunks; 80% word-coverage matching validated on 30 hand-checked pairs (27+ agreement).
   - Admit the limits: review selection bias toward easy-to-verify questions; generated questions favour the generator's style.
9. **How would you evaluate a multi-hop question's retrieval?**
   - Full recall@k requires every evidence item; MRR uses the last item's rank; nDCG gains per item.
   - Worked example with two items at ranks 2 and 5.
10. **How long did evaluation take and how did you manage it on a laptop?**
    - Full judged run about H hours per config; retrieval-only screening in minutes; resumable batches under `caffeinate`.
    - Policy: screen with retrieval metrics, judge only finalists.
11. **What were the surprises or failures?**
    - Your real data: threshold change, judge failures (unparsed rates), paraphrased refusals, a criterion that did not validate, questions rejected in review (reasons).
12. **What would you do differently with a budget?**
    - A stronger judge or majority vote, more labels (kappa interval narrows), exact-match scoring for numeric questions; none changes the method.

---

## Phase report template

Copy to `reports/phase2.md` and fill every blank with real numbers.

```markdown
# Phase 2 report: Evaluation

Date: ____    Git commit: ____    Test-set version: ____

## 1. Summary (5 lines)
What I built, the headline baseline numbers, how much I trust the judge, the biggest surprise.

## 2. Test set
| Stage | single | multihop | table | comparison | unanswerable | total |
|---|---|---|---|---|---|---|
| Hand-written | 10 | 10 | 10 | 10 | 10 | 50 |
| Generated (raw) | | | | | | |
| Rejected in review | | | | | | |
| Accepted | | | | | | |
| Dropped by closed-book | | | | | | |
| Final scoreable | | | | | | |
| Target | 70 | 40 | 30 | 30 | 30 | 200 |
Top-up rounds: ____. Review rejection reasons (counts): ____.
Limitations (selection bias, generator style): ____.

## 3. Evidence threshold check
30 pairs (15 random, 15 near-threshold). Agreement at 0.80: __/30. Error direction: ____.
Final threshold: ____. Sensitivity (E2): recall@5 at 0.7 / 0.8 / 0.9 = ____.

## 4. Judge selection
Candidates and sizes: ____. Labels: 60 (non-refused: __). My self-agreement on 10 relabelled: ____.
| Candidate | Criterion | n | agreement | kappa | validated | unparsed | time |
|---|---|---|---|---|---|---|---|
Winner: ____ because ____. Prompt versions tried: ____.
Confusion tables for the winner: (paste).
Ten disagreements and what they showed: ____.
Self-preference observation (Qwen vs non-Qwen): ____.

## 5. Closed-book filter
Drop rate per type and per model: ____. Examples of dropped questions: ____.

## 6. Baseline score cards
(paste dense scorecard, bm25 scorecard)
Comparison (paired): ____.
Reading: where dense wins, where BM25 wins, what the intervals allow me to say: ____.

## 7. Cost
Hours per full `rag eval run`: ____ (dense), ____ (bm25). Time for select-judge: ____. Question generation: ____. Throttling observed: ____.

## 8. Paraphrased refusals
Uncited, non-standard answers: __ ; of which real refusals: __ . Proposal: ____.

## 9. Failure examples
Two per question type (question, what retrieval returned, what the answer said, why it failed): ____.

## 10. Ragas cross-check (optional)
Agreement with my grader ____, with human labels ____, NaN rate ____.

## 11. Decisions and open questions
Criteria usable for decisions: ____. Criteria not validated: ____.
What Phase 3 will screen first and why: ____.

## 12. What I can now explain (self-check)
(check the 10 bullets in "After this phase you can explain")
```

---

## Definition of done

- [ ] `eval/splits.json` exists (100 evaluation, 50 training papers, seed 0), committed and never regenerated; `rag eval check` confirms every question's evidence and source passages are evaluation papers.
- [ ] `eval/README.md` documents schemas, qid format, targets, run order, review checklist, labelling rubric and edge-case decisions.
- [ ] `rag eval check` exits 0: at least 200 scoreable questions; single at least 70, multihop 40, table 30, comparison 30, unanswerable 30; 50 hand-written (10 per type).
- [ ] Evidence-threshold check recorded (27 of 30 or an adjusted threshold re-checked on fresh pairs).
- [ ] 60 human labels committed in `eval/human_labels.jsonl`, made before any judge output was seen.
- [ ] `rag eval select-judge` ran with 2 or 3 candidates, at least one non-Qwen; `judge_model` set in `configs/eval.yaml`; kappa and confusion tables reported; each criterion marked validated or not.
- [ ] Closed-book filter run with both models and the chosen judge; `closed_book_correct` filled for every answerable reviewed question.
- [ ] `rag eval run` completed for dense and BM25; score cards with 95% intervals per type saved under `runs/<hash>/`.
- [ ] `rag eval compare configs/baseline_dense.yaml configs/baseline_bm25.yaml` prints paired differences with classifications.
- [ ] Both runs visible in MLflow with config, test-set version, judge model, prompt versions and metrics.
- [ ] `ollama ps` never showed two 4B-or-larger models; memory pressure stayed green.
- [ ] 100% line coverage for `matching.py`, `retrieval_metrics.py`, `scoring.py`, `stats.py`; overall coverage at least 80%; CI green on Ubuntu.
- [ ] Optional Ragas cross-check done or consciously skipped (write which).
- [ ] `reports/phase2.md` complete with counts, hours per run, and two failure examples per type.
- [ ] `ROADMAP.md` re-read against the design (2.17) and aligned.
- [ ] Checkpoint quiz done; you can explain the 10 bullets in "At a glance".

---

## Handoff

Phase 3 (retrieval research) needs from this phase:

- **The paper split:** `eval/splits.json` (100 evaluation, 50 training papers). Phases 5 and 6 build training data only from the 50 training papers and must never touch the evaluation papers; retrieval still searches all 150. Do not regenerate the file (`make_split` refuses to overwrite).
- **The frozen test set:** `eval/questions.jsonl` with its version hash, and `eval/human_labels.jsonl`. Phase 3 adds no questions. If you must add any, re-run both baselines and note the new version.
- **The screening command:** `rag eval retrieval CONFIG` (minutes, no judge) for every idea; `rag eval run` only for the best two or three; `rag eval compare A B` for every decision. Decision rule: paired 95% interval excludes zero.
- **Baseline numbers:** the dense and BM25 score cards and their MLflow runs (config hashes in the report); these are what Phase 3 techniques must beat.
- **The validated judge:** `judge_model` and `judge_prompt_version` in `configs/eval.yaml`, and the list of validated versus not-validated criteria. Phase 3 decisions use only validated criteria plus retrieval metrics.
- **Cost figures:** hours per full judged run and per retrieval-only run, so Phase 3 can budget its overnight jobs (contextual retrieval will also need the 9B model for several hours).
- **Known limits to carry forward:** per-type intervals of about ±15 points; paraphrased refusals; any parser problems with tables (Phase 3 adds table chunks); the evidence threshold value.
- **The 9B model name** (`qgen_model`) for Phase 3's contextual retrieval and Phase 5/6 synthetic data.
- **Reproducibility habit:** commit before each run, so the MLflow git tag matches the code.
