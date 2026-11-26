# Stage 8: Intermediate Zoom Out Review

*   **Target:** `docs/designs/local-rag-system.md` (full file, unchanged since Stages 5–7)
*   **Context given to reviewer:** `ROADMAP.md`, `zoom_out_report.md`, `comprehension_report.md`, `critic_report.md`
*   **Reviewer:** `egm-zoom-out` (zoom-out-standard)
*   **Purpose:** check the fixes proposed in Stages 6–7 for scope creep, and find contradictions with Stage 5
*   **Date:** 2026-11-26

**Verdict: approve with changes; the earlier verdict stands.** Most findings have one-line fixes. If every proposed fix is adopted as written, the document grows by about a third. The fixes that would add the most bloat are D-M10 (later-phase interfaces now), D-M6 (wider cache keys) and D-B1 (a full-project risk register). Four fixes simplify the design: reordering Phase 2, scoring retrieval without generation, screening on retrieval metrics first, and dropping Alternative I.

## Part 1: Audit of each proposed fix (largest scope risk first)

| ID | Proposed fix | Verdict | Smallest version that solves the real problem |
|---|---|---|---|
| Z1 | **D-M10:** add async/streaming `answer()`, memory, filters, `delete`/`upsert` now | **Blocker if adopted as written:** speculative interfaces for undesigned Phases 7/9 | Narrow L75: the eval harness depends only on `answer(question)` and `retrieve(query, k)`, and Phases 7/9 may extend them. Narrow L77 to the answer and grader models. Add no methods |
| Z2 | **D-M6 / B5:** per-stage keys with prompt hash, model digest, code version | Major: a provenance system, mostly redundant (prompts are immutable by rule; the git commit is logged; Phase 6 uses new model names) | Do A1 (models only in YAML → in the hash); `grades-<judge>.jsonl`; answer resume key = qid + hash of the question text. No digests, code-version keys or pruning command |
| Z3 | **D-B1 / S1:** full risk register for all phases plus an early poisoned-PDF fixture | Major: the section is required; the proposed version is over-built | A table of 5–7 rows for risks that change Phase 0–2 decisions: grader self-preference, the filter shrinking the set below 200, the evidence threshold, thermal slowdown, arXiv revisions, Ollama context truncation. One row deferring later-phase risks to their own designs. No fixture now |
| Z4 | **D-M4:** a base URL and model setting per role | Major: only a Phase 10 problem; contradicts A1 | One sentence in G4: Phase 10 may split `LLM_BASE_URL` per role; model names stay in the config |
| Z5 | **D-M7:** power analysis, kappa lower-bound gate, 100 labels | Major: more statistics than needed; bootstrap intervals already show underpowered results as "no clear difference" | State the expected ±15-point interval per type (per-type results are indicative only); kappa ≥ 0.6 as the single gate; 60 labels sampled balanced across verdicts |
| Z6 | **D-M2 / B3:** character-offset anchors, union coverage, define multi-evidence and unanswerable cases | Major: two of the four "undefined" cases are already defined at L536 (a critic false positive); offsets add a second representation | Cap quote length (~60 tokens) in the question prompts and review checklist; optionally count a hit when the union of the top-k chunks covers ≥ 80% of the quote; re-validate quotes when the parser changes. Skip offsets |
| Z7 | **D-M8 / B2:** majority votes, closed-book union across all models, role-specific settings | Major: multiplies overnight time 2–3x | Reorder only: question-generation model named in config → answer all reviewed questions → label 60 → choose judge → closed-book filter with the judge → scoreable set. Single-sample filtering at temperature 0 is acceptable |
| Z8 | **D-M3:** standalone retrieval eval, cached question embeddings, CI embedder | **This fix simplifies the design.** Adopt the core; defer the extras | `rag eval retrieval CONFIG` retrieves and scores with no generator. Reword "no model needed" to "no generator or grader needed". CI embeddings in Phase 9 |
| Z9 | **C3 / D-M5 / B1:** embedder swapping on every question | Major: adopt the smaller form. A persistent cache is extra invalidation; `MAX_LOADED_MODELS=2` risks the 4B and the judge being loaded together | Embed all questions in one in-memory batch before generation and retrieval eval. Accept the swap cost for `rag ask`. Reword to "at most one model of 4B or more" |
| Z10 | **D-M5:** per-role `num_ctx` with truncation detection | Major: the risk is real (pulled judge models get the default context); per-role handling is too much | One server-wide context length in `setup-mac.md`; a client warning when `prompt_tokens` nears the limit |
| Z11 | **D-N3:** four more alternatives | Nit | Add only "Ragas vs own graders" (records decision A3) |
| Z12 | **D-N4, C15, D-N5:** edge-case detail | Nit: mostly mechanics for the author to learn | Keep only result-affecting items: PDF page index vs printed page number; how `partially` maps to scores; which config `rag ask` uses; whether `Answer.retrieved` holds 5 or 20 chunks |
| Z13 | **Y1:** restate the problem as an engineering problem | Nit: rejected. The learning goal is what justifies building from scratch | Keep it; add one sentence naming the system's user and task (S13) |

**Adopt as proposed** (one-line edits that keep the design right-sized):

*   **C2:** add an `ollama pull` / Hugging Face fallback for the GGUF.
*   **C4 / Y21 / D-N8:** name `cs.CL`, `cs.IR`, `cs.LG` at L113 (the similarity method is already given at L411).
*   **C5 / A8:** use one Embedder interface.
*   **C6:** Phase 0's done check becomes a raw `LLMClient.chat` call.
*   **C7 / D-M1 / S6 / Y4:** change "chunks" to "passages" at L143, and fix ROADMAP L115.
*   **C8 / Y6:** one grader gate.
*   **C10–C13 / S4 / A11:** layout, links and phase count.
*   **D-M9:** download the pinned `vN` URL from the lock file (SHA-256 optional).
*   **D-M11:** one Non-Goals line saying Phase 7 web search and Phase 9 uploads are never scored.
*   **D-M12:** measure tokens per second in Phase 0; screen Phase 3 candidates on retrieval metrics first.
*   **Y9 / A6:** move the PyTorch/MLX check and `device.py` to Phase 4.
*   **S3 / Y10 / D-N2:** drop Alternative I.
*   **S5, S8–S12:** cosmetic.

## Part 2: Contradictions between the reports

*   **X1. Major: A1 vs D-M4 / B2.** A1 puts model names only in the config; D-M4 and B2 add per-role model settings in the environment, which would bring back the hash collision. **Resolution:** endpoints in the environment, every model name in the config.
*   **X2. Major: A5 vs C4 / C15 / D-N4 / D-M5 / D-M6.** A5 says soften L286 and remove mechanics; the others ask for more detail. **Resolution:** soften L286; only the result-affecting items in Z12 remain.
*   **X3. Major: "Phase 9 parts are placed, not designed" vs D-M10 and the D-B1 fixture.** Both pull Phase 9 design forward. See Z1 and Z3.
*   **X4. Nit: Stage 5's acceptance of the cache design vs D-M6.** See Z2.
*   **X5. Nit: A10 (no MLflow server) vs D-N6 (budget MLflow's memory).** Adopting A10 removes D-N6's MLflow item.
*   **X6. Consistent, not contradictory:** A2 ↔ C1 / D-M8; A3 ↔ D-N3 (if Ragas is recorded as a rejected alternative; ROADMAP L122 still needs updating); A8 ↔ C5 / D-M5; A6 ↔ Y9; A4 makes C15's "2.3b numbering" nit moot.

**Critic false positive to skip:** D-M2's claim that multi-evidence and unanswerable cases are undefined. Both are defined at L536.
