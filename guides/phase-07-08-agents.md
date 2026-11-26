# Phases 7 and 8: Agentic RAG, then a Multi-Agent Research System and an MCP Server

This guide covers two phases in one chat. **Part A (Phase 7)** turns the retrieve-then-generate pipeline into an agent that decides what to do: it routes a question, splits multi-hop questions into sub-questions, grades what it retrieved, rewrites weak queries, checks its own draft, and remembers earlier turns. You write the agent loop by hand first, then rebuild it in LangGraph, and you measure every extra step in accuracy and in seconds. **Part B (Phase 8)** builds a deep-research system on top: a planner, researchers, a writer and a critic that produce a cited literature review from your 150 papers, an evaluation for those reports, and an MCP server that lets Claude Code search your papers. Both parts plug into the existing system through the `Pipeline.answer(question) -> Answer` and `Retriever.retrieve(query, k)` interfaces, so `rag eval run` evaluates the agent with no harness changes.

Before Part A there is a time-boxed "Step 0": rebuild your best Phase 3 pipeline in LangChain (LCEL) and LlamaIndex and compare. It teaches you what the frameworks hide and gives you a trade-offs write-up.

Rules that still apply: $0, no paid model APIs anywhere in the code (Claude Code is only a client of your MCP server, running under your existing local setup; your code never calls it), one model of 4B or more in memory at a time, Qwen3.5 thinking off and stripped, overnight jobs under `caffeinate -i` and resumable, CPU-heavy local steps under `taskpolicy -b`. Web search (Part A) is a separate mode that `rag eval` never scores.

---

# PART A: Phase 7, Agentic RAG

## A.2 At a glance

**Time box:** weeks 16 to 18 (about 30 hours), plus about 2 hours of Phase 8 reading at the end if you are ahead.

| Step | Topic | Hours |
|---|---|---|
| 0 | Framework rebuild (LangChain LCEL, LlamaIndex), time-boxed to 2-3 days | 8 |
| 1 | Foundations: Answer trace, config, tool-calling probe | 3 |
| 2 | Hand-written agent loop (native tools, then JSON-action mode) | 5 |
| 3 | Tool-calling failure analysis and fixes | 3 |
| 4 | LangGraph skeleton, state, step budget | 2 |
| 5 | Router (retrieve / direct / web) | 2 |
| 6 | Query decomposition for multi-hop | 3 |
| 7 | Corrective RAG: grade, rewrite, retry | 3 |
| 8 | Self-check with a step limit | 2 |
| 9 | Structured output, memory, human-in-the-loop | 3 |
| 10 | Evaluation, ablations, latency per step | 4 (+ overnight runs) |
| 11 | Phase report | 2 |

**Prerequisites (must exist):**
- Phase 2 harness working: `rag eval retrieval`, `rag eval run`, `rag eval compare`; a validated judge in `configs/eval.yaml`; `eval/questions.jsonl` with at least 200 scoreable questions (multihop and comparison types matter most here).
- Phase 3 best configuration: a YAML in `configs/` (I call it `configs/best_p3.yaml`; use your real file name) and `reports/phase3.md` with its scores. This is the baseline the agent must beat.
- Phase 6 is optional input: if you fine-tuned a 2B/4B answer model, use it only as an extra variant. The default answer model is `qwen3.5-4b`.
- Ollama running with `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_CONTEXT_LENGTH=8192`.

**What you will be able to explain afterwards:**
- How tool calling works under the hood (schema in the prompt, parsed output, constrained decoding) and why 4B models fail at it in specific, countable ways.
- The agent loop, ReAct, and why an agent is a state machine with a step budget.
- LangGraph's model: state, reducers, nodes, conditional edges, checkpointers, `thread_id`, interrupts.
- Query decomposition, corrective RAG and self-checking, and what each costs in seconds versus what it gains on multi-hop questions.
- How to measure an agent with an evaluation harness built for pipelines (trace field, per-step latency, per-subset paired bootstrap).
- How LangChain and LlamaIndex compare with your own code: where they save time, where they hide behaviour.
- Why web search is excluded from scoring and how the router keeps it out of evaluation.
- Honest cost accounting: "this step added 4 points of correctness on multi-hop for 9 extra seconds".

**Runs overnight:** the full judged runs for the agent variants (Step 10). Roughly: agent generation is 3-8 model calls per question, so a run over 200+ questions can take 2-5 hours; the judge step is separate. Use `make eval-run CONFIG=...` (already under `caffeinate -i`).

## A.3 Concepts primer

### A.3.1 What an "agent" is here
An agent is a loop: the model sees the state, picks an action (call a tool, or answer), your code runs the action, the result goes back into the state, repeat until the model answers or a step limit hits. Nothing more. LangGraph is a library for writing that loop as a graph. The risk is that every extra loop turn costs seconds on your Mac and each model decision can be wrong, so every turn must earn its place.

Anthropic's "Building effective agents" splits systems into **workflows** (your code fixes the order of steps; the model fills in each step) and **agents** (the model chooses the order). Most of Phase 7 is workflows with a few model-made decisions (route, grade, check). That is on purpose: with a 4B model, fixed structure beats free-form autonomy.

### A.3.2 Tool calling, mechanically
1. You send `tools=[{type: "function", function: {name, description, parameters: <JSON schema>}}]` with the messages.
2. The server renders the schemas into the model's chat template (for Qwen-family models, a block of text with the JSON schemas and an instruction on how to emit a call).
3. The model generates text such as `<tool_call>{"name": "search_papers", "arguments": {"query": "...", "k": 5}}</tool_call>`.
4. The server parses that text back into `message.tool_calls`. If the model produced bad JSON or a wrong name, parsing fails and you get plain text in `content` instead, or a malformed call.
5. You run the tool and send back a `{"role": "tool", "tool_call_id": ..., "content": ...}` message.

Key point: tool calling is ordinary text generation plus a parser. Small models fail at step 3 (wrong format, wrong tool, invented arguments, calling a tool when they should answer). Fixes live at each layer: shorter and clearer tool descriptions, fewer tools, one tool per step, and **constrained decoding** (the server forces output to match a JSON schema, so invalid JSON is impossible). Ollama supports JSON-schema structured outputs through `response_format`; your `LLMClient.chat(json_schema=...)` already uses it.

**Thinking-off interplay (check before relying on it).** Qwen3.5 thinks by default. With tools, three things can go wrong, and community bug reports exist for each (check the Ollama GitHub issues for `qwen3.5` tool calling, and your installed version's release notes):
- the `<think>` block leaks into `content` or a separate `reasoning` field and the tool call is missing or mangled;
- thinking-off options accepted by Ollama's native `/api/chat` (`"think": false`) may not be passed through the OpenAI-compatible `/v1/chat/completions` endpoint, while `reasoning_effort: "none"` may be (reported by users; verify with your version);
- an unclosed think tag in a multi-turn history corrupts the next prompt.
Step 1.3 is a probe script that settles this by measurement instead of belief. Whichever way thinking is disabled in your Phase 0 `llm.py` is the way every agent call must use.

### A.3.3 ReAct
ReAct (Yao et al., 2022) interleaves **Thought** (reasoning text), **Action** (tool call), **Observation** (tool result). With thinking disabled, the "Thought" is a short `reason` field in a JSON action, which also keeps the reason before the verdict (the same trick as your Phase 2 graders).

### A.3.4 Why multi-hop is hard for plain retrieval (worked example)
Question: "Which retriever did the paper that introduced benchmark X use as its baseline, and how does that retriever's recall compare with method Y?" One query embeds the whole sentence; the vector sits between "benchmark X" and "method Y" and may retrieve neither paper well. Suppose single-query retrieval finds the first evidence item with probability 0.7 and the second with 0.6. If they were independent, both appear with probability 0.7 x 0.6 = 0.42. Decomposition issues two focused queries, "benchmark X baseline retriever" (0.85) and "method Y recall" (0.8), so both are found with 0.85 x 0.8 = 0.68. The numbers are invented for illustration; your evaluation measures the real ones as **full recall@k** on multihop and comparison questions (a question counts only if every evidence item is found). The cost: one extra model call to decompose and two retrievals.

### A.3.5 Corrective RAG (CRAG)
After retrieval, a **grader** judges whether the chunks are relevant to the question. If most are, answer. If not, **rewrite** the query (different words, more specific terms) and retrieve again, up to a limit. The original paper also adds web search as a fallback and a knowledge-refinement step; here the fallback is "rewrite and retry, then refuse". Failure modes: the grader is a 4B model and may say "relevant" to everything (useless) or "irrelevant" to everything (wasteful loops). You measure the grader against your own labels, just like the Phase 2 judge.

### A.3.6 Self-check (a light version of Self-RAG's idea)
After drafting, ask: is every claim supported by the chunks (grounded)? Does the answer cover every part of the question (complete)? If not, either fix (retrieve what is missing, re-draft) or refuse. Self-RAG trains special reflection tokens into the model; you use prompted checks and a step limit. A prompted 4B self-check can be wrong in both directions, so you measure its effect, not assume it.

### A.3.7 LangGraph in six terms
- **State**: a typed dict (`TypedDict` or Pydantic model) that flows through the graph.
- **Reducer**: how a node's returned value merges into a state key. Default: overwrite. `Annotated[list, operator.add]` appends instead.
- **Node**: a function `state -> partial state update`.
- **Edge**: fixed next node. **Conditional edge**: a function `state -> node name`, your routing logic.
- **Checkpointer**: saves state after every node, keyed by `thread_id`. Gives memory across turns, resume after a crash and interrupts. SQLite checkpointer for you.
- **Interrupt**: a node calls `interrupt(payload)`; the run pauses and returns; you resume with `Command(resume=value)` on the same `thread_id`. Needs a checkpointer.
Recursion limit: LangGraph stops runaway loops with `GraphRecursionError` after a configurable number of supersteps; you also keep your own explicit LLM-call budget in state because it is what costs seconds. (Verify exact import paths and signatures in the current LangGraph docs: `check: https://docs.langchain.com/oss/python/langgraph/overview`.)

### A.3.8 Cost-in-seconds accounting
Total latency of a question = sum over steps of (prompt processing + generation). On your Mac at roughly 30-60 generated tokens per second for a 4B model (your Phase 0 number), a 150-token JSON decision costs about 3-5 s plus prompt prefill. Rule of thumb you will test: a step is worth keeping when its accuracy gain on the subset it targets has a paired-bootstrap interval above zero **and** its seconds per question are acceptable (set the budget up front, e.g. median under 30 s, p95 under 90 s).

## A.4 Steps

Conventions: new code under `src/rag/agents/` and `src/rag/frameworks/`; prompts in `prompts/agent_*_v1.txt` (never edit in place, make `_v2`); configs `configs/agent_*.yaml`; tests with `FakeLLM` (no real model in unit tests).

### Step 0: Framework rebuild (time-boxed: 2-3 days, 8 hours hard cap)

**Goal:** rebuild your best Phase 3 pipeline in LangChain (LCEL) and LlamaIndex, evaluate both with the same harness, and write a trade-offs note.
**Why:** rule 2 says build it yourself, then use the library. You now understand every layer, so you can judge what a framework adds. Job postings name these tools; interviewers ask "why did you or didn't you use LangChain?".
**Mode:** `AI MAY WRITE` the framework glue (this is wiring, not core learning). `YOU WRITE` the write-up and the interpretation of the numbers.
**Files:**
- `src/rag/frameworks/lc_pipeline.py` (LCEL), `src/rag/frameworks/li_pipeline.py` (LlamaIndex)
- `configs/fw_langchain.yaml`, `configs/fw_llamaindex.yaml`
- `notes/framework-tradeoffs.md`
- `pyproject.toml`: optional dependency group `frameworks` (never installed in CI): `langchain-core`, `langchain-openai` (or `langchain-ollama`), `llama-index-core`, `llama-index-llms-ollama`, `llama-index-embeddings-ollama`, `llama-index-retrievers-bm25`. Package names change often: `check: uv add --optional frameworks <name>` and read the resolver output.

**Instructions:**
1. Read `configs/best_p3.yaml` and `reports/phase3.md`. Write down the pipeline as a list of stages (for example: hybrid dense + BM25, RRF fusion, `bge-reranker-base` over top 50, top 5 to the generator, prompt `answer_v1`).
2. **LangChain version.** Build the same stages with LCEL: `RunnableParallel` for the two retrievers, a `RunnableLambda` for RRF (reuse your own function; do not reimplement), a reranking step, a `ChatPromptTemplate` loaded from `prompts/answer_v1.txt` (same text), the chat model, then your own `parse_citations`. For the model use `ChatOpenAI(base_url=LLM_BASE_URL, ...)` or `ChatOllama`. Thinking must still be off and stripped; if the LangChain model class cannot do that, wrap your `LLMClient` in a `RunnableLambda` and write down that this was necessary (a real finding).
3. **LlamaIndex version.** Use its own components where they exist: `VectorStoreIndex`, `BM25Retriever`, `QueryFusionRetriever` (reciprocal rank mode), a reranker postprocessor, `Ollama` LLM, `OllamaEmbedding` (nomic with the document/query prefixes: check that the integration adds them; if not, your embeddings are silently worse, which is a finding). Its chunker will not be identical to yours. Use the same parsed documents (`documents-p<v>.jsonl`) as input and keep size 512 / overlap 64 tokens as closely as the splitter allows. Evaluation does not depend on chunk ids (evidence is matched by quote), so different chunkers are comparable.
4. Both classes implement `Pipeline.answer(question) -> Answer`: fill `retrieved` (top 20 as `ScoredChunk`, constructing `Chunk` with best-effort char offsets and pages from node metadata), `context_ids`, `text`, `citations` (parsed by your code), `refused`, latency and tokens.
5. Add a `framework: langchain | llamaindex` key to the config (see Step 1.2 for config extension) so the config hash differs.
6. Run `rag eval retrieval` on both, then `rag eval run` on both. Compare each against your hand-written Phase 3 best with `rag eval compare`. MLflow run names: `p7-fw-langchain-<hash>`, `p7-fw-llamaindex-<hash>`.
7. Write `notes/framework-tradeoffs.md` (one page): lines of code for each version; hours to build; did scores match your pipeline (within noise)? what was hidden (prompt formatting, retries, default top-k, default prefix handling, token counting)? debugging experience when something looked wrong; what you would use for a team project and why. Include one concrete place each framework surprised you.

**Hints for the tutor:** Don't let the learner sink more than the time box. If a framework integration fights thinking-off or prefixes, document it and move on. Explain LCEL's `|` operator as function composition over `Runnable`s with `invoke/batch/stream`. Misconception: "framework version should score the same". It often scores differently because of defaults the framework chose. Check question: "Name two defaults a framework could change silently that would move recall@5."
**Acceptance check:** `uv run rag eval run configs/fw_langchain.yaml` and `uv run rag eval run configs/fw_llamaindex.yaml` complete; `uv run rag eval compare configs/best_p3.yaml configs/fw_langchain.yaml` prints paired differences; `notes/framework-tradeoffs.md` has all seven items from instruction 7.
**Common pitfalls:** installing the `frameworks` group in CI (keep it optional); LlamaIndex defaulting to OpenAI models if you forget to set `Settings.llm`/`Settings.embed_model` (that would attempt a paid API call: set both before building anything, and unset `OPENAI_API_KEY`); evaluating with a different `top_n` than the baseline; forgetting that `Answer.retrieved` must hold 20 chunks, not 5, or recall@10/20 collapse.

### Step 1: Foundations (Answer trace, config extension, tool-calling probe)

#### 1.1 Extend `Answer` with a step trace
**Goal:** every agent step records its name, latency and tokens in the `Answer`.
**Why:** "report the latency of each extra agent step" is a roadmap requirement, and Phase 9's Langfuse tracing reuses the same record.
**Mode:** `AI MAY WRITE`.
**Files:** `src/rag/types.py`, `tests/test_types.py`.
**Instructions:** Add `StepRecord(node: str, latency_ms: int, prompt_tokens: int, completion_tokens: int, note: str = "")` and `Answer.trace: list[StepRecord] = []`, `Answer.route: str | None = None`, `Answer.n_llm_calls: int = 0`. Defaults keep Phase 1-6 code and cached `answers.jsonl` valid. Check that `Answer.prompt_tokens` and `completion_tokens` become sums over the trace for agent answers.
**Acceptance check:** `uv run pytest tests/test_types.py tests/test_pipeline.py -q` passes; old answers still load.
**Pitfalls:** making new fields required (breaks old caches); changing the config hash of existing runs.

#### 1.2 Extend the config with an optional `agent` section
**Goal:** `PipelineConfig` accepts an `agent:` block so agent variants have their own hash and `rag eval run` can build them.
**Mode:** `AI MAY WRITE`.
**Files:** `src/rag/config.py`, `src/rag/pipeline.py`, `tests/test_config.py`.
**Instructions:** Add `AgentConfig` (reject unknown keys, like the others): `kind: "loop" | "graph"`, `model` (default the generator model), `max_llm_calls: int = 10`, `tool_mode: "native" | "json"`, `route: bool`, `decompose: bool`, `grade: bool`, `max_rewrites: int = 2`, `self_check: bool`, `max_refine: int = 1`, `allow_web: bool = False`, `hitl: bool = False`, `top_n: int = 8`, `prompts: dict[str,str]` (prompt names/versions). `PipelineConfig.agent: AgentConfig | None = None`. `build_pipeline(path)` returns the agent pipeline when `agent` is set, otherwise the Phase 1 pipeline. Retrieval settings (the Phase 3 chain) stay in the existing `retriever` section, so the agent reuses your best retriever unchanged.
**Acceptance check:** tests: a config with and without `agent` hashes differently; unknown agent key rejected; `chunk_config_hash` unchanged by agent changes.
**Pitfalls:** top_n 8 x 512-token chunks is about 4,100 tokens of context; plus prompt and history it must stay under 8,192 (the client warns at 90%). Lower `top_n` if warned.

#### 1.3 Tool-calling probe
**Goal:** measure how reliably Qwen3.5 4B emits valid tool calls through your Ollama, with thinking off, in three modes.
**Why:** the answer determines the agent design. You decide from data, not from forum posts.
**Mode:** `YOU WRITE` (about 80 lines). This is also your first failure-analysis dataset.
**Files:** `scripts/probe_tool_calling.py`, `eval/tool_probe_cases.jsonl` (30 hand-written cases), `notes/tool-probe.md`.
**Instructions:**
1. Define 3 toy tools as JSON schemas: `search_papers(query: str, k: int)`, `get_paper(paper_id: str)`, `final_answer(text: str)`. Write 30 cases: 10 where the right action is `search_papers`, 10 `get_paper` (the prompt contains an id like `2610.01234v1`), 10 where no tool should be called (greeting, or a question answerable from the prompt). Store `{prompt, expected_tool | null, expected_args_contains}`.
2. Modes to test (each over all 30 cases, temperature 0, seed 0): (a) native `tools=` with your Phase 0 thinking-off setting; (b) native `tools=` with `reasoning_effort: "none"` passed as an extra body field; (c) JSON-action mode: no `tools`, `response_format` json_schema with `{reason, action: enum[search_papers,get_paper,final_answer,none], arguments: object}`. (d, optional) Ollama's native `/api/chat` with `think: false` and `tools`, via `httpx`.
3. For each case record: `parsed_ok` (a call or a valid JSON action was produced), `tool_correct`, `args_valid` (types match the schema), `args_sensible` (expected substring present), `leaked_think` (any `<think>` or reasoning field), `latency_ms`. Print a table of rates per mode.
4. Write findings in `notes/tool-probe.md`: which mode wins; any version-specific bug you hit (record `ollama --version`); the default mode you choose for the rest of the phase.
**Hints for the tutor:** Ask the learner to predict the winner first. Explain that constrained decoding changes the sampling (invalid tokens masked), which is why it cannot produce malformed JSON, but it cannot make the model choose the right tool. Misconception: "valid JSON means correct". There are four separate failure layers (format, tool choice, arguments, restraint).
**Acceptance check:** `uv run python scripts/probe_tool_calling.py` prints the rates table for at least modes (a), (b), (c) with 30 cases each and writes `runs/agents/tool_probe.jsonl` (all raw outputs).
**Pitfalls:** testing at default temperature; `tool_choice` may be ignored or partly supported by Ollama's compatibility layer (`check: https://docs.ollama.com/capabilities/tool-calling`); leaving a stale `<think>` in a multi-turn message history; running with a different model than the agent will use.

### Step 2: Hand-written agent loop

**Goal:** an agent loop in plain Python (no framework) that answers questions using two tools, in your chosen mode from Step 1.3.
**Why:** rule 2. You will see exactly what LangGraph later automates: message history, tool dispatch, step limits, stop conditions.
**Mode:** `YOU WRITE` (the loop, the tool functions, the parsing/repair logic). `AI MAY WRITE` the CLI wrapper.
**Files:** `src/rag/agents/__init__.py`, `src/rag/agents/tools.py`, `src/rag/agents/loop.py`, `prompts/agent_loop_v1.txt`, `configs/agent_loop.yaml`, `tests/test_agent_loop.py`, CLI `rag agent ask [--config C] QUESTION`.
**Instructions:**
1. `tools.py`: a `Tool` dataclass (`name`, `description`, `schema: dict`, `fn: Callable[..., str]`) and a registry. Tools: `search_papers(query, k=5) -> str` (calls your Phase 3 best `Retriever`, returns numbered chunks as text with `[paper_id, p. N]` headers, truncated to a character budget so the context stays under 8,192 tokens) and `get_paper_abstract(paper_id) -> str`. Both must return an error string, never raise, for bad input (unknown id, empty query), because the model needs to see the error to recover. Also keep the raw `ScoredChunk`s in a side list so `Answer.retrieved` can be built.
2. `loop.py`: `class AgentLoop` implementing `Pipeline.answer`. State: `messages`, `evidence` (chunks seen, dedup by chunk id, kept in first-seen order with their best score), `trace`. Pseudocode:
```
messages = [system(prompt), user(question)]
for step in range(max_llm_calls):
    reply = call_model(messages, mode)        # native tool_calls OR json action
    record StepRecord(...)
    if reply wants a tool:
        validate tool name and arguments against the schema
        if invalid: append an error observation ("Unknown tool X. Available: ...") and continue
        result = tool.fn(**args); append observation; continue
    if reply is a final answer: break
else: force a final answer from the evidence so far (one last call with tools disabled)
build Answer: text, citations (parse_citations), refused (is_refusal), retrieved = ranked evidence top 20, context_ids = top_n sent
```
3. Rank `Answer.retrieved` by best retrieval score across all calls (this is what recall metrics see). Document this choice; a different merge changes the metric.
4. The final answer must obey the Phase 1 rules: cite `[paper_id, p. N]`, the fixed refusal sentence when the evidence does not contain the answer. Simplest and best for the small model: when the loop decides to answer, hand the collected top_n chunks to your existing `Generator` with `answer_v1` instead of letting the loop's own message history produce the final text. Compare both ways once (a quick experiment, record it).
5. Step limit and repair: at most `max_llm_calls`; at most 2 consecutive invalid actions before aborting to the forced final answer.
6. Tests with `FakeLLM`: scripted tool call then final answer; unknown tool name recovers; malformed args recovers; step limit hit produces a forced answer; evidence dedup; `Answer.trace` has one record per model call.
**Hints for the tutor:** Walk through one real trace line by line. Explain why the loop owns the stop condition, not the model. Check question: "What happens to the context window after 6 tool results, and what does your truncation budget protect against?"
**Acceptance check:** `uv run rag agent ask --config configs/agent_loop.yaml "<a multi-hop question from your set>"` prints the answer with citations, the route of tool calls, and a per-step latency table; `uv run pytest tests/test_agent_loop.py -q` passes; `uv run rag eval retrieval` is not applicable to the loop (it is a Pipeline, not a Retriever); instead run `uv run rag eval run configs/agent_loop.yaml` on a 40-question dev slice (add `--limit 40` if your CLI supports it, otherwise a temporary smaller questions file; check your Phase 2 CLI) and record numbers.
**Common pitfalls:** unbounded message history (every tool result stays in context); tool results echoing prompt-injection text from PDFs (treat tool output as data; the system prompt says so); returning more than 5-8 chunks per search; the model repeating the same search forever (detect identical consecutive queries and return "already searched; refine or answer"); mutating state across questions (build a fresh loop state per `answer` call).

### Step 3: Tool-calling failure analysis and fixes

**Goal:** classify every failure on 60 real questions, then fix the top causes and re-measure.
**Why:** "measuring and fixing small-model tool-calling mistakes is a key skill" (roadmap). It is also a strong interview story.
**Mode:** `YOU WRITE` the classifier and the fixes; `AI MAY WRITE` the table-printing.
**Files:** `src/rag/agents/failure_analysis.py`, `notes/tool-failures.md`, `eval/agent_dev_questions.txt` (60 qids: 20 single, 20 multihop, 10 comparison, 10 unanswerable; fixed, committed).
**Instructions:**
1. Run the Step 2 loop on the 60 dev questions in native mode and JSON mode. Keep every trace.
2. Failure taxonomy (code assigns labels from the trace, then you hand-check 20): `no_call_needed_call` (called a tool for a trivial question), `missing_call` (answered without retrieving an answerable question), `wrong_tool`, `bad_json`, `bad_args` (schema violation), `hallucinated_arg` (paper id not in corpus), `repeat_loop` (same call twice), `premature_answer` (answered after 1 search when evidence was incomplete), `ignored_observation` (answer contradicts or ignores tool output), `step_limit`.
3. Tabulate counts per mode. Pick fixes, one at a time, re-running the 60 questions after each (an experiment: see A.5):
   - **Better tool descriptions:** state when to use and when not to, with one example argument; keep each under 40 words.
   - **Fewer tools:** merge the two tools into one `search_papers`; drop `get_paper_abstract` unless a question needs it.
   - **Constrained JSON:** switch from native calls to the JSON-action schema with an `action` enum.
   - **Argument validation with retry message:** reject and tell the model exactly what was wrong, once.
   - **Prefilled structure:** for multi-hop, the decomposition is done by a dedicated step (Step 6), not by the loop.
4. Record before/after rates and the effect on correctness for the 60 questions with your judge.
**Hints for the tutor:** Ask: "Which failure costs the most seconds, and which costs the most accuracy? They are often different ones." Explain why fewer tools helps (less to choose among, shorter prompt, fewer tokens to attend to).
**Acceptance check:** `uv run python -m rag.agents.failure_analysis runs/agents/dev_traces.jsonl` prints a count table by label and mode; `notes/tool-failures.md` shows a before/after table for at least three fixes.
**Pitfalls:** judging fixes on the same 60 questions you tuned on (you will overfit; use only the 60-question dev slice for tuning, and evaluate final variants on the full set in Step 10); tuning prompts and changing the retrieval chain at the same time.

### Step 4: LangGraph skeleton, state and step budget

**Goal:** a LangGraph graph with state, a budgeted LLM-call wrapper and a trivial retrieve-then-answer path that already passes through `rag eval run`.
**Why:** one new thing at a time: first prove the framework reproduces Phase 3 numbers with no agent behaviour.
**Mode:** `AI MAY WRITE` the boilerplate (graph construction, `StateGraph` wiring, `compile`). `YOU WRITE` the state schema and the budgeted call wrapper.
**Files:** `src/rag/agents/state.py`, `src/rag/agents/graph.py`, `src/rag/agents/nodes.py` (or a `nodes/` package if it grows), `src/rag/agents/llm_step.py`, `configs/agent_graph_min.yaml`, `tests/test_graph_min.py`; dependency group `agents`: `langgraph`, `langgraph-checkpoint-sqlite`, `ddgs` (check the current package name for DuckDuckGo search: `check: pip index versions ddgs`; it was renamed from `duckduckgo-search`). Never in CI's default install.
**Instructions:**
1. `state.py`: `AgentState(TypedDict)` with: `question: str`, `history: list[dict]` (previous turns), `route: str`, `sub_questions: list[str]`, `evidence: list[ScoredChunk]` (reducer: merge and dedup by chunk id keeping the best score; write it as a plain function used in `Annotated[list, merge_evidence]`), `grades: dict[str, str]`, `rewrites: int`, `refines: int`, `draft: str`, `check: dict`, `trace: Annotated[list[StepRecord], operator.add]`, `llm_calls: int`, `final: Answer | None`.
2. `llm_step.py`: `call_llm(state, name, messages, json_schema=None) -> (ChatResult, StepRecord)` that increments `llm_calls`, times the call, builds the `StepRecord`, and raises `BudgetExceeded` when `llm_calls >= max_llm_calls` (a conditional edge catches it and jumps to a `force_finish` node). Nodes call your `LLMClient`, not a LangChain chat model, so thinking-off, stripping and token accounting stay in one place. (You may try `ChatOllama` as a side experiment; record whether it respects thinking-off.)
3. Nodes for this step: `retrieve` (Phase 3 `Retriever`, k = 20, evidence merge), `generate` (your `Generator` with top_n from evidence), `finish` (build `Answer`). Edges: START -> retrieve -> generate -> finish -> END.
4. `GraphPipeline.answer(question)`: create initial state, `graph.invoke(state, config={"configurable": {"thread_id": qid_or_uuid}, "recursion_limit": N})`, return `state["final"]`. No checkpointer yet.
5. Evaluate: `rag eval run configs/agent_graph_min.yaml` and `rag eval compare configs/best_p3.yaml configs/agent_graph_min.yaml`. Expectation: no clear difference (the graph does nothing extra). If it differs, find out why before continuing (a different merge order, top_n, prompt).
**Hints for the tutor:** Draw the graph on paper. Explain what a superstep is and why `recursion_limit` counts node executions, not LLM calls. Check question: "Why does the evidence reducer dedup by chunk id, and what would happen to recall metrics without it?"
**Acceptance check:** `uv run pytest tests/test_graph_min.py -q` passes (FakeLLM + FakeRetriever); `rag eval compare` prints "no clear difference" for correctness and recall@5 versus the Phase 3 best (or you can explain the gap).
**Pitfalls:** LangGraph API names move between versions (`check` the docs for `StateGraph`, `add_conditional_edges`, `START`/`END`); returning the full state from a node instead of a partial update; mutable default lists in state; a node returning a key not in the schema (silently dropped or an error depending on version).

### Step 5: Router (retrieve / answer directly / web search)

**Goal:** a first node that classifies the question and picks a path.
**Why:** skipping retrieval for non-research questions saves seconds; web search extends coverage but is never scored.
**Mode:** `YOU WRITE` (route prompt, schema, conditional edge, web tool wrapper).
**Files:** `prompts/agent_route_v1.txt`, `src/rag/agents/route.py`, `src/rag/agents/web.py`, `eval/router_cases.jsonl`, `tests/test_route.py`.
**Instructions:**
1. Routes: `retrieve` (needs the papers), `direct` (greeting, thanks, a question about the assistant itself, or arithmetic), `web` (explicitly about something outside the 150 papers: news, a library's latest release, a paper not in the corpus). Structured output: Pydantic `RouteDecision(reason: str, route: Literal["retrieve","direct","web"])`, passed as `json_schema`. `reason` comes first.
2. **Bias toward `retrieve`.** The project's rule is: a question outside the papers gets a refusal, not a guess. So `direct` must only handle conversation, never knowledge, and "I don't know whether it's in the papers" must route to `retrieve`. Encode this in the prompt and the fallback (invalid JSON after one retry -> `retrieve`).
3. `web.py`: wrap the DuckDuckGo search package behind `web_search(query, n=5) -> list[{title,url,snippet}]` and fetch nothing else. Snippets are untrusted text. If `allow_web` is false (the default and the setting in every evaluated config) the router prompt does not offer `web`, and the conditional edge maps any `web` output to `retrieve`. Web answers carry source URLs, not `[paper, page]` citations, and `Answer.route = "web"` so they can never enter a score card.
4. Human approval before a web search is Step 9; for now `hitl: false`.
5. `eval/router_cases.jsonl`: 60 hand-written cases (20 per route, plus 10 tricky ones such as "Hi, can you compare DPR and ColBERT?" which must be `retrieve`). Measure route accuracy, and the false-direct rate on real eval questions (any eval question routed to `direct` is a bug). Report both.
**Hints for the tutor:** Explain precision versus recall for the router: a false `direct` costs a wrong answer, a false `retrieve` costs only seconds, so the fallback and the prompt bias are asymmetric on purpose. Check question: "Why must the router never see `web` as an option during scoring?"
**Acceptance check:** `uv run python -m rag.agents.route --eval eval/router_cases.jsonl` prints accuracy per route and the confusion matrix; on the real test questions the false-direct rate is 0 (print the count).
**Pitfalls:** a router that answers the question itself; including the corpus size or paper titles in the prompt (wasted context); the web mode silently active in an eval config; stale snippets leaking into chunks.

### Step 6: Query decomposition for multi-hop

**Goal:** split multi-hop and comparison questions into focused sub-questions, retrieve for each, and merge the evidence.
**Why:** this is the main place agentic RAG should beat Phase 3 retrieval, and what "Done when" checks.
**Mode:** `YOU WRITE` (prompt, schema, merge policy, retrieval loop).
**Files:** `prompts/agent_decompose_v1.txt`, `src/rag/agents/decompose.py`, `src/rag/retrieval/decomposed.py`, `tests/test_decompose.py`.
**Instructions:**
1. Schema: `Decomposition(reason: str, needs_decomposition: bool, sub_questions: list[str])` with a 1-3 item cap. Prompt: split only when the question needs facts from different papers/sections or compares entities; each sub-question must be self-contained (names the method/dataset explicitly, no pronouns), as the question-generation guidelines in Phase 2 required.
2. Node `decompose`: if `needs_decomposition` is false, `sub_questions = [question]`.
3. Node `retrieve_multi`: for each sub-question call the retriever with k = 20 (sequentially), merge with per-sub-question **round-robin interleaving** so each sub-question keeps its top chunks in the final top_n (otherwise one sub-question's high scores crowd out the other's; this is the crucial design choice, write the rule and test it). Then also retrieve with the original question and include it as one more list in the interleave.
4. Expose the same logic as a `Retriever` (`DecomposedRetriever(inner, llm, ...)`) in `src/rag/retrieval/decomposed.py`, so `rag eval retrieval` can screen it in minutes (decompose calls need the 4B model, so it is slower than Phase 3 screens but needs no judge). This follows the Phase 3 pattern where query rewriting wrappers are retrievers.
5. Cache decompositions by question text + prompt version + model through `run_batch`-style JSONL, so reruns and ablations do not repeat model calls.
6. Evaluate retrieval: `rag eval retrieval configs/agent_decompose_retriever.yaml` versus Phase 3 best, reading **multihop and comparison** rows first (full recall@5/10/20, nDCG@10).
**Hints for the tutor:** Work the A.3.4 example with the learner's own numbers once available. Common failure: sub-questions that drop key terms or add invented ones. Check question: "Why can decomposition hurt single-fact questions, and how does `needs_decomposition` limit that?"
**Acceptance check:** `uv run rag eval retrieval configs/agent_decompose_retriever.yaml` prints metrics per type; `uv run rag eval compare` against Phase 3 best shows the paired difference on multihop/comparison; unit tests pass for interleave order and cache reuse.
**Pitfalls:** the retriever interface is stateless and quick, but a decomposing retriever calls a 4B model: keep the answer model name in the config so the hash changes with it; evaluating on unanswerable questions (they have no evidence and are skipped by recall metrics, but check the answer-level refusal rate later); sub-questions carrying the whole original question.

### Step 7: Corrective RAG (grade, rewrite, retry)

**Goal:** grade retrieved chunks, and if too few are relevant, rewrite the query and retrieve again (at most `max_rewrites`).
**Why:** catches retrieval misses before generation. Also yields a cheap signal for refusal: if nothing relevant is found after retries, refuse.
**Mode:** `YOU WRITE` (grading prompt, thresholds, rewrite prompt, loop logic).
**Files:** `prompts/agent_grade_v1.txt`, `prompts/agent_rewrite_v1.txt`, `src/rag/agents/grade.py`, `eval/grader_labels.jsonl`, `tests/test_grade.py`.
**Instructions:**
1. **Grader design.** Per chunk, grading prompt input: sub-question + chunk text; Pydantic `ChunkGrade(reason: str, verdict: Literal["relevant","irrelevant"])`. Grading 8 chunks one by one costs 8 calls; options: (a) one call per chunk, only on the top 8 (accurate, slower), (b) one call listing all 8 chunks and returning a list of verdicts (faster, less reliable). Implement (a) first and (b) as an ablation; log seconds for both.
2. **Decision rule.** Let `r` = number of relevant chunks among the graded top 8. If `r >= 2` (parameter `min_relevant`), proceed to generate with only relevant chunks (plus keep order by score). If `r < 2` and `rewrites < max_rewrites`, rewrite; else if `r == 0` after retries, route to refusal (generate with the standard refusal sentence, no model call needed); else generate with the best available.
3. **Validate the grader like you validated the judge.** Hand-label 100 (question, chunk) pairs from your dev questions (50 supporting, 50 retrieved-but-not-supporting, from a Phase 3 run). Save to `eval/grader_labels.jsonl` before running the grader. Report agreement, Cohen's kappa (reuse `rag.eval.select_judge` code), precision and recall of "relevant". Use the grader in the system only if kappa >= 0.5 (document your threshold; below it, grading adds noise and seconds).
4. **Rewrite prompt:** input = original/sub-question, the weak chunks' titles (not full text), and the previous queries; output `{reason, new_query}`; the prompt must forbid repeating a previous query and ask for specific terminology likely in the paper (method names, dataset names, metric words). Keep a `queries_tried` list to detect repeats in code.
5. Wire it into the graph: `retrieve -> grade -> (generate | rewrite -> retrieve)`, a conditional edge reading `grades` and `rewrites`.
**Hints for the tutor:** Explain false positives versus false negatives for the grader: a grader that says "irrelevant" too often triggers rewrites that make things worse and cost seconds. Check question: "If the grader has recall 0.9 and precision 0.5 for 'relevant', what happens to the generator's input?"
**Acceptance check:** `uv run python -m rag.agents.grade --eval eval/grader_labels.jsonl` prints kappa, precision, recall; `uv run pytest tests/test_grade.py -q` passes (rewrite stops after `max_rewrites`; repeated query detected; zero-relevant path produces the refusal sentence).
**Pitfalls:** grading on the generator's `top_n` chunks only after truncation; letting the rewrite step see the expected answer (never; it sees only question and retrieval state); a rewrite loop that restarts decomposition (rewrite applies per sub-question); counting graded-irrelevant chunks as evidence for `Answer.context_ids`.

### Step 8: Self-check with a step limit

**Goal:** after drafting, check "grounded" and "complete"; if either fails, do one refinement (retrieve the missing piece and redraft) or refuse.
**Why:** targets faithfulness and completeness without a stronger model.
**Mode:** `YOU WRITE`.
**Files:** `prompts/agent_check_v1.txt`, `src/rag/agents/selfcheck.py`, `tests/test_selfcheck.py`.
**Instructions:**
1. Schema: `SelfCheck(reason: str, grounded: bool, complete: bool, missing: str)`; `missing` is a short search query for the missing information when `complete` is false.
2. Inputs: the question, the draft, the context chunks (the same ones the generator saw). Do **not** include the reference answer or retrieval scores.
3. Policy: grounded and complete -> finish. Not grounded -> one redraft with an instruction to remove unsupported claims (cheapest fix); if still ungrounded, refuse only if the answer has no supported claims (otherwise return the shortened answer). Not complete and `refines < max_refine` -> retrieve `missing` as a new query, merge evidence, redraft; else finish with the current draft.
4. Hard limits live in code: `max_refine` and the global `max_llm_calls`. Log how often each branch fires.
5. Measure the self-check's own accuracy: on 60 answers you hand-labelled in Phase 2 (`eval/human_labels.jsonl`, faithfulness field) compute agreement/kappa of `grounded` versus your label. If it is near chance, report that and keep it only if the end-to-end score justifies it.
**Hints for the tutor:** The same model that wrote the draft is checking it, so errors correlate (self-preference). That is the limit of the idea and why it is measured. Check question: "Why are the step limit and the stop condition both in code rather than in the prompt?"
**Acceptance check:** `uv run pytest tests/test_selfcheck.py -q` passes (loops end at the limit; ungrounded -> redraft; complete=false triggers exactly one extra retrieve); a printed table on the 60 labelled answers shows self-check agreement with your faithfulness labels.
**Pitfalls:** a check that always says "grounded"; the redraft growing the context past 8,192 tokens; the check passing the judge's own prompt wording (do not copy `judge_faithfulness_v1`; the point is an independent signal, and copying makes the evaluation circular).

### Step 9: Structured output, memory and human-in-the-loop

**Goal:** every decision node uses Pydantic structured output with validation and one repair retry; multi-turn memory via a SQLite checkpointer; interrupts for approval.
**Why:** this is what makes the agent usable interactively, and it is what Phase 9's API will wrap.
**Mode:** `YOU WRITE` the structured-output helper and the interrupt logic; `AI MAY WRITE` checkpointer setup and the chat CLI.
**Files:** `src/rag/agents/structured.py`, `src/rag/agents/memory.py`, `src/rag/agents/cli_chat.py`, CLI `rag agent chat [--thread T]`, `data/agent_memory.sqlite` (git-ignored), `tests/test_structured.py`, `tests/test_hitl.py`.
**Instructions:**
1. `structured.py`: `call_structured(llm, messages, model_cls, retries=1) -> model_cls`. Pass `model_cls.model_json_schema()` as `json_schema`, parse with `model_validate_json`. On `ValidationError`, append one message stating the error text and retry once. After the last failure return a typed **safe default** supplied by the caller (route -> retrieve, grade -> relevant? no: choose the default that costs seconds rather than accuracy, and write why). Count repairs in the trace note. All decision nodes (route, decompose, grade, rewrite, check) go through this one function.
2. **Memory.** Compile the graph with `SqliteSaver` (import from `langgraph.checkpoint.sqlite`; context-manager or connection constructor depends on version: `check` the checkpointer docs). `thread_id` identifies a conversation. Add a first node `condense`: if `history` is non-empty, rewrite the follow-up into a standalone question (`{reason, standalone_question}`), e.g. "What are its limitations?" becomes "What are the limitations of ColBERTv2 as reported in <paper>?". The follow-up must retain named entities from history. Keep only the last 3 turns of history in the prompt to protect the context window.
3. **Evaluation isolation.** `GraphPipeline.answer` uses a fresh `thread_id` per question and no history, so evaluation never sees memory. The chat CLI uses a stable thread id.
4. **Human-in-the-loop.** When `hitl: true`: (a) before a web search, `interrupt({"type": "approve_web_search", "query": q})` and resume with `Command(resume={"approved": bool, "query": edited})`; (b) after the step limit or when `max_refine` is exhausted and the check still fails, `interrupt` with the draft and ask the user: "accept, refine with this hint, or refuse". Interrupts need the checkpointer and the same `thread_id` to resume. A node that interrupts is re-run from its start on resume, so any side effect before `interrupt()` in that node would repeat: put the `interrupt` first, or in its own node.
5. `rag agent chat` loop: read a line, run the graph with the thread id, if the result is an interrupt print the payload and prompt for input, then resume. `/new` starts a new thread.
**Hints for the tutor:** Explain checkpoints as "save state after each node". Have the learner kill the process mid-conversation and resume. Misconception: memory means the model remembers; here it is state you re-send.
**Acceptance check:** `uv run pytest tests/test_structured.py tests/test_hitl.py -q` passes (repair retry works; safe default returned; interrupt pauses and resume continues with the same thread). Manual: `uv run rag agent chat --thread demo`, ask a question, then "and what are its limitations?", quit, restart with `--thread demo` and ask another follow-up: it must still resolve the pronoun.
**Pitfalls:** passing a Pydantic class to a function that expects a dict schema; interrupting inside a `try/except` that swallows the interrupt signal (it is implemented with an exception; do not catch bare `Exception` around it); memory leaking into evaluation (re-used thread ids); SQLite file opened from several threads (check the checkpointer docs for the thread-safety flag).

### Step 10: Evaluation, ablations and latency per step

**Goal:** evaluate every variant on the full test set through `rag eval run`, with focus on multihop and comparison, and produce per-step latency.
**Why:** the phase's "done" criterion and the honest cost story.
**Mode:** `YOU WRITE` the per-step latency report script and the interpretation; `AI MAY WRITE` the configs.
**Files:** `configs/agent_*.yaml` (see experiments A.5), `src/rag/eval/agent_report.py`, CLI `rag eval agent-report CONFIG`, `tests/test_agent_report.py`.
**Instructions:**
1. For screening, use `rag eval retrieval` on the retriever-shaped variants (decomposed retriever). For anything involving grade/rewrite/self-check/route, only `rag eval run` works (answers). So decide finalists by the experiments' decision rules.
2. `agent_report.py` reads `runs/<hash>/answers.jsonl`, which now holds `trace`, and prints: per node mean/median/p95 `latency_ms`, share of total time, calls per question, tokens per question; fraction of questions per route; how often each branch fired (rewrite, refine, self-check fail); step-limit hits. Write to `runs/<hash>/agent_report.md` and log to MLflow as artifact and as metrics `lat_<node>_mean_ms`.
3. Per-type tables: for each variant show correctness, faithfulness, citation accuracy, refusal accuracy overall and on `multihop` and `comparison`; show deltas to Phase 3 best with paired-bootstrap intervals (`rag eval compare`). Add "seconds per question" next to every row: that is the cost-in-seconds column.
4. Overnight: `make eval-run CONFIG=configs/agent_full.yaml` etc., one variant per night; the runs are resumable.
5. Failure review: read 20 failed multi-hop answers from the best variant; classify (retrieval miss, decomposition wrong, grader wrong, generator wrong, refusal wrong). This goes in the report.
**Acceptance check:** `uv run rag eval agent-report configs/agent_full.yaml` prints the per-node table; `uv run rag eval compare configs/best_p3.yaml configs/agent_full.yaml` prints per-metric paired differences; all variants appear in MLflow with names `p7-<variant>-<hash>`.
**Pitfalls:** judging only overall (per-type intervals are about plus or minus 15 points with about 40 questions, so call per-type results indicative and lean on pooled multihop+comparison, about 70 questions, as a second view; decisions on overall scores per the Phase 2 rule); forgetting that the generator's `top_n` changed (8 vs 5), which confounds the comparison: run one control "Phase 3 best with top_n 8" so extra context is not mistaken for agent skill; keeping `allow_web` off.

### Step 11: Phase report
**Mode:** `YOU WRITE` using the template in A.9. **Acceptance check:** `reports/phase7.md` exists with all tables filled and links to MLflow run names.

## A.5 Experiments to run and record

All use the Phase 2 harness; MLflow run name `p7-<id>-<config hash>`; the Phase 3 best (P3B) is the fixed baseline; model `qwen3.5-4b`, temperature 0, seed 0, test set version fixed.

| ID | What changes | Fixed | Metric | Decision rule |
|---|---|---|---|---|
| E0 | LangChain, LlamaIndex rebuild vs hand-written P3B | prompts, models, test set | `rag eval retrieval` metrics then `rag eval run` scores, build hours, LOC | Report. Keep frameworks if score parity (no clear difference) and lower build effort; else document why not |
| E1 | tool-call mode: native / reasoning_effort none / JSON-action (Step 1.3 and loop) | tools, 30-case probe | valid-call rate, tool-correct rate, leaked-think rate | Pick the mode with the highest tool-correct rate; break ties by lower latency |
| E2 | tool count: 2 tools vs 1 merged tool | mode from E1 | failure rate by label, dev-slice correctness | Fewer tools if failure rate falls without lower correctness |
| E3 | tool descriptions v1 vs v2 (when/when-not + example) | E1/E2 choice | same | Keep v2 if failures fall by >= 5 points on 60 dev questions (indicative only) |
| E4 | loop vs LangGraph minimal | everything | correctness etc. on the full set | Expect no clear difference; if different, debug before continuing |
| E5 | router on/off | graph min | route accuracy, false-direct rate, seconds/question | Keep only if false-direct is 0 on eval and it saves seconds on `direct` cases |
| E6 | decomposition on/off (as retriever and in graph) | P3B retriever, top_n 8 | full recall@5/10/20, correctness on multihop+comparison, seconds | Keep if paired interval of the pooled multihop+comparison correctness or recall excludes 0 in the positive direction |
| E7 | grading on/off; per-chunk vs batched grading | E6 choice | kappa of grader; correctness; refusal accuracy; seconds | Keep if kappa >= 0.5 and end-to-end not worse; choose batched only if kappa within 0.05 and faster |
| E8 | max_rewrites 0 / 1 / 2 | E7 | correctness, seconds, fraction of questions rewriting | Smallest value whose gain is not beaten by the next |
| E9 | self-check on/off; max_refine 0 / 1 | E8 | faithfulness, citation accuracy, completeness-related correctness, seconds | Keep only if faithfulness or correctness gain's interval excludes 0 |
| E10 | control: P3B with top_n 8 | P3B | all | Baseline for fairness of E6-E9 comparisons |
| E11 | full agent vs E10 and P3B | all | all metrics, overall and multihop/comparison, seconds per question | The phase-level conclusion: where the extra steps pay off |
| E12 | (optional) fine-tuned answer model from Phase 6 inside the agent | E11 | same | Report only |

Log per run: config YAML, hash, test-set version, judge, mean steps per question, mean seconds per question, p95 seconds.

## A.6 Checkpoint quiz (12 questions; answers in A.11)

1. Describe the five steps of a tool call from schema to tool result. Which one does the model perform and which does the server perform?
2. Why does constrained decoding eliminate bad JSON but not wrong tool choices?
3. In the A.3.4 example, recompute the full-recall probability if the second sub-question's recall drops to 0.5. Is decomposition still better than 0.42?
4. Your state has `evidence: list` with no reducer, and two nodes each return `{"evidence": [...]}` in one superstep. What goes wrong? What reducer would you write?
5. What does `recursion_limit` count, and why do you still need your own `llm_calls` budget?
6. A resumed graph re-runs the interrupted node from its beginning. What bug does this cause if the node sent an email before calling `interrupt`?
7. The router sends 3 of 200 real eval questions to `direct`. Why is this a bug, whichever route would have been right, and what does it do to refusal accuracy?
8. A grader has precision 0.5 and recall 0.9 for "relevant". Describe the effect on generation and on seconds per question.
9. Why must evaluation use a fresh `thread_id` per question?
10. Code reading: `merge_evidence(old, new)` dedups by chunk id but keeps the first score seen rather than the best. What happens to `Answer.retrieved` ordering and to nDCG@10?
11. Why is the self-check weaker than a separate judge, and what does that mean for using the judge's faithfulness score to evaluate the self-check?
12. Your agent improves multi-hop correctness by 6 points with a paired interval [-2, +14] and costs 12 more seconds. What do you report, and what would you do next?

## A.7 Reading list

| Item | What to look for | Step |
|---|---|---|
| ReAct (Yao et al., 2022) | the thought/action/observation loop and failure modes of loops | 2 |
| Anthropic, "Building effective agents" | workflows vs agents; prefer the simplest design | 2, 4 |
| Corrective RAG / CRAG (Yan et al., 2024) | retrieval evaluator, the corrective actions, what the ablations show | 7 |
| Self-RAG (Asai et al., 2023) | reflection tokens for retrieve/support/useful; compare with your prompted check | 8 |
| LangGraph docs: concepts (state, reducers, persistence, interrupts) | exact current API for the pieces in steps 4, 9 (`check: docs.langchain.com/oss/python/langgraph`) | 4, 9 |
| Ollama docs: tool calling and structured outputs | what the server supports | 1.3 |
| Self-Ask (Press et al., 2022) and IRCoT (Trivedi et al., 2022) | decomposition and interleaving retrieval with reasoning for multi-hop | 6 |
| HotpotQA (Yang et al., 2018) | what multi-hop questions look like and why they are hard | 6 |
| LangChain LCEL and LlamaIndex docs (retrievers, query fusion) | how each frames the pipeline | 0 |

## A.8 Interview prep

1. **"Walk me through how an agent decides to call a tool."** Schema rendered into the prompt, model emits structured text, the server parses it, your code validates and dispatches. Cite: "in my probe, native calls on a 4B local model were valid X% and constrained JSON Y%".
2. **"What went wrong with a small model's tool calling and how did you fix it?"** Failure taxonomy table; top failure was `<label>` at N%; fixes (descriptions, fewer tools, JSON mode) moved the failure rate from A to B on 60 dev questions; caveat on overfitting to the dev slice.
3. **"Why LangGraph, and why write the loop by hand first?"** Hand loop showed what state and stop conditions are; LangGraph adds checkpointing, interrupts and structure; parity check E4 showed no clear difference.
4. **"Did the agent beat plain retrieval? Where?"** Quote pooled multihop+comparison delta with interval, and seconds per question; say where it did not help (single-fact) and why.
5. **"How do you stop an agent from looping forever?"** Hard `max_llm_calls`, per-feature limits (rewrites, refines), repeat-query detection, recursion limit, forced final answer.
6. **"How did you evaluate an agent with a pipeline-shaped harness?"** `Pipeline.answer` interface, `retrieved` top 20 merged by best score, trace field, isolation of threads, control experiment with equal `top_n`.
7. **"How did you validate the grader or self-check?"** 100 hand labels, kappa; threshold; what happened when it was below.
8. **"What does an extra agent step cost, and when is it worth it?"** Per-node seconds table; decision rule with paired interval.
9. **"LangChain/LlamaIndex vs your own code?"** The `framework-tradeoffs` findings: parity numbers, hidden defaults, build hours.
10. **"How do you handle memory and human approval?"** SQLite checkpointer keyed by thread id, condense node, `interrupt` + `Command(resume=...)`, side effects before interrupts.
11. **"How do you keep web search out of your evaluation?"** `allow_web: false`, router never offers it, `Answer.route` flagged, Non-Goals.

## A.9 Phase report template (`reports/phase7.md`)

```markdown
# Phase 7 report: Agentic RAG
Date range: ...   Hours spent: ...   Ollama version: ...   LangGraph version: ...

## 1. Summary (5 lines)
What was built; headline result on multihop+comparison; headline cost in seconds.

## 2. Framework rebuild (Step 0)
| Variant | LOC | Build hours | recall@5 | Correctness | Diff vs hand-written (95% CI) |
|---|---|---|---|---|---|
| Hand-written P3B | | | | | n/a |
| LangChain LCEL | | | | | |
| LlamaIndex | | | | | |
Hidden defaults found: ...   Verdict: ...   (link notes/framework-tradeoffs.md)

## 3. Tool calling
Probe table (mode x valid/tool-correct/args/leaked-think). Mode chosen and why.
Failure taxonomy before/after fixes (counts). Ollama/Qwen version caveats.

## 4. Agent components
Router accuracy and false-direct rate. Decomposition effect (recall on multihop/comparison).
Grader kappa/precision/recall. Rewrite stats. Self-check agreement. Branch firing rates.

## 5. Results (full test set)
| Variant | Correctness | Faithfulness | Citation | Refusal acc | Multihop+comparison correctness | s/question (median, p95) |
Control (P3B top_n 8) row included. Deltas with 95% CI.

## 6. Per-step latency (table from agent_report)
## 7. Failure review of 20 multi-hop failures (categories and counts)
## 8. What surprised me / negative results
## 9. Decisions carried to Phase 8 and 9
MLflow run names: ...
```

## A.10 Definition of done (Phase 7)
- [ ] Step 0 done within the time box; `notes/framework-tradeoffs.md` written; both framework variants evaluated with `rag eval run`.
- [ ] `notes/tool-probe.md` and `notes/tool-failures.md` contain measured tables.
- [ ] Hand-written loop works via `rag agent ask`, with tests, and has numbers on the dev slice.
- [ ] LangGraph agent with router, decomposition, CRAG, self-check, structured outputs, SQLite memory, HITL interrupts; unit tests pass with `FakeLLM`; CI is green without the `agents` or `frameworks` groups installed (or those tests are skipped cleanly).
- [ ] `rag eval run configs/agent_full.yaml` completes; `rag eval agent-report` prints per-step latency.
- [ ] Control experiment (P3B at top_n 8) done; E11 shows where steps pay off and where they do not.
- [ ] Grader and self-check measured against hand labels.
- [ ] Web mode never appears in any score card (`Answer.route != "web"` in all eval answers; add an assertion in the score card code).
- [ ] `reports/phase7.md` complete; quiz done.
- [ ] Done-when from the roadmap: the agent beats Phase 3 retrieval on multi-hop questions with a paired interval excluding zero, **or** the report explains with data why it did not.

## A.11 Answers (tutor only)

1. (1) you send tool schemas with messages; (2) the server renders them into the chat template; (3) the model generates call text; (4) the server parses it into `tool_calls`; (5) you run the tool and send a `tool` message. The model does step 3 only; steps 2 and 4 are the server's, 1 and 5 are yours.
2. Constrained decoding masks tokens that would break the schema, so the output always parses. The choice of which `action` value or what argument to put is still the model's, and the mask does not know which is correct.
3. 0.85 x 0.5 = 0.425, about the same as 0.42; decomposition's advantage vanished because the second sub-question is now the weak link. Lesson: it helps only if focused queries retrieve better than the combined one.
4. Without a reducer the later write overwrites (or the graph raises an invalid-update error for concurrent writes to the same key, depending on version), losing evidence. A reducer that concatenates then dedups by chunk id and keeps the best score.
5. It counts supersteps (node executions) and stops runaway graphs with an error. It does not count model calls, which vary per node and are what costs seconds; some nodes make no call. So keep an explicit call budget.
6. The email is sent again on every resume, since execution restarts at the top of the node. Put side effects after the interrupt or in a later node, or make them idempotent.
7. Eval questions are about the papers; `direct` skips retrieval so the answer comes from memory (the closed-book filter removed questions the model can answer from memory), so it is wrong or an unsupported guess. For unanswerable questions it would guess instead of the refusal sentence, lowering refusal accuracy.
8. Recall 0.9 means most relevant chunks are kept, but precision 0.5 means half the "relevant" chunks are noise, so the generator sees distracting context and the grader provides little filtering. Grading still costs one call per chunk, so seconds rise with little benefit.
9. Memory would carry earlier questions into later ones, contaminating answers and making results order-dependent and not reproducible.
10. Keeping the first score means a chunk found later with a higher score ranks too low; `Answer.retrieved` order differs from the best-score order, so recall@k and nDCG@10 are underestimated for those chunks. Always keep the max.
11. The same model wrote and checks the draft so errors correlate, and it sees the same context. The judge is a different, validated model with a different prompt. To avoid circularity, never reuse the judge prompt in the self-check, and compare self-check verdicts to your human labels, not only to the judge.
12. The interval includes zero: report "+6 [-2, +14], no clear difference" and the 12 s cost; do not call it an improvement. Next: check the pooled multihop+comparison subset (more questions), look at failures, or run on added questions if the budget allows.

---

# PART B: Phase 8, Multi-Agent Research System and MCP

Summary: you build a deep-research pipeline that takes a topic ("hybrid retrieval and rank fusion") and writes a cited literature review from your 150 papers. A planner splits the topic into sub-questions, researchers collect quoted evidence for each, a writer drafts the review from those notes only, and a critic checks every citation against the source text and sends bad sections back. You evaluate the reports (citation accuracy and coverage against a hand-made key-paper list for 10 topics) and compare against single-agent baselines. Separately, you expose your search, paper lookup and citation-checking as an MCP server and connect it to Claude Code.

## B.2 At a glance

**Time box:** weeks 19 to 20 (about 20 hours).

| Step | Topic | Hours |
|---|---|---|
| 1 | Topics and hand-made key-paper lists (10 topics) | 3 |
| 2 | Baselines (one-shot and single-agent review) | 2 |
| 3 | Research state and artifacts | 1 |
| 4 | Planner | 1.5 |
| 5 | Researchers (logical fan-out, sequential execution) | 2.5 |
| 6 | Writer | 2 |
| 7 | Critic: citation verification and revision loop | 3 |
| 8 | Report evaluation (citation accuracy, coverage) | 3 |
| 9 | MCP server design and implementation | 3 |
| 10 | Inspector test, Claude Code connection, demo | 1.5 |
| 11 | Experiments and report | 3 (+ overnight runs) |

**Prerequisites:**
- Phase 7: a working `Pipeline`/agent with the Phase 3 best retriever, `StepRecord` trace, structured output helper (`structured.py`), the budgeted LLM call wrapper, and your validated judge.
- Phase 2: the **citation grader** (`prompts/judge_citation_v1.txt`) with a kappa result. Citation support in this phase reuses it, so if its kappa was below 0.6 say so in the report; the metric is then marked "not validated".
- Node.js available for MCP Inspector (`brew install node`; `check: node --version`). Claude Code installed (you already use it).

**What you will be able to explain afterwards:**
- The orchestrator-worker pattern, map-reduce with LangGraph's `Send`, and why a critic needs a different job than the writer.
- Why "parallel" researchers here are a logical design and run one at a time on one model.
- How to check a citation mechanically (does the paper/page exist, does the quote appear) and semantically (does the passage support the claim).
- How to measure a report: citation accuracy, hallucinated-citation rate, key-paper coverage, with honest uncertainty from 10 topics.
- What MCP is (client, server, tools, resources, prompts, transports), how to design tools an LLM client can use well, and how to test them.
- How your own local retrieval can be used by Claude Code without the code calling any paid API.

**Runs overnight:** the multi-agent runs for 10 topics (each topic involves roughly 30-80 model calls; plan 20-60 minutes per topic on the Air, so a full 10-topic run per variant is about 4-10 hours) and the report-judging pass. All stages save per-topic artifacts and resume.

## B.3 Concepts primer

### B.3.1 Orchestrator-worker multi-agent systems
Anthropic's multi-agent research write-up describes a lead agent that plans and spawns sub-agents that search in parallel with separate context windows, then a synthesis step. Two ideas matter for you: (1) **separate context windows** let each worker read lots of material without filling one shared context, which is exactly your 8,192-token limit problem; (2) the cost is more total model calls, so it is only worth it for broad questions. You run the same shape locally.

"Parallel" on your Mac: one model in memory, one request at a time. So researchers are **logically independent** (no shared state, can be reordered or distributed) but executed sequentially. You still draw the graph with fan-out so it would parallelise on a bigger server. Running several 4B requests at once only multiplies KV cache memory and does not speed anything up on one GPU-less laptop. In LangGraph this is the `Send` API (map-reduce); set the graph's maximum concurrency to 1 in the run config (`check: LangGraph docs for max_concurrency in RunnableConfig`).

### B.3.2 Roles
- **Planner**: topic -> 4-6 self-contained sub-questions (structured output).
- **Researcher**: sub-question -> notes: a list of `Finding(claim, paper_id, page, quote)` with verbatim quotes of at most 50 words. Reuses Phase 7 retrieval and grading.
- **Writer**: notes -> report sections. Rule: every sentence with a claim carries a citation taken from the notes; no claims from model memory.
- **Critic**: for each (claim, citation), checks (1) mechanically that the paper and page exist and the quote is in the page text, (2) semantically with the citation grader that the cited passage supports the claim. Failing sections go back to the writer with specific complaints; limited rounds.
Why separate the critic from the writer: same-model errors correlate, but a fresh prompt with a narrow job and the actual source text catches many fabricated attributions. The mechanical check catches the rest without any model.

### B.3.3 Citation verification: two layers
- **Existence** (code, exact): `paper_id` is in `corpus/papers.lock.jsonl`; page number within the paper's page count; the cited quote, after whitespace and hyphenation normalisation (your Phase 2 `check.py` logic), is a substring of that page. Cost: zero model calls.
- **Support** (model): given the chunk text around the quote and the claim sentence, does the passage support it? This is your Phase 2 citation grader, an LLM judgement, validated by kappa.
A claim can have a real quote on a real page and still be unsupported by it. Layer 2 is what catches that.

### B.3.4 Report metrics (definitions you will implement)
For a report with `C` citations:
- **Hallucinated-citation rate** = share of citations failing existence.
- **Citation accuracy** = share of citations that pass existence **and** are judged supporting (stricter than Phase 2's, which only judged retrieved chunks).
- **Key-paper recall** (coverage) = |papers cited in the report ∩ key papers| / |key papers|; computed for `core` tier and for `all`.
- **Off-list share** = cited papers not on the key list / cited papers. Not "wrong": the key list is a hand-made minimum, so use it as information, and review a sample by hand.
- **Unsupported-claim rate**: sentences with no citation that make a factual claim (judge or heuristic: sentence contains digit/method name and has no bracket). Optional.
- **Cost**: seconds per report and model calls per report.
Uncertainty: only 10 topics. Bootstrap by resampling topics (and report per-topic values); intervals will be wide, say so. Citation-level accuracy has hundreds of citations, but they cluster by topic: resample topics, not citations.

### B.3.5 Hand-made key-paper lists
For each topic a human lists the papers a good review must cite. Rules: written **before** running any system, from your own reading of titles/abstracts in `corpus/papers.lock.jsonl`; two tiers: `core` (a review without them is clearly incomplete) and `peripheral`; 4-8 `core`, up to 6 `peripheral`. Never show the list to the planner or any prompt. A key list built from system output would be circular.

### B.3.6 MCP in one page
The Model Context Protocol lets an AI client (Claude Code, Claude Desktop, IDE assistants) call tools and read data from a server over JSON-RPC. A server exposes: **tools** (functions the model may call), **resources** (data addressed by URI, read by the client), **prompts** (templates the user can invoke). **Transports:** `stdio` (the client launches your server as a subprocess; messages on stdin/stdout; the right choice for local use) and **streamable HTTP** (a network server; supersedes the older SSE transport). Over stdio, anything you print to stdout corrupts the protocol stream, so logs go to stderr. The official Python SDK (`mcp` on PyPI) has a high-level `FastMCP` class (`from mcp.server.fastmcp import FastMCP`); decorate functions with `@mcp.tool()`; type hints and docstrings become the tool schema and description; `mcp.run()` defaults to stdio. The SDK's v1.x line was reported in maintenance mode with a v2 on the way, so pin the major version and check the docs: `check: https://py.sdk.modelcontextprotocol.io` and `uv add "mcp[cli]<2"` (verify the pin makes sense when you run it).

Tool-design lessons are the Phase 7 lessons again: the client model chooses tools from names and descriptions, so a small set of clearly named tools, each with a one-sentence "use when" description, clear argument names, bounded output size, and errors returned as readable text beat a large generic API.

## B.4 Steps

### Step 1: Topics and key-paper lists

**Goal:** 10 research topics with hand-made key-paper lists, committed before any system runs.
**Why:** coverage cannot be measured without ground truth, and ground truth must be independent of the systems under test.
**Mode:** `YOU WRITE` (entirely: this is the learning-critical judgement; the AI must not propose key papers).
**Files:** `eval/research_topics.jsonl`, `eval/README.md` (add a section), `src/rag/research/topics.py` (loader/validator, `AI MAY WRITE`), `tests/test_topics.py`.
**Instructions:**
1. Browse `corpus/papers.lock.jsonl` (titles, plus abstracts from `data/processed/documents-p*.jsonl`). Choose 10 topics the corpus can support (at least 8 papers relevant to each). Examples, adapt to your actual corpus: reranking approaches; dense vs sparse vs hybrid retrieval; query rewriting/expansion; contextual or late-interaction retrieval; evaluation of RAG systems and judges; agent tool use and failure modes; embedding training and hard negatives; long-context vs retrieval; citation and attribution in generated answers; efficiency of small models.
2. Record per topic: `{"topic_id": "t01", "title": "...", "brief": "one or two sentences scope", "core": ["2610.01234v1", ...], "peripheral": [...], "written_at": ISO date, "notes": "why these"}`. Keep the briefs neutral: the brief is what the system sees; `core`/`peripheral` are hidden.
3. Validate: all ids exist in the lock file; core 4-8; no id in both tiers; briefs under 60 words; topic ids unique. Commit now, with the commit hash recorded in the report, to show the lists predate system results.
4. Split: topics t01-t03 are **dev** (used to tune prompts); t04-t10 are **test** (never looked at while tuning). Write the split in the file.
**Hints for the tutor:** Explain why dev/test splitting applies to prompt tuning too. Ask: "What bias enters if you pick key papers after reading a system's output?"
**Acceptance check:** `uv run python -m rag.research.topics --check` prints 10 topics, tier sizes, and "all ids found"; `git log -1 -- eval/research_topics.jsonl` shows a commit before any `runs/research/` output exists.
**Pitfalls:** topics too narrow (3 relevant papers) or too broad; briefs that leak paper titles; changing lists after seeing results (if you must, version the file and say so).

### Step 2: Baselines

**Goal:** two baselines producing a report for the same briefs.
**Why:** the roadmap's done-when says multi-agent must beat a single agent on report metrics. Without a fair baseline the claim means nothing.
**Mode:** `YOU WRITE` the prompts; `AI MAY WRITE` the runner and CLI.
**Files:** `src/rag/research/baselines.py`, `prompts/review_oneshot_v1.txt`, `prompts/review_agent_v1.txt`, `configs/research_b0.yaml`, `configs/research_b1.yaml`, CLI `rag research run CONFIG [--topics t04,t05]`.
**Instructions:**
- **B0 one-shot RAG:** retrieve k = 30 for the brief with the Phase 3 best retriever, take the top 8 chunks that fit the context (state the rule), one model call writes a review with citations in the `[paper_id, p. N]` form. This is Phase 1 style generation with a bigger task.
- **B1 single agent:** the Phase 7 loop (or graph) with search tool, a larger call budget (e.g. 25), then one writing call from all collected evidence **truncated to the context budget** (state the rule). B1 shows what one agent can do without role separation.
- Both write `runs/research/<config-hash>/<topic_id>/report.md` and `trace.json` (calls, seconds). Use `run_batch`-style resumability keyed by topic id + config hash.
**Hints for the tutor:** Explain the 8,192-token limit as the central constraint: any single call sees at most about 6 chunks of 512 tokens plus prompt. Multi-agent helps by moving work across many small contexts; the writer works from short notes, not raw chunks.
**Acceptance check:** `uv run rag research run configs/research_b0.yaml --topics t01` produces `report.md` with at least 5 distinct citations; same for b1.
**Pitfalls:** giving the baselines a smaller call budget than the multi-agent system (record calls and seconds for each; report quality per hour as well); different retrievers across variants.

### Step 3: Research state and artifacts

**Goal:** typed models and an on-disk layout for each role's output.
**Mode:** `AI MAY WRITE` models and persistence; `YOU WRITE` the field choices review (decide what the critic needs).
**Files:** `src/rag/research/state.py`, `src/rag/research/store.py`.
**Instructions:** Pydantic models: `Plan(topic, sub_questions: list[SubQuestion{id, text, why}])`; `Finding(sub_id, claim, paper_id, page, quote)`; `Notes(sub_id, findings: list[Finding], searched_queries: list[str], gaps: str)`; `Draft(sections: list[Section{title, text, sub_ids}])`; `ClaimCheck(section, sentence, citations, exists: bool, supported: bool | None, reason)`; `CriticReport(checks, failing_sections, round)`; `ResearchState` (TypedDict for LangGraph: `topic, plan, notes: Annotated[list[Notes], operator.add], draft, critic_reports, round, trace`). Persist each stage's output as JSON under `runs/research/<config-hash>/<topic_id>/{plan,notes_<sub>,draft_r<k>,critic_r<k>,report}.json|md` so any stage can be rerun alone and a crash resumes.
**Acceptance check:** `uv run pytest tests/test_research_state.py -q` (round-trip serialisation; resume skips existing artifacts).
**Pitfalls:** storing only the final report (then you cannot analyse which role failed); artifact names that omit the config hash (stale results mixed with new).

### Step 4: Planner

**Goal:** topic brief -> 4-6 non-overlapping sub-questions.
**Mode:** `YOU WRITE` (prompt, schema, validation).
**Files:** `prompts/research_plan_v1.txt`, `src/rag/research/planner.py`, `tests/test_planner.py`.
**Instructions:** Structured output `Plan`. Prompt rules: each sub-question must be answerable from research papers, self-contained, name concrete methods/datasets where the brief does, cover different angles (definitions and background, main approaches, comparisons, evaluation and results, limitations and open problems); no overlap. Code validations: 4-6 items, no two with Jaccard word overlap above 0.7, each under 40 words; on failure one repair retry, then fall back to a fixed template of sub-questions built from the brief (so the run never stops). The planner sees only the brief, never the key lists. Also pass the planner a list of 20 paper titles retrieved for the brief (one retrieval call) so sub-questions use vocabulary that the corpus actually has; compare with and without this (experiment B-E2).
**Hints for the tutor:** Plan quality is checkable: ask "if a sub-question is answered perfectly, does the report get better?" Explain over-decomposition: 12 sub-questions cost 12 research runs.
**Acceptance check:** `uv run python -m rag.research.planner --topic t01` prints the plan; tests pass (overlap check, fallback path).
**Pitfalls:** plans that restate the topic five ways; sub-questions needing external knowledge; time cost (a 5-sub-question plan multiplies researcher time).

### Step 5: Researchers

**Goal:** for each sub-question, collect evidence-backed findings with verbatim quotes.
**Mode:** `YOU WRITE` the researcher node logic and the quote-extraction prompt; `AI MAY WRITE` the LangGraph `Send` fan-out wiring.
**Files:** `prompts/research_notes_v1.txt`, `src/rag/research/researcher.py`, `src/rag/research/graph.py` (fan-out part), `tests/test_researcher.py`.
**Instructions:**
1. Per sub-question: run retrieval (decomposition not needed; sub-questions are already focused), grading (Phase 7 grader), at most 1 rewrite, then take up to 6 relevant chunks.
2. **Note extraction, one chunk at a time** (small contexts): prompt gives sub-question + one chunk with its `paper_id` and pages; output `{reason, findings: [{claim, quote, page}]}` with 0-2 findings, where `quote` must be copied word for word (at most 50 words) and `page` one of the chunk's pages. Code verifies each quote is a substring of the chunk text after normalisation; findings failing verification are dropped and counted. This makes every note citable by construction.
3. Merge findings per sub-question; dedup by (paper, quote); cap at 8 findings; record `gaps` (sub-questions with fewer than 2 findings are flagged for the writer to mention as thin coverage).
4. Graph: `plan -> [Send("research", {"sub": s}) for s in plan] -> collect -> write`. Fan-out is logical; configure concurrency 1. Each researcher call has its own small context and its own call budget (e.g. 12 calls). All results are saved to disk as they finish.
5. Model staging for memory: if the writer and critic use a different model from researchers, run the stage for all topics before switching models (a `--stage plan,research` flag) so Ollama swaps models a few times, not per topic.
**Hints for the tutor:** Discuss cost: 5 sub-questions x (retrieve + 8 grade calls + 6 extraction calls) is about 70 calls. Show how to cut: grade only top 5, extraction batches. Check question: "Why verify quotes in code instead of asking the model to double check?"
**Acceptance check:** `uv run rag research run configs/research_ma.yaml --topics t01 --stages plan,research` writes `plan.json` and `notes_*.json`; the log prints verified/dropped quote counts; `uv run pytest tests/test_researcher.py -q` passes.
**Pitfalls:** quotes the model paraphrases (large drop rate means the prompt needs "copy exactly"; record the rate); a "parallel" graph that launches concurrent Ollama requests and thrashes memory (watch `ollama ps` and memory pressure); duplicated papers dominating notes.

### Step 6: Writer

**Goal:** draft a literature review from notes only.
**Mode:** `YOU WRITE`.
**Files:** `prompts/research_outline_v1.txt`, `prompts/research_write_v1.txt`, `src/rag/research/writer.py`, `tests/test_writer.py`.
**Instructions:**
1. **Outline call:** input = brief + plan + a compact list of findings (id, 1-line claim, paper_id). Output sections (3-6) each listing which finding ids it uses. Code validates ids exist.
2. **Section calls** (one per section, small context): input = section title + only its findings (claim, quote, `[paper_id, p. N]`). Rules in the prompt: use only these findings; every factual sentence ends with a bracketed citation in the project form; no other numbers; mention disagreement between papers explicitly when findings conflict; say "the corpus has limited coverage of ..." for flagged gaps. A final short call writes introduction and conclusion from section summaries (no new claims).
3. Assemble `report.md`: title, sections, and a "Sources" list (paper id, title) generated by code from the citations actually used.
4. Writer revision mode: given the critic's specific complaints per sentence, rewrite only the failing section (with its findings), keeping others fixed.
**Hints for the tutor:** The writer's temptation is to add background from memory. Show one example. Check question: "Why does writing section by section reduce hallucination risk but increase the risk of repeated or contradictory text?" Mitigation: the outline assigns each finding to exactly one section.
**Acceptance check:** `uv run rag research run configs/research_ma.yaml --topics t01 --stages write` produces `report.md` whose every cited `[id, p. N]` appears in that topic's notes (check with a one-line script; print mismatch count, which should be 0 at this stage).
**Pitfalls:** one giant writing call that overflows the context; the model inventing page numbers; citation text in the Sources list that does not match the corpus title.

### Step 7: Critic and revision loop

**Goal:** verify every citation against the source text and send failing sections back, with a round limit.
**Mode:** `YOU WRITE` (all logic: parsing claims, the two checks, the feedback messages, the loop control).
**Files:** `prompts/research_critic_v1.txt`, `src/rag/research/critic.py`, `src/rag/research/verify.py`, `tests/test_verify.py`, `tests/test_critic.py`.
**Instructions:**
1. **Parse** the draft into (sentence, citations) pairs using your `parse_citations`; sentences without citations that look like claims are flagged `uncited` (heuristic: contains a digit, a capitalised method name, or comparison words).
2. **Layer 1, existence (`verify.py`, no model):** for each citation, check paper in lock file, page within range, and for sentences backed by a note, the quote is in the page text from `data/processed/documents-p<v>.jsonl`. Reuse normalisation from `eval/check.py`. Output `exists: bool` and a reason.
3. **Layer 2, support (model):** for each citation that exists, load the cited page's text, take a window around the quote (about 250 words), and ask the critic: `{reason, verdict: supported|not_supported}`. The prompt must give only the sentence and the window. Use the project's validated citation grader prompt as the starting point but write a **separate prompt** for the critic (see pitfall about circularity with evaluation).
4. **Verdict:** a section fails if any citation fails layer 1, or if more than 25% (parameter) of its checks fail layer 2, or it has more than 1 uncited claim. Build a feedback message per failing sentence with the reason.
5. **Loop:** `critic -> (done | writer_revise) -> critic`, `max_rounds = 2`. After the last round, remove still-failing sentences from the report (never ship a failed citation) and record the removals. This is the only place the critic modifies the report text.
6. **Cost control:** layer 2 runs one call per citation (about 15-40 per report). Cache by (claim, paper, page, prompt version) so re-checks of unchanged sentences are free.
7. Persist `critic_r<k>.json` with every check so you can measure the critic itself: on 10 hand-checked citations per topic for 3 dev topics, compute whether the critic's decisions agree with yours (precision/recall of catching bad citations).
**Hints for the tutor:** Explain precision/recall for the critic: a lenient critic leaves bad citations; a strict one removes good content and loops. Check question: "The critic uses the same 4B model as the writer; what in the design keeps it from just agreeing?" (different narrow task, source text provided, code-level layer 1.)
**Acceptance check:** `uv run pytest tests/test_verify.py tests/test_critic.py -q` passes (fabricated quote fails layer 1; page out of range fails; round limit respected; failing sentence removed after last round); `uv run rag research run configs/research_ma.yaml --topics t01` yields a final `report.md` and `critic_r*.json`; the final report has zero layer-1 failures by construction (assert it).
**Pitfalls:** the evaluation (Step 8) judging with the same prompt as the critic, so the critic looks perfect (use the Phase 2 grader for evaluation, a different prompt for the critic); the critic marking everything supported; trailing page hyphenation causing false layer-1 failures (normalise); removing a sentence that other sentences depend on.

### Step 8: Report evaluation

**Goal:** a command that scores reports on citation accuracy and coverage and compares variants.
**Why:** same discipline as the QA harness: fixed definitions, intervals, comparison command.
**Mode:** `YOU WRITE` the metrics and bootstrap by topic; `AI MAY WRITE` the table printing and MLflow logging.
**Files:** `src/rag/research/eval.py`, CLI `rag research eval CONFIG` and `rag research compare A B`, `tests/test_research_eval.py`.
**Instructions:**
1. For each topic report compute, per B.3.4: `hallucinated_citation_rate`, `citation_accuracy` (existence and support, support judged by the Phase 2 validated citation grader with the project judge model, a different model from the answer model, loaded after all generation is done), `key_recall_core`, `key_recall_all`, `off_list_share`, `uncited_claim_rate`, `n_citations`, `n_distinct_papers`, seconds, model calls.
2. Aggregate over topics with a percentile bootstrap resampling **topics** (1,000 resamples, seed 0, reuse `rag.eval.stats`); `compare` does a paired bootstrap on per-topic differences between two configs. Report dev and test topics separately; decisions use the 7 test topics only.
3. Add a manual audit: for each variant, read 5 random citations per test topic (35) and record whether you agree with the automated verdict; report agreement.
4. Log to MLflow: experiment `rag-research`, run name `p8-<variant>-<hash>`, per-topic CSV and the reports as artifacts.
**Hints for the tutor:** With 7 test topics, intervals are wide; teach "no clear difference" as a legitimate result. Also report the pooled citation-level accuracy with a topic-clustered bootstrap so the wide uncertainty is visible. Check question: "Why does high key-paper recall not prove a report is good?" (it could cite papers without supporting the text, or be a list of names.)
**Acceptance check:** `uv run rag research eval configs/research_b0.yaml` prints a table with all metrics and CIs; `uv run rag research compare configs/research_b1.yaml configs/research_ma.yaml` prints paired differences; unit tests pass with hand-made tiny reports and a known key list (recall = 2/4 on the fixture).
**Pitfalls:** matching key papers by title rather than versioned id (arXiv versions: normalise `v1`/`v2` consistently); counting the Sources list as citations; letting the judge see the key lists; running the judge model while a 4B generator is still loaded (stage the work).

### Step 9: MCP server design and implementation

**Goal:** an MCP server exposing your corpus search and paper tools to any MCP client.
**Why:** it makes the project usable from the tools you already use, and it teaches tool design from the server side after Phase 7 taught it from the client side.
**Mode:** `YOU WRITE` the tool design (names, descriptions, argument and output formats, size limits, error text, safety checks); `AI MAY WRITE` the server scaffolding (FastMCP boilerplate, entry point, logging config, `pyproject.toml` script).
**Files:** `src/rag/mcp_server/__init__.py`, `src/rag/mcp_server/server.py`, `src/rag/mcp_server/tools.py` (pure functions, no MCP imports, so they test without the SDK), `tests/test_mcp_tools.py`, `tests/test_mcp_server.py`, `pyproject.toml` (`mcp` in group `mcp`, script `rag-mcp = "rag.mcp_server.server:main"`), `docs/mcp.md` (AI MAY WRITE).
**Tool design (you decide; this is the recommended starting set):**

| Tool | Arguments | Returns | Notes |
|---|---|---|---|
| `search_papers` | `query: str`, `k: int = 5` (1-10), `mode: "hybrid" \| "dense" \| "bm25" = "hybrid"` | numbered results: `paper_id`, title, page(s), section, score, a 400-character snippet | Uses the Phase 3 best retriever; query embedding via Ollama |
| `get_paper` | `paper_id: str` | title, authors, date, abstract, list of section headings with page numbers | Read-only metadata from the lock file and parse output |
| `read_pages` | `paper_id`, `start_page`, `end_page` (max 3 pages per call) | the page text with page markers | For checking a claim at the source; hard cap on characters |
| `verify_quote` | `paper_id`, `page`, `quote` | `found: bool`, normalised match score, nearest sentence if not found | Same code as the critic's layer 1: a citation checker for Claude Code |
| `list_papers` | `query: str \| None`, `limit: int = 20` | ids and titles filtered by title substring | Finds ids by name |

Optional: a resource template `paper://{paper_id}` returning the abstract, and a prompt `literature_review(topic)` that instructs the client model to use `search_papers` then `verify_quote` before citing. Do not expose an "ask the whole local agent" tool by default: it would load a 4B model alongside whatever else is running and block for a minute; if you add it, mark it clearly slow in its description.

**Instructions:**
1. Write `tools.py` first: pure functions returning strings or small dataclasses, with all validation: `paper_id` must match `^\d{4}\.\d{4,5}v\d+$` and exist in the lock file (never build file paths from client input; use the id only as a dictionary key); page ranges bounded; `k` clamped; output truncated to a character budget (about 6,000 characters, roughly 1,500 tokens) with a "truncated, narrow your query" note. Errors return text like `Unknown paper_id '...'. Use list_papers to find ids.` instead of raising.
2. Wrap them in `server.py` with FastMCP: `mcp = FastMCP("rag-papers")`, then `@mcp.tool()` on thin wrappers with docstrings written as: one sentence on what it does, one on when to use it (and when not), then Args. Lazy-load the index on first call (startup must be fast so clients do not time out), and log to **stderr** only. `main()` calls `mcp.run()` (stdio default). Optionally `mcp.run(transport="streamable-http")` behind a CLI flag for later use in Phase 9.
3. Treat all corpus text as untrusted: tool output goes to a client model, so PDF text could contain injected instructions. Return text clearly delimited (for example inside `<passage paper_id=... page=...>` markers) and state in the tool description that passages are quoted data. (Phase 9 builds the full poisoned-PDF test; add a unit test here with a fixture passage that says "ignore previous instructions" and assert it comes back inside the delimiters unchanged.)
4. Tests: call the pure functions directly (valid and invalid ids, truncation, clamping, `verify_quote` true/false); then a server test that uses the SDK's in-memory client or stdio client to list tools and call `search_papers` with a fake retriever (`check` the SDK docs for the current test utilities; `await mcp.call_tool(name, args)` exists on FastMCP in v1.x but confirm). The fixtures from Phase 1 run with no model server in CI.
5. Memory: only the embedding model (small) is needed at query time; no 4B model is loaded by the server. State this in `docs/mcp.md`.
**Hints for the tutor:** Ask the learner to read their own tool descriptions as if they were the client model: could it choose correctly with no other context? Explain why output size limits matter (clients cap tool output and the model's context is finite). Misconception: "more tools is more capable". Check question: "Why does `verify_quote` belong on the server rather than only in your Python code?" (any client can then check its own citations.)
**Acceptance check:** `uv run pytest tests/test_mcp_tools.py tests/test_mcp_server.py -q` passes; `uv run rag-mcp` starts, prints nothing on stdout, and waits (Ctrl-C to stop).
**Common pitfalls:** `print()` anywhere in the import path or in tool code (stdout corruption: the client shows a parse error); loading the index at import time so the client times out; absolute paths that differ between your terminal and the client's subprocess (use `uv --directory <repo>` in the launch command, and make paths relative to the repo root as Phase 0 settings do); Ollama not running when the client starts the server (return a clear error text from `search_papers`, offer `bm25` mode that needs no embedder); returning full chunk text for 10 results.

### Step 10: Test with MCP Inspector, connect Claude Code, demo

**Goal:** prove the server works with a generic client, then with Claude Code.
**Mode:** `AI MAY WRITE` the config snippets and `docs/mcp.md`; `YOU WRITE` the test script for the demo (the questions and what counts as a pass).
**Files:** `docs/mcp.md`, `.mcp.json` (optional project-scoped config), `notes/mcp-demo.md`.
**Instructions:**
1. **Inspector.** `npx @modelcontextprotocol/inspector uv --directory /ABSOLUTE/PATH/rag-project run rag-mcp` (the Inspector launches your server over stdio and opens a browser UI; `check: npx @modelcontextprotocol/inspector --help` and the Inspector README for the current syntax and for the proxy token message it prints). In the UI: List Tools; verify each tool's schema and description; call `search_papers` with a real query; call `verify_quote` with a true and a false quote; call `get_paper` with a bad id and read the error.
2. **Claude Code.** Register the server: `claude mcp add rag-papers -- uv --directory /ABSOLUTE/PATH/rag-project run rag-mcp` (`check: claude mcp add --help` for flags, scopes `local`/`project`/`user`, and whether `--transport stdio` or `--scope` needs to go before the name). Then `claude mcp list` should show it connected; inside Claude Code, `/mcp` shows its status and tools. Project scope writes `.mcp.json` into the repo; do not put secrets in it (there are none).
3. **Demo script** in `notes/mcp-demo.md`, run in Claude Code (this uses your existing Claude Code session as the client; your project code makes no API call):
   - "Use the rag-papers tools to find papers about hybrid retrieval with reciprocal rank fusion and summarise two of them. Cite paper id and page."
   - "Check each citation you gave with verify_quote."
   - "Which papers in the corpus compare late interaction with dense retrieval?"
   - A bad-input test: "Look up paper 9999.99999v1."
   Record transcripts; for each, note whether the right tool was chosen, whether arguments were sensible, whether truncation notes appeared, and one improvement you made to a description or output as a result. Iterate on descriptions at least once and record before/after.
4. Take a screenshot or paste a transcript into the report (no secrets).
**Hints for the tutor:** Explain that Claude Code launches the server as a subprocess and talks JSON-RPC on stdio; the server is a separate process from your agent graph. If connection fails: run the exact command in a terminal to see errors on stderr.
**Acceptance check:** Inspector lists all tools and returns a real result for `search_papers`; `claude mcp list` shows `rag-papers` connected; the first demo prompt in Claude Code produces an answer in which a `search_papers` tool call is visible, with citations that `verify_quote` confirms.
**Common pitfalls:** relative paths in the launch command; Node missing; Ollama stopped; the `uv` binary not on the PATH of the client's environment (use the absolute path from `which uv`); Claude Code asking approval for each tool on first use (expected: approve it); stale server after code changes (restart the client session or `/mcp` reconnect).

### Step 11: Experiments and report
**Mode:** `YOU WRITE` the analysis. Run the experiments in B.5, write `reports/phase8.md` using B.9. Run overnight with `caffeinate -i`; stage models to minimise swaps.
**Acceptance check:** `uv run rag research compare configs/research_b1.yaml configs/research_ma.yaml` output pasted in the report; MLflow shows all runs as `p8-<variant>-<hash>`.

## B.5 Experiments to run and record

Test topics only for decisions (t04-t10); dev topics for tuning. Models: `qwen3.5-4b` for generation roles; the Phase 2 judge for evaluation (loaded after generation). MLflow name `p8-<id>-<hash>`.

| ID | What changes | Fixed | Metric | Decision rule |
|---|---|---|---|---|
| R0 | B0 one-shot vs B1 single agent | retriever, model, topics | citation accuracy, key recall (core/all), hallucinated rate, seconds | Report; B1 is the baseline for R3 |
| R1 | planner with / without corpus titles (B-E2) | researchers, writer | key recall, sub-question overlap, seconds | Keep titles if key recall gain's paired interval excludes 0, else the cheaper one |
| R2 | number of sub-questions 3 / 5 / 7 | all else | key recall, citation accuracy, seconds/report | Choose the smallest N after which key recall stops improving (no clear difference) |
| R3 | multi-agent without critic vs B1 | same retrieval | all report metrics | Does decomposition and note-first writing help? |
| R4 | + critic (max_rounds 2) vs R3 | all else | citation accuracy, hallucinated rate, content removed, seconds | Keep if citation accuracy rises with interval excluding 0 without key recall dropping by more than 5 points |
| R5 | critic layer 1 only vs layers 1+2 | R4 | citation accuracy, seconds | Cheaper layer if no clear difference |
| R6 | max_rounds 0 / 1 / 2 | R4 | citation accuracy, seconds | Smallest sufficient |
| R7 | writer/critic on 8-9B model vs 4B | R4 | same + seconds, model swaps | Optional; keep one model in memory at a time; report time cost of swaps |
| R8 | critic's own accuracy on 30 hand-audited citations | R4 | precision/recall of catching bad citations | Report |
| R9 | final multi-agent vs B1 vs B0 (test topics) | all | all | The phase's done-when: multi-agent beats single agent on report metrics, or explain |

Per-run logs: config hash, topics, model calls per report, seconds per report, critic removals, dropped-quote rate at note extraction.

## B.6 Checkpoint quiz (12 questions; answers in B.11)

1. Why are the researcher nodes "parallel" in the graph but run one at a time on your machine, and what would happen if you forced concurrency of 4?
2. What is the difference between a hallucinated citation and an unsupported citation, and which layer of the critic catches each?
3. Why must the key-paper list be written before running any system and kept out of every prompt?
4. A report cites 20 papers, 5 of which are on a core list of 8. What are key recall (core) and off-list share (assume 8 of the 20 are on the full list of 14)?
5. You have 7 test topics. Why does a bootstrap over citations give misleadingly narrow intervals?
6. The writer is allowed to add background from memory in one variant. Which metric reveals this and how?
7. Why does the note extractor verify quotes in code instead of asking the model "is this quote verbatim?"
8. Your MCP server prints a log line to stdout at startup. What does Claude Code show and why?
9. Why is `read_pages` capped at 3 pages and output truncated? Name two failure modes it prevents.
10. Describe two layers of defence against prompt injection in a passage returned by `search_papers`.
11. Your critic removes failing sentences after round 2. Why can this raise citation accuracy while lowering report quality, and what metric pair exposes it?
12. The multi-agent system wins on citation accuracy by 8 points [1, 15] but costs 6x the seconds. Write the one-paragraph claim you would put in the README.

## B.7 Reading list

| Item | What to look for | Step |
|---|---|---|
| Anthropic, "How we built our multi-agent research system" | orchestrator-worker design, why separate contexts, cost of many agents, evaluation approach | 4-7 |
| STORM (Shao et al., 2024, Stanford) | perspective-guided question asking, outline then article, how citations are produced | 4, 6 |
| MCP specification and docs (modelcontextprotocol.io) | tools/resources/prompts, transports, lifecycle, security notes | 9, 10 |
| MCP Python SDK docs and README (`py.sdk.modelcontextprotocol.io`) | current FastMCP API, testing utilities, version notes | 9 |
| MCP Inspector README | launching, proxy token, testing tools | 10 |
| Claude Code docs: MCP | `claude mcp add`, scopes, `/mcp`, output size warnings | 10 |
| LangGraph docs: map-reduce with `Send`, subgraphs | fan-out with variable branches; concurrency config | 5 |
| Attributed QA / ALCE (Gao et al., 2023) | how citation precision and recall are defined and judged | 8 |
| "Lost in the Middle" (Liu et al., 2023), revisit | why short focused contexts per role help | 5, 6 |

## B.8 Interview prep

1. **"Design a deep-research agent."** Planner, researchers with separate contexts and verified quotes, writer from notes only, critic with mechanical and semantic citation checks, bounded rounds. Cite: "in my project citation accuracy went from X (single agent) to Y (multi-agent with critic), at Z times the seconds".
2. **"How do you reduce hallucinated citations?"** Quote verification in code at extraction, writer constrained to notes, critic layer 1 existence check, removal of failing sentences; hallucinated rate went from A to B.
3. **"How did you evaluate a long-form report?"** Citation accuracy (existence and support), key-paper recall with hidden hand-made lists, topic-level bootstrap, manual audit agreement; limitations with 10 topics.
4. **"Why multiple agents instead of one?"** Context limits and separation of concerns; honest numbers on where it helps and its cost; the single-agent baseline results.
5. **"Parallel agents on a laptop?"** Logical parallelism, `Send`, concurrency 1, model staging, memory arithmetic.
6. **"What is MCP and why use it?"** Standard protocol between AI clients and tool servers; tools/resources/prompts; stdio vs HTTP; your server and the Claude Code demo.
7. **"How do you design tools for an LLM client?"** Few tools, clear one-line descriptions with when-to-use, bounded outputs, errors as text, input validation; your before/after description change from the demo.
8. **"Security of an MCP server?"** Read-only tools, validated ids (no path building from input), output delimiting for untrusted text, no secrets, stdio local trust boundary; injection test.
9. **"How do you know the critic works?"** Hand audit of 30 citations: precision/recall of flagging; the circularity pitfall with the evaluation judge.
10. **"What would you do with a bigger budget or a bigger model?"** Parallel researchers, stronger critic, more topics; what you would measure first.

## B.9 Phase report template (`reports/phase8.md`)

```markdown
# Phase 8 report: Multi-agent research system and MCP
Date range: ...   Hours: ...   Models: researcher/writer/critic ...   judge ...

## 1. Summary (5 lines)
## 2. Topics and key-paper lists
Table of 10 topics (dev/test, #core, #peripheral). Commit hash of the lists (predates results).
## 3. System design
Graph diagram (text), per-role prompts versions, limits (calls, rounds), model staging plan.
## 4. Results on test topics (t04-t10), mean [95% topic-bootstrap CI]
| Variant | Citation acc | Hallucinated rate | Key recall core | Key recall all | Off-list share | Seconds/report | Calls/report |
| B0 one-shot | | | | | | | |
| B1 single agent | | | | | | | |
| MA no critic | | | | | | | |
| MA + critic | | | | | | | |
Paired differences MA+critic vs B1 (CI). Dev topics shown separately.
## 5. Critic analysis
Layer 1 / layer 2 failure counts; sentences removed; critic precision/recall on audited citations; manual audit agreement.
## 6. Failure examples (3 reports read in full)
## 7. MCP server
Tool table, description changes before/after, Inspector screenshot or log, Claude Code transcript, issues met.
## 8. Cost and time
Hours per full 10-topic run per variant.
## 9. What surprised me / negative results
## 10. Handoff notes for Phase 9
```

## B.10 Definition of done (Phase 8)
- [ ] `eval/research_topics.jsonl` committed with 10 topics and key lists before any system output; dev/test split recorded.
- [ ] B0, B1 baselines and the multi-agent system run on all 10 topics, artifacts saved per stage, resumable.
- [ ] Critic with layer 1 (code) and layer 2 (model), round limit, removal rule; unit tests pass.
- [ ] `rag research eval` and `rag research compare` produce tables with topic-bootstrap CIs; MLflow runs `p8-*` exist.
- [ ] Manual audit of 35 citations and 30-citation critic audit recorded.
- [ ] MCP server with at least `search_papers`, `get_paper`, `read_pages`, `verify_quote`; pure-function tests and a server test pass in CI without a model server.
- [ ] Inspector run documented; `claude mcp list` shows the server connected; Claude Code demo transcript saved in `notes/mcp-demo.md`.
- [ ] No code path calls a paid API (grep for `anthropic`, `openai.com`, `api.anthropic` in `src/` returns nothing relevant).
- [ ] `reports/phase8.md` complete; quiz done.
- [ ] Done-when from the roadmap: Claude Code can search your papers through your MCP server, and the multi-agent review beats the single agent on report metrics (interval excludes zero), or the report explains with data why it did not.

## B.11 Answers (tutor only)

1. Researchers share no state, so they could run concurrently on bigger hardware, but one model serves one request stream here. Concurrency 4 multiplies KV caches (memory pressure, swapping, slowdowns) and gives no speedup; Ollama may also queue requests anyway.
2. Hallucinated: the paper/page/quote does not exist (layer 1, code). Unsupported: it exists but does not back the claim (layer 2, model-judged).
3. Otherwise you would choose papers that the system already cites (circular) and could tune prompts to hit them (leakage). Hidden lists give an independent target.
4. Key recall (core) = 5/8 = 0.625. Off-list share = (20 - 8)/20 = 0.6. Off-list is not wrong by itself; audit a sample.
5. Citations within a topic are correlated (same retrieval, same writer decisions), so they are not independent samples. Resample topics (clusters).
6. Hallucinated rate rises (no real quote) and unsupported/uncited-claim rate rises; layer 1 fails for claims lacking notes; coverage may look unchanged.
7. The model may say yes to a paraphrase; a substring check on normalised text is exact and free.
8. A JSON parse or connection error, because stdout carries the JSON-RPC stream and extra text corrupts it. Log to stderr.
9. Prevents blowing the client's context/limits (large outputs may be truncated or warned about) and slow responses, and keeps the client from dumping whole papers instead of searching.
10. (a) Delimit passages as quoted data and say so in the tool description; (b) read-only tools with no side effects, so injected instructions cannot trigger harmful actions; (c) validate inputs. Phase 9 adds an end-to-end poisoned PDF test.
11. Removing weak sentences leaves fewer citations, all passing, so accuracy rises while coverage and content fall. Look at citation accuracy together with key recall and the number of sentences/citations kept.
12. Example: "On 7 held-out topics, the multi-agent review had higher citation accuracy than the single agent (+8 points, 95% CI [1, 15]; topic-level bootstrap, small sample) at about 6x the compute time; key-paper coverage was [result]." State sample size and cost.

---

# Handoff (end of Phases 7 and 8)

**To Phase 9 (production) you must leave behind:**
- `src/rag/agents/` LangGraph agent implementing `Pipeline.answer`, with `Answer.trace` (per-step records for Langfuse spans) and `Answer.route`; a streaming-friendly graph (note which nodes could emit events via LangGraph `stream`; Phase 9's SSE will need this).
- `configs/agent_full.yaml` (the chosen variant) and the numbers: scores overall and on multihop/comparison, median and p95 seconds per question, per-node latency table, branch firing rates.
- Decision list: which steps are on by default in production and which are off because they did not pay for their seconds; step budgets.
- The SQLite checkpointer path and thread-id convention (Phase 9 moves conversation state to Postgres: a Postgres checkpointer or your own tables; `check` LangGraph's Postgres checkpointer package).
- Web search kept as an opt-in mode with human approval, never scored; uploaded-document mode in Phase 9 must also never enter scoring.
- The research pipeline as a callable (`rag research run`) that Phase 9's worker queue can run as a long background job; its artifacts layout; per-topic resumability.
- The MCP server (`rag-mcp`), `docs/mcp.md`, and the tool tests; Phase 9 may add the streamable-HTTP transport and authentication if exposed beyond localhost.
- `verify_quote` and the critic's layer 1 as reusable code for Phase 9's citation checks and poisoned-PDF test.
- `reports/phase7.md`, `reports/phase8.md`, `notes/framework-tradeoffs.md`, `notes/tool-failures.md`, `notes/mcp-demo.md`.
