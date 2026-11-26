# Phase 0: Setup (week 1)

Paste `00-START-HERE.md` (Tutor Prompt and Project Context) first, then this guide. Then say "Start step 1."

**What gets built.** An empty folder becomes a reproducible Python 3.12 project with a public GitHub repo and CI on Ubuntu. Ollama runs the answer model (Qwen3.5 4B) and the embedder (`nomic-embed-text`) with memory settings that suit a fanless 16 GB MacBook Air. The code gets a typed settings layer, an experiment-config layer with a hash, one OpenAI-compatible model client that turns Qwen's thinking off, an embedder, a resumable batch runner, and an arXiv downloader. The downloader selects and pins 150 recent papers by SHA-256 hash. Everything later depends on this phase: Phase 1 chunks and indexes the pinned papers, Phase 2 names every result with the config hash and runs every long job through the batch runner, and the model client is the only door to any model. Mistakes here (a drifting corpus, a thinking leak, a non-resumable job) would silently damage every later measurement, so this phase is small but strict.

---

## At a glance

**Time box (about 10 hours; the roadmap's "week 1")**

| Step | What | Hours |
|---|---|---|
| 1 | Git, GitHub repo, `.gitignore` | 0.5 |
| 2 | uv project, Python pin, lockfile, package skeleton | 0.75 |
| 3 | Ruff, pytest, pre-commit, CI (first green build) | 0.75 |
| 4 | Install Ollama, environment settings, re-apply after reboot | 0.5 |
| 5 | Models: import the OpenWhispr GGUF (or pull), `nomic-embed-text`, tokenizer file | 0.75 |
| 6 | `settings.py`, `.env.example` | 0.5 |
| 7 | `types.py` | 0.25 |
| 8 | `config.py` and `config_hash` (YOU WRITE) | 1.0 |
| 9 | Thinking-off experiment (test-driven) | 0.75 |
| 10 | `llm.py`, `rag chat` | 1.0 |
| 11 | Embedder (`embedding/`) | 0.5 |
| 12 | `batch.py` resumable runner (YOU WRITE) | 1.25 |
| 13 | Test fixtures and the remaining tests | 0.5 |
| 14 | `corpus/topic.txt` | 0.25 |
| 15 | arXiv downloader, the selection loop, `papers.lock.jsonl` | 1.5 |
| 16 | Makefile, README, `docs/setup-mac.md` | 0.5 |
| 17 | Smoke test, tokens/sec, `reports/phase0.md` | 0.5 |

**Prerequisites.** None from earlier phases. You need: a Mac with Homebrew and `uv` installed, a GitHub account, about 10 GB free disk, and the two OpenWhispr GGUF files in `~/.cache/openwhispr/models/` (never delete them). `gh` (GitHub CLI) is installed in step 1.

**What runs overnight.** Nothing is required overnight. The full `rag download` (candidate fetch, embedding about 2,000 abstracts, downloading and page-counting PDFs) should take well under an hour, but run it under `caffeinate -i` on power anyway, because it is your first resumable long job.

**After this phase you can explain:**

*   Why a lockfile makes installs reproducible, and the difference between `uv sync`, `uv sync --frozen` and `uv sync --locked`.
*   How `pydantic-settings` reads environment variables and `.env`, and why model names are kept out of it.
*   What a config hash is, why it must not depend on key order, and why every result is named by it.
*   What the OpenAI-compatible API is, and why using it makes Ollama to vLLM a settings change.
*   Why Qwen3.5 thinking has to be disabled and stripped, and how you tested that it was.
*   Why embeddings are normalised and why cosine similarity then equals a dot product.
*   How a resumable JSONL batch job survives a crash mid-write and a Ctrl-C.
*   How the arXiv API query works, and why papers are pinned by version and SHA-256.
*   Why `OLLAMA_MAX_LOADED_MODELS=1` and a short keep-alive matter on 16 GB.

---

## Concepts primer

### 1. Lockfiles and uv

`pyproject.toml` says what you accept (`openai>=1.0` style ranges). `uv.lock` records the exact version and file hash of every package, including transitive ones, that was resolved. Committing it means your Mac and the Ubuntu CI machine install identical software.

Commands you will use:

| Command | Does |
|---|---|
| `uv python pin 3.12` | writes `.python-version` |
| `uv add pkg` / `uv add --dev pkg` | edits `pyproject.toml`, updates `uv.lock`, installs |
| `uv lock` | re-resolves and rewrites `uv.lock` |
| `uv sync` | installs the environment from the lock (re-locks first if `pyproject.toml` changed) |
| `uv sync --frozen` | installs from the lock as it is, without checking it is up to date |
| `uv sync --locked` | errors if the lock is out of date with `pyproject.toml` (a stricter CI choice) |
| `uv run cmd` | runs `cmd` inside the project environment |

Worked example: you add `numpy` on Monday. The lock records `numpy` at the then-current release. A teammate cloning in six months still gets that version, not the newest. Without a lock they would get whatever "latest compatible" is that day, and a bug could appear that you cannot reproduce.

Why Python 3.12 pinned: the system Python is 3.15, which PyTorch and MLX do not support yet. `requires-python = ">=3.12,<3.13"` makes uv refuse anything else. uv downloads and manages its own 3.12 build.

### 2. pydantic-settings

A `BaseSettings` subclass reads each field from, in priority order: process environment variables, then the `.env` file, then the field's default. Values are parsed and validated against the type annotations.

```text
LLM_CONTEXT_LENGTH=8192     # in .env or the environment
```

```python
# the idea, not the solution
class Settings(BaseSettings):
    llm_context_length: int = 8192
```

Environment variable names are case-insensitive by default, so `LLM_CONTEXT_LENGTH` fills `llm_context_length`. Set `LLM_CONTEXT_LENGTH=banana` and startup fails with a validation error naming the field. That is the "fail at startup, naming the variable" requirement.

The design rule: **settings hold only machine-specific values** (server address, key, paths). **Model names live in experiment configs**, so they are part of every result's hash. If a model name were in `.env`, two runs with different models could share a hash and you could not tell which produced which score.

### 3. Config hashing

A config hash is a short fingerprint of an experiment's complete configuration. Same config gives the same hash, always, on any machine. Any change gives a different hash.

The recipe in the design: `sha256(json.dumps(cfg.model_dump(), sort_keys=True))`, first 10 hex characters.

Worked example. These two dicts are the same config:

```text
{"k": 20, "kind": "dense"}   and   {"kind": "dense", "k": 20}
```

Without `sort_keys=True` they serialise to different strings, so they hash differently, and you would re-run and re-cache an identical experiment. With sorting, one string, one hash.

Things that can break determinism: Python's `hash()` is randomised per process (never use it for this), floats that print differently (`0.1` is stable, computed values may not be), `set` ordering, and paths that differ per machine (store repo-relative paths). Ten hex characters is 40 bits, plenty for a few hundred experiments (collision odds are negligible at that scale).

`chunk_config_hash` hashes the chunker section plus `PARSER_VERSION` (from `corpus/parse.py`). Why: if you change only the retriever, the chunks are identical, so the expensive chunk file and embeddings should be reused; but if the parser changes, the text changes, so old chunks and embeddings must never be reused. The chunk hash names those folders; the full hash names the run.

### 4. Resumable batch JSONL

Jobs that call a local model thousands of times (question generation, grading, contextual chunks in Phase 3) will be interrupted by sleep, heat, a crash or Ctrl-C. The pattern:

1.  Write **one JSON object per line**, appended and flushed after each item, so finished work is on disk immediately.
2.  On start, read the file, collect keys with `ok: true`, and skip them.
3.  A crash can leave a **half-written last line**. On read, a line that does not parse is ignored with a warning (only the last line can be bad if you only ever append).
4.  If a key appears more than once (a retry), **the last line wins**.

Line format (fixed by the design): `{"key": str, "ok": bool, "result": object|null, "error": str|null, "ts": ISO-8601}`.

The **key** is the identity of the work. If the key does not include everything that changes the result, a resumed run silently reuses stale results. Example: grades keyed only by answer id would be reused after you swap the judge model. So grade keys include the judge model and prompt version. This is the single most important design point in the file.

### 5. OpenAI-compatible APIs

OpenAI's `/v1/chat/completions` and `/v1/embeddings` HTTP shapes became a de facto standard. Ollama, vLLM, llama.cpp's server and many others serve the same shapes. So your code uses the `openai` Python package with a different `base_url`:

```text
Ollama:  http://localhost:11434/v1     (api_key is required by the client, ignored by Ollama)
vLLM:    http://<host>:8000/v1
```

Moving from Ollama to vLLM in Phase 10 is changing `LLM_BASE_URL` (and model names in configs). The request looks like:

```json
{"model": "qwen3.5-4b", "messages": [{"role": "user", "content": "Hi"}],
 "temperature": 0, "seed": 0, "max_tokens": 1024}
```

Ollama also has a native API (`/api/chat`, `/api/embed`) with extras such as a top-level `think` field. The project uses the OpenAI-compatible one for portability and uses the native one only for experiments and measurements (step 9, step 17).

### 6. Why embeddings need normalising

Cosine similarity between vectors a and b is `a·b / (|a| |b|)`. If every vector is scaled to length 1 (`v / |v|`), the denominator is 1 and cosine is just the dot product `a·b`. Then searching a whole index is one matrix product: `scores = index_matrix @ query_vector`.

Tiny example: a = (3, 4), b = (4, 3). |a| = |b| = 5. Dot = 24, cosine = 24/25 = 0.96. Normalised: a' = (0.6, 0.8), b' = (0.8, 0.6), dot = 0.48 + 0.48 = 0.96. Same answer, no division.

Without normalising, a long document's vector can have a bigger length and win on raw dot product regardless of meaning. The Embedder owns normalisation so nothing downstream has to remember. Also normalise in float32 and guard against a zero vector (divide by `max(norm, tiny)`).

`nomic-embed-text` also needs **task prefixes**: `search_document: ` before documents and `search_query: ` before queries (per its model card). These matter because the model was trained with them; forgetting them lowers retrieval quality without any error.

### 7. arXiv API basics

*   Endpoint: `https://export.arxiv.org/api/query`. Returns an **Atom XML feed**; parse with `feedparser`.
*   Parameters: `search_query`, `start` (offset), `max_results` (page size, design uses 100), `sortBy` (`relevance`, `lastUpdatedDate`, `submittedDate`), `sortOrder`.
*   Query syntax: field prefixes `ti:` (title), `abs:` (abstract), `all:`, `cat:` (category), `au:`; operators `AND`, `OR`, `ANDNOT`; quote phrases; date range `submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]`.
*   Example shape (you build the real one from the Fixed parameters; check the exact grouping by testing it in `curl`):

```text
(cat:cs.CL OR cat:cs.IR OR cat:cs.LG) AND submittedDate:[202609010000 TO 202611262359]
AND (ti:retrieval OR abs:retrieval OR abs:"retrieval-augmented" OR ... )
```

*   **Be polite:** at most one request every 3 seconds, a descriptive `User-Agent` header. Do not put your name or email in the repo's public code; a generic project name is enough. Check arXiv's API user manual for the current terms (`check: https://info.arxiv.org/help/api/user-manual.html`).
*   IDs: `2610.01234v1` is the paper (`YYMM.NNNNN`) plus a **version**. Papers get revised (`v2`...), which changes the PDF's text and page numbers. Pinning `…v<N>` and the PDF's SHA-256 freezes the corpus. PDF URL: `https://arxiv.org/pdf/<id>v<N>`.
*   Useful Atom fields: `entry.id` (URL containing the versioned id), `title`, `summary` (abstract), `published` (first submission date), `authors`, `arxiv_comment` (feedparser exposes the `arxiv:comment` element, where "withdrawn" notes appear), `arxiv_primary_category`, `links` (a `pdf` link may be missing for withdrawn papers).
*   Titles and abstracts contain newlines and runs of spaces; collapse whitespace.
*   **The date range ends on the lock-build day.** The upper bound of `submittedDate` is the day you build the lock (run `rag download --rebuild-lock`), not a fixed date. Write that day in `reports/phase0.md`. After the lock exists, the range no longer matters, because the lock file is the corpus. Do not rebuild the lock later "to get newer papers"; it would change the corpus under every later result.

### 8. Ollama on a 16 GB fanless Mac

*   Ollama loads a model into unified memory on first use and keeps it for `OLLAMA_KEEP_ALIVE` after the last request. Defaults keep models around for minutes and allow several loaded at once; on 16 GB you want one at a time.
*   Settings (from the design): `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m`, `OLLAMA_CONTEXT_LENGTH=8192`.
*   **Silent truncation:** a prompt longer than the context length is cut without error. The context length also determines KV-cache memory. 8,192 is the fixed project value, and `LLM_CONTEXT_LENGTH` lets the client warn above 90% use.
*   The Ollama Mac app is a GUI app. It reads environment from `launchctl setenv`, which **does not survive a reboot**, so you re-apply after each restart (`make ollama-env`).

### 9. Qwen3.5 thinking mode

Qwen3.5 can emit a reasoning section (`<think>...</think>`, or a separate reasoning field depending on how the server parses it) before the answer. For this project that breaks citation, refusal and JSON-verdict parsing, and uses up `max_tokens`. Two defences, both required: **turn thinking off in the request**, and **strip any reasoning anyway**. Step 9 finds out, by measurement, which request option works on your Ollama build.

### 10. Throughput terms

*   **Prefill / prompt evaluation:** reading the prompt (fast, parallel).
*   **Decode / generation:** producing tokens one at a time (the slow part, what people mean by "tokens per second").
*   `tokens/sec` from the OpenAI-compatible API is easiest as `completion_tokens / wall_seconds`, which mixes in prefill and model loading. Ollama's native API returns `eval_count` and `eval_duration` (nanoseconds) for decode only. Record both and say which is which.

---

## Steps

Design-doc step numbers are shown as (0.x). Branch rule: commit after every step that passes its acceptance check, with a short message.

### Step 1: Git, GitHub repo, `.gitignore` (design 0.4)

*   **Goal:** a local repo with a first commit, pushed to a new public GitHub repo.
*   **Why:** CI on Ubuntu is free for public repos, and rule 3 ("write it down") wants history. Doing it first means every later step is committed.
*   **Mode:** `AI MAY WRITE` (the `.gitignore`); you run the git commands yourself so you learn them.
*   **Files:** `.gitignore`
*   **Instructions:**
    1.  `cd ~/projects/rag-project` (the repo root already contains `ROADMAP.md`, `docs/`, `guides/`). If it is not a git repo: `git init -b main`.
    2.  `.gitignore` per 0.4. Ignore: `.env`, `.venv/`, `data/`, `runs/`, `mlruns/`, `mlartifacts/`, `mlflow.db`, `docs/Modelfile.qwen4b`, `__pycache__/`, `.coverage`, `.DS_Store`. Also sensible additions: `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/`. Do **not** ignore `eval/`, `corpus/`, `configs/`, `prompts/`, `assets/`.
    3.  `brew install gh`, then `gh auth login` (browser flow).
    4.  `git add -A && git commit -m "Initial commit: roadmap, design, guides"`.
    5.  `gh repo create rag-project --public --source=. --remote=origin --push`.
*   **Hints for the tutor:**
    *   Explain why `data/` (PDFs, indexes) is ignored but `corpus/papers.lock.jsonl` is committed: the lock file is small and defines the corpus, the PDFs are large and re-downloadable and verified by hash. Do not commit arXiv PDFs to a public repo.
    *   Public means everything is public forever, including old commits. Nothing secret exists in this project (no API keys), but the habit matters: `.env` is ignored and a pre-commit hook (step 3) blocks it.
    *   Check-your-understanding: "If `.env` is in `.gitignore` but you ran `git add -f .env` once, is removing it in the next commit enough?" (No, it stays in history.)
*   **Acceptance check:** `gh repo view --web` opens a public repo showing your files; `git status` is clean; `git check-ignore -v .env data/x runs/x mlflow.db` lists each as ignored.
*   **Common pitfalls:** creating the repo with a README on GitHub first causes unrelated histories on push (use the `--source=.` command above instead); committing `docs/designs` references to `consolidated_review_report.md` that may not exist is fine, ignore.

### Step 2: uv project, Python pin, lockfile, package skeleton (design 0.1, 0.2, 0.3, 0.12)

*   **Goal:** `uv sync` builds a Python 3.12 environment from a committed lockfile; `import rag` works.
*   **Why:** reproducibility (goal G7). The rest of the project assumes this environment.
*   **Mode:** `AI MAY WRITE` (pyproject, package markers). You run `uv` yourself and read the generated `pyproject.toml` line by line.
*   **Files:** `pyproject.toml`, `.python-version`, `uv.lock`, `src/rag/__init__.py`, `src/rag/{corpus,chunking,embedding,index,retrieval,generation,eval}/__init__.py`
*   **Instructions:**
    1.  `uv python pin 3.12` creates `.python-version` containing `3.12`.
    2.  Create `pyproject.toml` per 0.1:
        *   `[build-system]` with `hatchling`; wheel packages = `src/rag`; `[project.scripts] rag = "rag.cli:app"`; `requires-python = ">=3.12,<3.13"`.
        *   Runtime dependencies: `openai`, `pydantic`, `pydantic-settings`, `typer`, `pyyaml`, `numpy`, `pandas`, `pyarrow`, `pymupdf`, `tokenizers`, `mlflow-skinny`, `httpx`, `feedparser`.
        *   Dev dependency group: `pytest`, `pytest-cov`, `ruff`, `pre-commit`, `scikit-learn`.
        *   Optional group `ragas`: leave empty or absent until Phase 2.
        *   Ruff: `line-length = 100`, lint selects the default rules plus `I` (import sorting).
        *   Do **not** add PyTorch or MLX yet: PyTorch (with `src/rag/device.py`, as an optional dependency group) arrives in Phase 3 and MLX in Phase 4.
    3.  Easiest route: `uv add openai pydantic ...` and `uv add --dev pytest ...` so uv writes the version ranges, then add the build-system, scripts and ruff sections. Check: how uv writes dev groups (`[dependency-groups]`) in your uv version: `uv add --help`.
    4.  Package markers per 0.12: `src/rag/__init__.py` holds `__version__ = "0.1.0"`; the sub-package `__init__.py` files are empty.
    5.  `uv lock && uv sync`. Commit `uv.lock`.
*   **Hints for the tutor:**
    *   Explain the src layout: `src/rag` prevents tests from accidentally importing the working directory copy instead of the installed package.
    *   Explain `mlflow-skinny` (the lightweight client; no server UI, which `make mlflow-ui` runs through `uvx` instead) and why `scikit-learn` is dev-only (kappa reference in tests; the project computes kappa itself in Phase 2).
    *   Check-your-understanding: "What is the difference between a dependency range in `pyproject.toml` and a line in `uv.lock`?"
*   **Acceptance check:**
    ```bash
    uv sync --frozen
    uv run python -c "import rag, sys; print(rag.__version__, sys.version_info[:2])"   # 0.1.0 (3, 12)
    uv run python -c "import fitz, feedparser, openai, tokenizers, pyarrow; print('ok')"
    ```
    The `rag` console script does not exist yet to run until step 10 adds `cli.py`; that is expected.
*   **Common pitfalls:** PyMuPDF imports as `fitz` (older name) or `pymupdf`; the console script fails with an import error until `cli.py` exists (create a stub `app = typer.Typer()` if you want it earlier); forgetting to commit `uv.lock` makes CI differ from your Mac.

### Step 3: Ruff, pytest, pre-commit, GitHub Actions CI (design 0.7, 0.8)

*   **Goal:** a first green CI run on Ubuntu with lint, format check and tests.
*   **Why:** "If it only works on a Mac, CI fails." Doing it before real code means every later commit is checked.
*   **Mode:** `AI MAY WRITE`
*   **Files:** `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `tests/test_smoke.py` (temporary)
*   **Instructions:**
    1.  `.pre-commit-config.yaml` per 0.7: ruff (`ruff` with `--fix`) and `ruff-format` from the `astral-sh/ruff-pre-commit` repo; `check-added-large-files` with `--maxkb=5120` from `pre-commit/pre-commit-hooks`; a `repo: local` hook with `language: fail`, `files: ^\.env$` and a message, so `.env` can never be committed. Pin each repo's `rev` to a current tag: check: the repos' GitHub releases pages, or run `uv run pre-commit autoupdate`.
    2.  `uv run pre-commit install`.
    3.  `.github/workflows/ci.yml` per 0.8. On `push` and `pull_request`; one job on `ubuntu-latest`, `timeout-minutes: 15`; steps: checkout, install uv (the official `astral-sh/setup-uv` action; check: its current major tag in its README), `uv sync --frozen`, `uv run ruff check`, `uv run ruff format --check`, `uv run pytest --cov=src/rag --cov-fail-under=80`. No model server, no `ragas` group.
    4.  Add a temporary `tests/test_smoke.py` with `def test_import(): import rag`. Coverage of a near-empty package passes the 80% gate trivially; later it will not, which is intended pressure to test what you write.
    5.  Commit and push.
*   **Hints for the tutor:**
    *   `--frozen` vs `--locked`: explain, and let the learner decide whether CI should use `--locked` so a stale lock fails the build. Either is acceptable; the design says `--frozen`.
    *   Explain what each hook does and why `ruff format --check` fails CI instead of rewriting.
    *   Check-your-understanding: "Your test passes on your Mac and fails on Ubuntu. Name two likely causes." (Case-sensitive filesystem; a hard-coded `/Users/...` path; a macOS-only tool.)
*   **Acceptance check:** `uv run ruff check && uv run ruff format --check && uv run pytest` pass locally; after pushing, `gh run watch` (or the Actions tab) shows a green check. Try committing a file named `.env`: the hook must block it (then delete it).
*   **Common pitfalls:** a CI job that installs the dev group differently from local (use `uv sync --frozen` and make sure the dev group is installed by default); the workflow file in the wrong folder; the coverage gate failing later because CLI code is untested (test it with Typer's `CliRunner` in step 10).

### Step 4: Install Ollama, environment settings, re-apply after reboot (design 0.6, 0.9 steps 1–2)

*   **Goal:** Ollama runs with `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m`, `OLLAMA_CONTEXT_LENGTH=8192`, and one command re-applies them after a reboot.
*   **Why:** memory safety on 16 GB (N1) and the context length the whole project assumes.
*   **Mode:** `AI MAY WRITE` (Makefile target); you run the commands.
*   **Files:** `Makefile` (first targets: `setup`, `ollama-env`)
*   **Instructions:**
    1.  `brew install --cask ollama`, then open the Ollama app once (a menu-bar icon appears). Check: `ollama --version` and `curl -s http://localhost:11434/` prints "Ollama is running".
    2.  Settings for the Mac app are applied through launchd's environment, then the app is restarted. The target does roughly:
        ```bash
        launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
        launchctl setenv OLLAMA_KEEP_ALIVE 2m
        launchctl setenv OLLAMA_CONTEXT_LENGTH 8192
        osascript -e 'tell application "Ollama" to quit' ; sleep 2 ; open -a Ollama
        ```
        Check: Ollama's FAQ ("How do I configure Ollama server?", macOS section) for the current recommended method; the app may also have settings that override. Verify that the settings took effect (below).
    3.  `make setup` = `uv sync` plus `uv run pre-commit install`.
    4.  Why again after reboot: `launchctl setenv` values live in the user's launchd session and are cleared on reboot or logout. After every restart, run `make ollama-env` before any model work. (Optional, not required: a LaunchAgent plist that sets them at login. Ask the tutor only if the manual step annoys you.)
*   **Hints for the tutor:**
    *   Explain what each variable does and what goes wrong without it (two models loaded at 4 GB + 6 GB plus Python approaches the limit and the Mac swaps; default keep-alive holds a model after you are done).
    *   Symptom of forgetting the re-apply: after a reboot, `ollama ps` shows a context length different from 8192, or two models resident.
*   **Acceptance check:**
    ```bash
    make ollama-env
    launchctl getenv OLLAMA_CONTEXT_LENGTH        # 8192
    launchctl getenv OLLAMA_MAX_LOADED_MODELS     # 1
    launchctl getenv OLLAMA_KEEP_ALIVE            # 2m
    ```
    Final proof comes in step 5/17: after running a model, `ollama ps` shows the context column as 8192 (check: exact column name in your version) and the model unloads about two minutes after the last request.
*   **Common pitfalls:** setting variables in `~/.zshrc` does nothing for the GUI app (it does not read your shell profile); setting them but not restarting the app; running `ollama serve` in a terminal while the app is also running (port conflict).

### Step 5: Models and the tokenizer file (design 0.9 steps 3–4, 0.10, 0.23)

*   **Goal:** `qwen3.5-4b` and `nomic-embed-text` are available in Ollama, and `assets/tokenizers/nomic-embed-text-v1.5.json` is committed.
*   **Why:** these are the answer model and the embedder for Phases 0 to 2. The tokenizer file lets chunking and CI work with no network.
*   **Mode:** `AI MAY WRITE` (Modelfile template, Makefile target); you run and read everything.
*   **Files:** `docs/Modelfile.qwen4b.template`, `Makefile` (`ollama-import`), `assets/tokenizers/nomic-embed-text-v1.5.json`
*   **Instructions:**
    1.  Template `docs/Modelfile.qwen4b.template` (0.10):
        ```text
        FROM {{GGUF_PATH}}
        PARAMETER num_ctx 8192
        PARAMETER temperature 0
        ```
        Use the GGUF's built-in chat template; do not hand-write a `TEMPLATE`. `make ollama-import GGUF=<path>` fills the placeholder (for example with `sed`) into the git-ignored `docs/Modelfile.qwen4b` and runs `ollama create qwen3.5-4b -f docs/Modelfile.qwen4b`.
    2.  Import: `make ollama-import GGUF=$HOME/.cache/openwhispr/models/Qwen_Qwen3.5-4B-Q4_K_M.gguf`. Ollama copies the file into its own store (about 3 GB more disk); OpenWhispr's file is untouched. `ollama list` should show `qwen3.5-4b`.
    3.  Quick check: `ollama run qwen3.5-4b "Say hello in five words."`. If this errors (Qwen3.5 is a new architecture and your Ollama build may not support the GGUF), or the GGUF is missing, or the output is garbage or loops forever (a template problem), **fall back**: `ollama pull qwen3.5:4b` and use the name `qwen3.5:4b` in all configs from now on. The design says the fallback is `ollama pull`, not a hand-written template. Check: the tag name and size on the Ollama library page for `qwen3.5`.
    4.  `ollama pull nomic-embed-text`.
    5.  Tokenizer: download `tokenizer.json` from the `nomic-ai/nomic-embed-text-v1.5` Hugging Face repo once and commit it as `assets/tokenizers/nomic-embed-text-v1.5.json`:
        ```bash
        mkdir -p assets/tokenizers
        curl -L -o assets/tokenizers/nomic-embed-text-v1.5.json \
          https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/resolve/main/tokenizer.json
        uv run python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('assets/tokenizers/nomic-embed-text-v1.5.json'); print(t.encode('retrieval augmented generation').tokens)"
        ```
        Check: the file path on the Hugging Face repo page if the URL fails. It is Apache-2.0 licensed, so committing it is fine; confirm on the model card.
*   **Hints for the tutor:**
    *   Explain what a GGUF is (a single file with weights, tokenizer and metadata, for llama.cpp-family runtimes) and what Q4_K_M means at a high level (4-bit weights; Phase 4 digs into it). Explain why the answer model is only about 3 GB.
    *   Explain why the tokenizer is committed: chunk sizes in Phase 1 are counted in the embedder's own tokens (512), so the exact tokenizer must be pinned and available offline.
    *   `nomic-embed-text` is an embedding model, not a chat model; `ollama run nomic-embed-text` does not make sense.
*   **Acceptance check:**
    ```bash
    ollama list                                   # shows qwen3.5-4b (or qwen3.5:4b) and nomic-embed-text
    ollama run qwen3.5-4b "Say hello in five words."   # coherent reply (thinking text is still possible here; step 9 deals with it)
    curl -s http://localhost:11434/api/embed -d '{"model":"nomic-embed-text","input":"search_query: hello"}' | head -c 200
    ```
    The embed call returns a JSON array of numbers; `ollama ps` shows only one model loaded at a time.
*   **Common pitfalls:** the import path contains `~` (not expanded inside a Modelfile; use the absolute path); `ollama create` fails with "unsupported architecture" (update Ollama with `brew upgrade --cask ollama`, then fall back to pull); committing the filled `docs/Modelfile.qwen4b` (it is ignored, but check `git status`); a `tokenizer.json` saved as an HTML error page (open the first line).

### Step 6: Settings (design 0.5, 0.13)

*   **Goal:** `get_settings()` returns validated machine settings; an invalid value fails at startup naming the variable.
*   **Why:** one place for server address and paths; tests can swap them by pointing to a temp folder.
*   **Mode:** `AI MAY WRITE`
*   **Files:** `.env.example`, `src/rag/settings.py`, `tests/test_settings.py`
*   **Instructions:**
    1.  `.env.example` (0.5): `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, `LLM_CONTEXT_LENGTH=8192`, `DATA_DIR=data`, `RUNS_DIR=runs`, `MLFLOW_TRACKING_URI=sqlite:///mlflow.db`. No model names. `cp .env.example .env` (ignored by git).
    2.  `Settings(BaseSettings)` with those fields, all with the same defaults so nothing is required. `model_config` reads `.env` and ignores extra keys. `DATA_DIR` and `RUNS_DIR` are resolved against the repository root (find it from `__file__`, not the current directory, so `rag` works from any folder).
    3.  `get_settings()` is cached (`functools.lru_cache`). Tests that change environment variables must clear the cache.
    4.  Failing loudly: if validation fails (for example `LLM_CONTEXT_LENGTH=banana`), the error must name the variable. Pydantic's message names the field; make sure the text contains `LLM_CONTEXT_LENGTH` (upper-case) or wraps the error so it does. The test asserts this.
*   **Hints for the tutor:** explain precedence (env var beats `.env` beats default). Misconception: "settings are config". They are not; configs (step 8) describe experiments, settings describe the machine. Question: "Where does the answer model's name live, and why not here?"
*   **Acceptance check:**
    ```bash
    uv run pytest tests/test_settings.py -q
    LLM_CONTEXT_LENGTH=banana uv run python -c "from rag.settings import get_settings; get_settings()"   # fails and names the variable
    cd /tmp && uv run --project ~/projects/rag-project python -c "from rag.settings import get_settings as g; print(g().data_dir)"   # absolute path inside the repo
    ```
*   **Common pitfalls:** `lru_cache` makes tests see stale settings; relative `data_dir` resolved against the current directory (the third check catches it); `.env` read in CI where it does not exist (defaults must work).

### Step 7: Shared types (design 0.14)

*   **Goal:** Pydantic models for everything passed between components.
*   **Why:** later phases share these types, and the evaluation harness depends on `Answer`.
*   **Mode:** `AI MAY WRITE`
*   **Files:** `src/rag/types.py`
*   **Instructions:** implement exactly the models in 0.14: `Paper` (`id` versioned like `2610.01234v1`, `title`, `authors`, `submitted`, `categories`, `abstract`, `pdf_path`, `sha256`; every field except `pdf_path` comes straight from a lock-file line, so `parse_all()` can build a full `Paper` from the lock alone), `Page` (`number` 1-based, `text`, `section`), `Document` (`paper`, `pages`, `parser_version`), `Chunk` (`id`, `paper_id`, `text`, `char_start`, `char_end`, `page_start`, `page_end`, `section`, `n_tokens`; id = first 16 hex of SHA-256 over `paper_id`, `char_start`, chunk-config hash), `ScoredChunk`, `Citation`, `ChatResult` (`text`, `prompt_tokens`, `completion_tokens`, `latency_ms`), `Answer` (`question`, `text`, `citations`, `refused`, `retrieved`, `context_ids`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `config_hash`). Only the types this phase uses need tests now (`Paper`, `ChatResult`); the rest are exercised in Phase 1. Optional fields use `None` defaults where the design implies it (for example `Page.section`).
*   **Hints for the tutor:** why a typed model beats a dict (a typo in a key is a startup error, not a wrong score three weeks later). The Chunk id derivation is explained when it is used in Phase 1; just note it now.
*   **Acceptance check:** `uv run python -c "from rag.types import Paper, ChatResult; print(ChatResult(text='x', prompt_tokens=1, completion_tokens=1, latency_ms=5))"` prints the model; `ruff` and `pytest` pass.
*   **Common pitfalls:** mutable default lists (use `Field(default_factory=list)`); putting `datetime` and `Path` fields into things you later hash with `json.dumps` (step 8 explains).

### Step 8: Experiment configs and `config_hash` (design 0.15)

*   **Goal:** YAML experiment configs load into validated models, and `config_hash` gives a stable 10-character fingerprint.
*   **Why:** every output folder and MLflow run in the project is named by this hash. If it is wrong, results are mislabelled for the rest of the project.
*   **Mode:** models and `load_config`: `AI MAY WRITE`. **`config_hash` and `chunk_config_hash`: `YOU WRITE`** (they are short, learning-critical, and every later phase depends on their exact behaviour). **The tests for the hash are also YOU WRITE; write them first.**
*   **Files:** `src/rag/config.py`, `tests/test_config.py`
*   **Instructions:**
    1.  Models (AI may write): `ChunkerConfig` (`kind: "fixed"`, `size`, `overlap`, `tokenizer`), `EmbedderConfig` (`kind: "ollama"`, `model`), `RetrieverConfig` (`kind: "dense" | "bm25"`, `k`), `GeneratorConfig` (`prompt`, `model`, `top_n`, `max_tokens`), `PipelineConfig` combining them as `chunker`, `embedder`, `retriever`, `generator`; and `EvalConfig` (`qgen_model`, `judge_candidates: list[str]`, `judge_model: str | None`, `qgen_prompt_version`, `judge_prompt_version`, `seed`). Both reject unknown keys (`extra="forbid"`). `load_config(path)` reads YAML (`yaml.safe_load`) and validates. Dispatching to `PipelineConfig` or `EvalConfig` is the caller's choice; a simple `load_config(path, model=PipelineConfig)` works.
    2.  **You write** (signatures):
        ```python
        def config_hash(cfg: BaseModel) -> str: ...        # first 10 hex chars of SHA-256
        def chunk_config_hash(cfg: PipelineConfig) -> str: ...  # same recipe over the chunker section plus PARSER_VERSION
        ```
        Recipe from the design: SHA-256 over `json.dumps(cfg.model_dump(), sort_keys=True)`. Decide and be able to defend: which encoding goes into `.encode(...)`, why `sort_keys=True`, and what happens with non-JSON values (use `model_dump(mode="json")` so paths and dates become strings deterministically; ask the tutor why).
    3.  **Tests to write first (these are the contract):**
        *   unknown YAML key raises a validation error;
        *   the same config loaded from a YAML with keys in a different order gives the same hash;
        *   changing `retriever.k` changes `config_hash` but **not** `chunk_config_hash`;
        *   changing `chunker.size` changes both;
        *   changing `PARSER_VERSION` (monkeypatch `rag.corpus.parse.PARSER_VERSION`; add a minimal `corpus/parse.py` with `PARSER_VERSION = 1` now if it doesn't exist) changes `chunk_config_hash`;
        *   the hash is exactly 10 lowercase hex characters;
        *   a pinned value: hash a known small config and assert the literal result, so an accidental change to the recipe is caught (compute it once, verify by hand with `shasum -a 256`, paste it into the test).
*   **Hints for the tutor:**
    *   Do not give the body of `config_hash`. Ask: "What would two machines need to agree on for the same config to hash identically?" Then let them list: key order, encoding, number formatting, separators (the default `json.dumps` separators are fine as long as nobody changes them).
    *   Misconception: Python's built-in `hash()` would work. It is salted per process.
    *   Check-your-understanding: "You add a new optional field to `RetrieverConfig` with a default. Do all old hashes change? Why does that matter?" (Yes, because `model_dump` now includes the field; old cached folders no longer match. Decide on a rule: adding fields is a deliberate hash break and must be noted in the phase report.)
    *   Also discuss: should `qgen_model` be part of the hash of a pipeline run? (No: `EvalConfig` and `PipelineConfig` are hashed separately; runs are named by the pipeline config hash.)
*   **Acceptance check:** `uv run pytest tests/test_config.py -q` passes with all six tests; `echo -n '...' | shasum -a 256` of your serialised string matches the first 10 characters your function returns for the pinned test.
*   **Common pitfalls:** hashing `str(cfg)` (not stable); forgetting `sort_keys` only at the top level (it handles nested dicts too); hashing the YAML text instead of the parsed config (a comment change would change the hash); absolute paths in configs making hashes differ per machine (tokenizer path is repo-relative, as in the design).

### Step 9: Experiment: is thinking really off? (supports design 0.16, 0.25; risk table "Qwen thinking")

*   **Goal:** find, by measurement, a request option that makes your Ollama build and your `qwen3.5-4b` skip reasoning when called through the OpenAI-compatible API. Record which option worked.
*   **Why:** the design says "turns thinking off with the option Ollama supports through its OpenAI-compatible API, confirmed by the Phase 0 smoke test". This step does the confirming before the code is written. It is a few small experiments, not a guess.
*   **Mode:** `YOU WRITE` the experiment script (about 40 lines, throwaway, in `notes/` or the scratchpad; commit it to `notes/thinking-experiment.py` if you want the record). The AI explains the options and reviews. This is the project's first "measure everything" moment.
*   **Files:** `notes/thinking-experiment.py` (optional), results in `reports/phase0.md`
*   **What is known and what is not (verified from Ollama's docs on the date of writing, Nov 2026):**
    *   Ollama's **native** API takes a top-level boolean `"think": false` on `/api/chat` and `/api/generate`.
    *   Ollama's **OpenAI-compatible** `/v1/chat/completions` documents `reasoning_effort` (and a `reasoning` object with `effort`). For models that only have on/off thinking, a recognised effort maps to on and `"none"` maps to off. So `reasoning_effort="none"` is the first candidate.
    *   The docs do not say whether a `think` field in the body is honoured on `/v1`, nor which response field carries reasoning (it may arrive in the message content, or in a separate field the openai SDK does not model). Treat both as unknown and test.
    *   Whether Ollama treats **your imported GGUF** as a thinking-capable model depends on metadata in the imported model. `/api/show` reports capabilities. If the model is not marked as thinking-capable, a request option may be ignored while the model still thinks via its chat template. This is exactly the failure the import fallback (`ollama pull qwen3.5:4b`) exists for.
    *   Not sure whether Qwen3.5 still honours Qwen3's `/no_think` soft switch in the prompt. Check: model card on Hugging Face for `Qwen/Qwen3.5-4B`, and test it, but do not rely on it as the main method.
*   **Instructions (a test matrix, run each cell, record the result):**
    1.  Inspect capabilities: `curl -s http://localhost:11434/api/show -d '{"model":"qwen3.5-4b"}' | python -m json.tool | head -60`. Look for a capabilities list that includes `thinking`, and for the template text. Record it.
    2.  Pick a prompt that tempts reasoning: "What is 17 times 23? Answer with just the number." and another trivial one: "Say hello in five words."
    3.  Variants to send (use `curl` for the native ones, the `openai` package for the others):

        | Id | Endpoint | Option |
        |---|---|---|
        | A | `/v1/chat/completions` | none (baseline: does it think by default?) |
        | B | `/v1/chat/completions` | `reasoning_effort: "none"` |
        | C | `/v1/chat/completions` | `extra_body={"think": False}` (SDK passes extra JSON fields to the server) |
        | D | `/v1/chat/completions` | `extra_body={"reasoning": {"effort": "none"}}` |
        | E | `/api/chat` (native) | `"think": false`, `"stream": false` |
        | F | `/v1/chat/completions` | prompt suffix `/no_think` (only if the model card supports it) |

        Run the same matrix for the pulled model `qwen3.5:4b` if you imported the GGUF (it costs 2.5 GB to pull; do it only if the import variants fail).
    4.  For each cell, record: `completion_tokens` (or the native `eval_count`), the first 200 characters of `content`, and any extra fields in the raw response (`print(resp.model_dump())`, or `curl` and read the JSON; the `openai` SDK may keep unknown fields in `model_extra`).
    5.  **How to judge "off" without trusting any parsing:** a five-word reply should use about 10 to 30 completion tokens. If `completion_tokens` is in the hundreds, the model thought, even if the visible `content` looks clean (the reasoning may sit in a hidden field and still be counted). So the primary metric is **completion tokens for a trivial prompt**, the secondary is `<think>` or reasoning text anywhere in the raw JSON.
    6.  Decision rule: choose the **first option that gives (a) no reasoning text in `content`, (b) no reasoning field, and (c) completion tokens close to the answer length, on both prompts.** If only the native API works (E): use the `qwen3.5:4b` pulled model and test again; if that also fails on `/v1`, fall back to the stripping defence only plus a system-level instruction, and **write that risk into the report** (the project then pays the thinking-token cost on every call; measure it). If nothing works, stop and ask the tutor to help look at Ollama's issue tracker (check: github.com/ollama/ollama issues for "qwen3.5 think").
    7.  Note the Ollama version (`ollama --version`) next to the result: this is version-specific behaviour.
*   **Hints for the tutor:**
    *   Explain why thinking is harmful here (citations, refusal sentence, JSON verdicts, token budget) and why we strip as well as disable (belt and braces: a template change or server upgrade could bring it back).
    *   Explain that a hidden reasoning field is a trap: the visible text looks clean while latency and tokens balloon.
    *   Do not state which variant works. The learner finds out.
*   **Acceptance check:** a table with columns Id, option, completion tokens (two prompts), reasoning text present (yes/no), in `reports/phase0.md`; one variant is marked "chosen" with the evidence.
*   **Common pitfalls:** judging by the visible `content` only; testing with a long prompt where tokens do not distinguish the cases; Ollama still holding an older model so the first call includes load time (ignore the first call's timing); `extra_body` values nested wrongly (the SDK merges them into the top-level JSON body).

### Step 10: Model client `llm.py` and `rag chat` (design 0.16, 0.19 partial)

*   **Goal:** `LLMClient.chat(...)` returns a `ChatResult` with thinking off and stripped; `rag chat "..."` prints the reply, token counts, tokens/sec and a pass/fail line.
*   **Why:** every model call in 10 phases goes through this class. It is also the portability seam: `base_url` is the only thing that changes for vLLM.
*   **Mode:** `AI MAY WRITE` (the client, using your step 9 result for the thinking option) and CLI wiring. You write the **tests for stripping and the context warning yourself** or review them closely; they are short.
*   **Files:** `src/rag/llm.py`, `src/rag/cli.py` (Typer app with `chat`; `download` is added in step 15), `tests/test_llm.py`, `tests/conftest.py` (`FakeLLM`, see step 13)
*   **Instructions:**
    1.  `LLMClient(settings)` wraps `openai.OpenAI(base_url=..., api_key=..., max_retries=3, timeout=600)` (the SDK's built-in retries; no custom retry loop).
    2.  `chat(messages, model, temperature=0, seed=0, max_tokens=1024, json_schema=None) -> ChatResult`:
        *   passes the thinking-off option chosen in step 9;
        *   removes any `<think>...</think>` block from the text (regex, DOTALL; also handle an unclosed `<think>` by treating everything from it onward as reasoning, and a leading `</think>`; ask the tutor to enumerate the cases), and ignores any separate reasoning field;
        *   when `json_schema` is given, sends it as `response_format` (structured output; used in Phase 2);
        *   records latency in ms with a monotonic clock and `usage.prompt_tokens` and `usage.completion_tokens`;
        *   logs a warning if `prompt_tokens > 0.9 * LLM_CONTEXT_LENGTH` (silent truncation guard).
    3.  `embed(texts, model) -> np.ndarray` calls `/v1/embeddings` and returns raw `float32` vectors of shape `(n, dim)` in input order (sort by the response `index` field). No batching, no normalisation (that belongs to the Embedder).
    4.  A `ChatClient` `Protocol` with the `chat` signature so tests substitute `FakeLLM`.
    5.  `rag chat PROMPT [--model M]` (0.19): default model is the answer model name (the same string as in `configs/baseline_*.yaml`; for now a module constant `DEFAULT_CHAT_MODEL`, moved to config later). Prints: reply, prompt tokens, completion tokens, latency, `completion_tokens / seconds` as tokens/sec. Pass criterion: reply non-empty **and** contains no `<think>`, `</think>`, or reasoning text; exits non-zero otherwise. Also fail if completion tokens look inflated for the trivial prompt (a soft check: warn above 100 for "Say hello in five words.").
    6.  Tests (`tests/test_llm.py`), using an `httpx.MockTransport` injected through the SDK's `http_client` argument so no server is needed: reasoning stripped (complete block, unclosed block, none); warning fires near the limit (use `caplog`); `json_schema` becomes `response_format`; the request body contains the thinking-off option. Cover `rag chat` with Typer's `CliRunner` and a `FakeLLM` so coverage stays above the 80% gate.
*   **Hints for the tutor:**
    *   Walk through one raw HTTP request/response so the learner sees the OpenAI-compatible shape; `uv run python -c` with `httpx` posting to `/v1/chat/completions` is a good 5-line demo.
    *   Explain `seed` and `temperature=0`: greatly reduce, but do not guarantee, identical outputs across hardware and server versions. That is why runs are cached and compared with confidence intervals later.
    *   Explain `max_retries=3` and what it does and does not retry (connection errors, 429, 5xx; not a bad answer).
    *   Check-your-understanding: "A 4B model replies `<think>I should...` and then hits `max_tokens` before closing the tag. What does your stripper return, and what should the caller do?"
*   **Acceptance check:**
    ```bash
    uv run pytest tests/test_llm.py -q
    uv run rag chat "Say hello in five words."
    ```
    Expected output shape: a short greeting, `prompt_tokens`, `completion_tokens` in the tens, latency, tokens/sec, final line `PASS` (or your equivalent). Then `ollama ps` shows only `qwen3.5-4b` loaded.
*   **Common pitfalls:** `extra_body` placed as a normal keyword (the SDK raises on unknown arguments); `reasoning_effort` rejected by an older `openai` package (upgrade within the lock; check: the SDK's changelog) or by Ollama (fall back to `extra_body`); counting tokens by splitting on spaces (use `usage`); a zero `latency` division when mocked.

### Step 11: Embedder (design 0.17)

*   **Goal:** `OllamaEmbedder` produces unit-length vectors with the nomic prefixes.
*   **Why:** corpus selection (step 15) needs it, and Phase 1 builds the index on it. Normalisation is its job, nowhere else.
*   **Mode:** `AI MAY WRITE`; you write one test (normalisation) yourself.
*   **Files:** `src/rag/embedding/base.py`, `src/rag/embedding/ollama.py`, `tests/test_embedding.py`
*   **Instructions:**
    *   `Embedder` `Protocol`: `name: str`, `embed_documents(texts) -> np.ndarray`, `embed_queries(texts) -> np.ndarray`, shape `(n, dim)`, `float32`, rows of length 1.
    *   `OllamaEmbedder(client, model)`: prepends `search_document: ` or `search_query: `, sends batches (pick a size; it does not change results, only speed and memory; 32 to 64 is typical), concatenates, normalises each row. `name` identifies model plus prefix scheme (it names cache folders in Phase 1).
    *   Tests: prefixes are applied (check what the `FakeLLM`'s embed received); output rows have norm 1 within `1e-5`; order preserved across batches; empty input returns an array of shape `(0, dim)` or raises a clear error (decide and test).
*   **Hints for the tutor:** walk through the 3-4-5 example from the primer, then compute cosine on two real embeddings (`"search_query: dogs"`, `"search_document: puppies are young dogs"` vs an unrelated sentence) and show the dot product after normalising. Ask: "What happens to retrieval quality if you forget the prefix? Would you see an error?" (No error, just worse results: a silent failure, which is why a test pins the prefixes.)
*   **Acceptance check:** `uv run pytest tests/test_embedding.py -q`; and live:
    ```bash
    uv run python -c "
    from rag.settings import get_settings; from rag.llm import LLMClient; from rag.embedding.ollama import OllamaEmbedder
    import numpy as np
    e = OllamaEmbedder(LLMClient(get_settings()), 'nomic-embed-text')
    v = e.embed_documents(['puppies are young dogs','stock markets fell']); q = e.embed_queries(['baby dog'])
    print(v.shape, np.linalg.norm(v,axis=1), (v@q.T).ravel())"
    ```
    Shape `(2, 768)` (check: nomic's dimension), norms near 1, and the first score clearly above the second.
*   **Common pitfalls:** `nomic-embed-text` has a limited context in Ollama (check: `ollama show nomic-embed-text` for `context length`); an abstract plus prefix is far below it, but Phase 1's 512-token chunks plus prefix must also fit, and over-long input may be truncated silently or error out depending on version, so test one long input; normalising a float64 array and returning it (convert to float32); mixing up document and query prefixes.

### Step 12: Resumable batch runner `batch.py` (design 0.18)

*   **Goal:** `run_batch(items, key_fn, work_fn, out_path)` runs items one at a time, appends one JSON line per item, and on restart skips finished work.
*   **Why:** every long local job in the project (question generation, closed-book, judging, contextual chunks, distillation data) runs through this. A bug here wastes nights of compute or, worse, silently reuses stale results.
*   **Mode:** **`YOU WRITE`**. The resume logic (reading the existing file, last-line-wins, ignoring a truncated final line, skipping `ok: true`, retrying `ok: false`, orphan warning, Ctrl-C handling) is the learning-critical part. **Write the tests first**, then the code to pass them. The AI explains, gives hints and reviews; it does not hand over the function.
*   **Files:** `src/rag/batch.py`, `tests/test_batch.py`
*   **Contract (from design 0.18):**
    ```python
    def run_batch(items: Iterable[T], key_fn: Callable[[T], str],
                  work_fn: Callable[[T], object], out_path: Path) -> BatchSummary: ...
    ```
    `BatchSummary` (your choice of shape) should report counts: done before, ran now, failed now, orphaned keys.
    *   Line format: `{"key": str, "ok": bool, "result": object | null, "error": str | null, "ts": ISO-8601}`.
    *   Start: read `out_path` if it exists. An incomplete or invalid-JSON **last** line is ignored with a warning. The last line per key wins. Skip keys whose last line has `ok: true`; retry everything else.
    *   One item at a time (no threads). A failing item writes `ok: false` with the error string and the run **continues**.
    *   Append each line and **flush (and `os.fsync` if you want to survive a power cut; decide and justify)** before starting the next item.
    *   Ctrl-C: finish the current item, flush, exit with code 130. (Hint: a `SIGINT` handler that sets a flag, checked between items. Restore the old handler afterwards.)
    *   Warn when the file contains keys that are not in the current item set (orphans: stale results from a changed config).
    *   Callers build keys containing everything that changes the result: answers key = SHA-256 of qid + question text + config hash; grades key = answer key + judge model + judge prompt version; closed-book key = qid + question text + model. Provide a small helper `make_key(*parts) -> str` (SHA-256 of the parts joined with an unambiguous separator) if you want one.
*   **Tests to write first (each is a requirement from 0.25):**
    1.  Resume: run 10 items, raise `KeyboardInterrupt`-like failure after 4 (simulate by making `work_fn` stop the run), then run again: `work_fn` is called only for the remaining items (use a call counter).
    2.  Failed items are retried: item fails the first run (`ok: false`), succeeds on second; the last line wins and the file ends with `ok: true`.
    3.  A truncated final line (write half a JSON object by hand, no newline) is ignored with a warning, and the item is redone.
    4.  Last line per key wins: a file with an `ok: true` line followed by an `ok: false` line for the same key means the item is retried.
    5.  Orphaned keys: a file containing a key not in `items` triggers a warning (assert with `caplog`) and is not deleted.
    6.  A failing item does not stop the run.
    7. (Stretch) Duplicate keys within one `items` list: decide the behaviour (raise a clear error) and test it.
*   **Hints for the tutor:**
    *   Ask the learner to draw the state machine for one key across runs (absent, ok, failed, retried) before coding.
    *   Explain why appending beats rewriting the file (a crash during a rewrite can destroy everything; a crash during an append damages at most the final line).
    *   Explain why a corrupt line in the **middle** of the file is a different, more serious situation than a truncated last line, and what the learner chose to do (raise or skip with warning) and why.
    *   Misconception: "`ok: false` lines mean the job failed." They mean the item failed once and will be retried next run.
    *   Check-your-understanding: "You change the judge prompt version from v1 to v2 and re-run grading into the same file. What does the runner do, and why is that correct?" (New keys are not in the file, so all items run; old v1 lines become orphans and trigger a warning.)
*   **Acceptance check:** `uv run pytest tests/test_batch.py -q` passes all tests. Then a live test: write a 20-item job whose `work_fn` sleeps 1 second, start it, press Ctrl-C partway, check the exit code (`echo $?` gives 130) and the file contents (`wc -l`, `tail -2`), restart, and confirm it only does the remainder. Coverage of `batch.py` is above 90%.
*   **Common pitfalls:** opening the file in `"w"` mode on restart (wipes progress); not flushing (a crash loses the buffer); reading the whole file as `json.loads` per line without handling a blank trailing line; storing non-JSON results (numpy arrays) in `result`; treating the key as only the item id.

### Step 13: Test fixtures and the remaining tests (design 0.24, 0.25)

*   **Goal:** `FakeLLM`, `FakeEmbedder`, `tmp_settings`, and all Phase 0 test files in place.
*   **Why:** "Unit tests never call a real model." These fakes carry through all later phases.
*   **Mode:** `AI MAY WRITE` (fixtures and `test_download.py`, `test_embedding.py`, `test_settings.py`); you already wrote `test_config.py` and `test_batch.py`.
*   **Files:** `tests/conftest.py`, `tests/test_download.py` (written alongside step 15)
*   **Instructions:**
    *   `FakeLLM`: scripted replies matched by a prompt substring; records calls; can emit reasoning text (to test stripping); has `embed` returning deterministic vectors.
    *   `FakeEmbedder`: unit vectors from a generator seeded by the SHA-256 of each text, so equal text gives equal vectors and nothing depends on a model.
    *   `tmp_settings`: all paths and the MLflow URI point to a temporary folder (use `tmp_path` and `monkeypatch`, and clear the `get_settings` cache).
*   **Hints for the tutor:** why fakes are seeded from a hash (deterministic across machines, so CI never flakes), and what a fake cannot tell you (real model behaviour; that is what smoke tests and evaluation are for).
*   **Acceptance check:** `uv run pytest -q --cov=src/rag --cov-fail-under=80` passes locally and on CI.
*   **Common pitfalls:** fakes that accidentally call the network; tests that depend on the repo's `.env`.

### Step 14: `corpus/topic.txt` (design 0.20)

*   **Goal:** a one-paragraph description of the corpus topic, used as the query vector for ranking candidates.
*   **Why:** selection is "closest to this description wins", so the paragraph defines the whole corpus. Phase 1 to 3 techniques only show real differences if the 150 papers are on-topic and also mutually similar.
*   **Mode:** `YOU WRITE` (it is your judgement, about 100 words; the AI may critique it). It is a hand-written artefact, not code.
*   **Files:** `corpus/topic.txt`
*   **Instructions:** one paragraph, plain prose, covering: retrieval-augmented generation; dense and sparse retrieval; reranking; embedding models; LLM agents and tool use; evaluation of LLM systems. Write it like an abstract, not a keyword list, because the embedder compares meaning, and the document-style text (title plus abstract) it will be compared with is prose. Commit it before running the selection, because the lock is only reproducible with this exact text.
*   **Hints for the tutor:** ask the learner to predict which kinds of papers will rank at the top and which will be missed (for example, a paper about "efficient inference" will rank low even if popular). Warn about a too-broad paragraph (every ML paper matches a bit) and a too-narrow one (only RAG papers; no agents or evaluation, so later phases have nothing to compare).
*   **Acceptance check:** the file exists, is one paragraph, about 80 to 150 words, mentions all six themes; committed.
*   **Common pitfalls:** editing it after the lock is built (the corpus no longer matches its stated topic; document the date if you ever do); bullet lists.

### Step 15: arXiv downloader, selection loop, lock file (design 0.21, 0.22, 0.19 `download`)

*   **Goal:** `rag download --rebuild-lock` selects 150 papers, downloads their versioned PDFs, and writes `corpus/papers.lock.jsonl`; `rag download` (no flag) verifies every hash.
*   **Why:** the corpus must be identical on every machine and never drift. Hash pinning detects silent changes (G7).
*   **Mode:** `AI MAY WRITE` (HTTP, XML parsing, file handling), with one exception you should do yourself: **write the arXiv query string by hand and test it in `curl` first** (so you understand the API). You also read the whole module and explain it back.
*   **Files:** `src/rag/corpus/download.py`, `corpus/papers.lock.jsonl`, `tests/test_download.py`, CLI `download`.
*   **Instructions:**
    1.  **Explore with curl first (10 minutes).**
        ```bash
        curl -s -A "rag-learning-project" -G "https://export.arxiv.org/api/query" \
          --data-urlencode 'search_query=(cat:cs.CL OR cat:cs.IR OR cat:cs.LG) AND submittedDate:[202609010000 TO 202611262359] AND (abs:retrieval OR abs:rerank*)' \
          --data-urlencode 'start=0' --data-urlencode 'max_results=5' --data-urlencode 'sortBy=relevance' | head -60
        ```
        Look at `<opensearch:totalResults>`, `<id>` (contains `v1`), `<arxiv:comment>`, and the `<link title="pdf" ...>`. Adjust the end date to the day you run it (the date range ends on the lock-build day). Wildcards and quoting rules for phrases: check the API user manual and test each keyword form; do not assume.
    2.  **The functions (0.21):**
        *   `fetch_candidates()`: pages through the query from Fixed parameters (categories `cs.CL OR cs.IR OR cs.LG`; submitted `2026-09-01` to the lock-build date; keywords in title or abstract: retrieval, retrieval-augmented, RAG, rerank, embedding, agent, tool use, evaluation; sorted by relevance; **at most 2,000 candidates**; 100 results per page; **3 seconds between requests**). An empty or failed page is retried up to 3 times. Candidates are `Paper`-like records with the versioned id from `entry.id`.
        *   `rank_candidates(candidates, topic_text, embedder)`: embeds `title + " " + abstract` as documents and the topic paragraph as one query, then sorts by cosine similarity (a dot product, because the embedder returns unit vectors). Keep the score.
        *   `select_and_download(ranked, n=150)`: walk the ranking in order; skip withdrawn papers (comment contains "withdrawn", case-insensitive, or no PDF link); download `https://arxiv.org/pdf/<id>v<N>` to `data/raw/<id>v<N>.pdf`; count pages with PyMuPDF; delete and skip PDFs over 40 pages; record SHA-256; stop at 150.
        *   Write `corpus/papers.lock.jsonl`, one line per paper: versioned id, title, authors, categories, abstract, submitted date, pages, similarity score, SHA-256 (0.22). The abstract is needed later to pair similar papers for comparison questions, and `Paper` needs authors and categories.
        *   `run(rebuild_lock=False)`: if the lock exists and `rebuild_lock` is false, **only download missing PDFs and verify every SHA-256, failing loudly on a mismatch**. Selection runs only when there is no lock or `--rebuild-lock` is given.
    3.  **The selection loop (what to do, in order):**
        1.  Confirm `corpus/topic.txt` is committed and Ollama has `nomic-embed-text` loaded.
        2.  Run `caffeinate -i uv run rag download --rebuild-lock`. Expect: ~20 candidate pages at 3 s each, ~2,000 abstract embeddings, then ranked PDF downloads (each with a 3 s pause: be polite), page counting. Log progress so you can watch it.
        3.  **Inspect the result, do not trust it.** Print the top 10, the bottom 10 and the score distribution (`jq -r '[.score,.title]|@tsv' corpus/papers.lock.jsonl | sort -rn | sed -n '1,10p;140,150p'`). Read 20 titles. Questions: Are they on topic? Are there many near-duplicates (good: hard retrieval) or one dominant sub-topic (bad)? How many were rejected as too long or withdrawn?
        4.  If the selection is poor, change **one thing** (the topic paragraph, or the keyword list) and re-run `--rebuild-lock`; note what you changed and why in `reports/phase0.md`. The 40-page filter and the 150 count are fixed. Do this at most two or three times. This is the only time the lock may be rebuilt.
        5.  When satisfied: `git add corpus/papers.lock.jsonl corpus/topic.txt && git commit`. **Record the lock-build date in the commit message and `reports/phase0.md`.**
        6.  Prove reproducibility: delete `data/raw/` (or a few PDFs), run `uv run rag download` (no flag): it re-downloads only what is missing and every hash verifies. Then flip one byte in one PDF and confirm the run fails naming that paper.
    4.  Tests (`tests/test_download.py`, HTTP mocked with `httpx.MockTransport` or `respx`-free monkeypatching, and `FakeEmbedder`): ranking order follows scores; refill past rejected papers (withdrawn, too long) until `n` pass; reuse of an existing lock (no search requests made, only missing PDFs fetched); SHA-256 mismatch raises.
*   **Hints for the tutor:**
    *   Explain why ranking by embedding similarity beats pure keyword matching (keywords like "agent" match unrelated papers on "reinforcement-learning agents in games"), and its weakness (the embedder's idea of similar).
    *   Explain what "pinning" protects against: an author uploads v2 and the text, and therefore every page number and quote, changes.
    *   Caveat to discuss: arXiv could regenerate the PDF bytes of the same version (for example a re-render), changing the hash without changing the content. If a mismatch happens on a fresh download, compare the extracted text before concluding the paper changed. Check: whether this occurs in practice by re-downloading three PDFs on two different days.
    *   Check-your-understanding: "Why is the topic paragraph embedded as a *query* and the abstracts as *documents*?" (Matching the prefixes the model was trained with.)
*   **Acceptance check:**
    ```bash
    wc -l corpus/papers.lock.jsonl                      # 150
    ls data/raw/*.pdf | wc -l                           # 150
    uv run rag download                                 # verifies 150 hashes, prints OK, exits 0
    uv run pytest tests/test_download.py -q
    jq -r '.id' corpus/papers.lock.jsonl | grep -c 'v[0-9]'   # 150: every id is versioned
    jq '.pages' corpus/papers.lock.jsonl | sort -n | tail -1  # 40 or less
    ```
*   **Common pitfalls:** hitting the API faster than one request per 3 seconds (you may be rate-limited or blocked; the sleep belongs inside the fetch loop, including between PDF downloads); using the unversioned `abs/<id>` URL (always the latest version); feedparser returning the id as a URL (`http://arxiv.org/abs/2610.01234v1`; take the last path segment); forgetting that a date-range filter uses `submittedDate` (first submission) not `lastUpdatedDate`; counting pages after the download only to find the file is an HTML error page (check the PDF opens before hashing); an API page that returns zero entries once because of a transient error (this is what the 3 retries are for), which would otherwise truncate your candidates silently; hashing the file before it is fully written (write to a temporary name and rename when complete).

### Step 16: Makefile, README, `docs/setup-mac.md` (design 0.6, 0.9, 0.11)

*   **Goal:** documented, one-command entry points, so a fresh clone can follow the docs.
*   **Why:** G7 says a fresh Mac can reproduce everything from documented commands. Docs you cannot follow are bugs.
*   **Mode:** `AI MAY WRITE`
*   **Files:** `Makefile`, `README.md`, `docs/setup-mac.md`
*   **Instructions:**
    *   `Makefile` targets (0.6): `setup`, `ollama-env`, `ollama-import GGUF=<path>`, `lint`, `test`, `mlflow-ui` (`uvx mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`; 5001 because macOS uses 5000 for AirPlay), `download`, `ingest` and `index CONFIG=...` under `taskpolicy -b`, `ask Q=... [CONFIG=...]`, `eval-run CONFIG=...`, `qgen TYPE=... N=...` and `closed-book` under `caffeinate -i`. Targets for later phases may be stubs that call commands that do not exist yet: mark them clearly or add them when needed. Makefiles need tab indentation and `.PHONY`.
    *   `docs/setup-mac.md` (0.9) with these seven parts: (1) `brew install --cask ollama` and start it; (2) `make ollama-env`, with the "lost on reboot, run again" note; (3) answer model: import the OpenWhispr GGUF with `make ollama-import GGUF=...`, else or on failure `ollama pull qwen3.5:4b` and use that name in configs; (4) `ollama pull nomic-embed-text`; (5) `make setup && make test`; (6) `rag chat "Say hello in five words."`, which passes if the reply is non-empty with no reasoning text, and prints tokens/sec to record in `reports/phase0.md`; (7) N2 notes: `taskpolicy -b` runs a command at background CPU priority so the Mac stays responsive; `caffeinate -i` stops idle sleep while the command runs; keep the lid open and the charger connected overnight. Add the thinking-off finding from step 9.
    *   `README.md` (0.11): what the project is, links to `ROADMAP.md` and the design doc, quick start pointing to `docs/setup-mac.md`, the CLI table.
*   **Hints for the tutor:** explain `taskpolicy -b` and `caffeinate -i` precisely (what each does and does not do: `caffeinate` does not stop the lid-close sleep on battery, which is why the instructions say lid open and on power). Explain Makefile as a task runner here, not a build system.
*   **Acceptance check:** `make lint test` passes; read `docs/setup-mac.md` as a stranger (or ask the tutor to role-play one) and confirm each command exists and each target is spelled right; `make -n ollama-import GGUF=/x` prints the command it would run.
*   **Common pitfalls:** spaces instead of tabs; hard-coded `/Users/<you>` paths in docs; `make` running `uv` from another working directory.

### Step 17: Smoke test, tokens/sec, Phase 0 report (design 0.9 step 6; Done criterion)

*   **Goal:** prove the done criteria and record numbers.
*   **Why:** the Phase 2 report needs a time budget in hours, derived from these tokens/sec numbers (risk: "Heat and run time").
*   **Mode:** `YOU WRITE` the measurements and the report (it is your record); the AI may write a throwaway benchmark script.
*   **Files:** `reports/phase0.md`, optional `notes/bench.py`
*   **Instructions:**
    1.  **Reboot rehearsal (recommended, 5 minutes):** `make ollama-env` after a restart or logout, then `ollama ps`: confirm the settings are back. Understand what you would see if you forgot.
    2.  `uv run rag chat "Say hello in five words."` three times; ignore the first (model load). Record completion tokens, latency and tokens/sec (OpenAI-compatible: completion tokens divided by wall time).
    3.  **Decode tokens/sec** with Ollama's own numbers: `ollama run qwen3.5-4b --verbose "Write a 150 word summary of how retrieval-augmented generation works."` prints `eval rate` (decode) and `prompt eval rate` (prefill). Or POST to `/api/chat` with `"stream": false, "think": false` and compute `eval_count / (eval_duration / 1e9)`. Record both, and the prompt length used.
    4.  **Embedder throughput:** embed 64 real abstracts from the lock file (documents) via the Embedder; record texts per second and, using `usage.prompt_tokens` from the `/v1/embeddings` response if present (check), tokens per second. Run it twice and note the variance.
    5.  Run each measurement cold (right after the model loaded) and after a few minutes of continuous use: a fanless Air may throttle. Note if numbers drop; this is the number that predicts overnight job durations.
    6.  Estimate one Phase 2 workload for planning: if the answer model decodes at X tokens/sec and a typical answer is about 150 tokens plus a 5-chunk prompt, then 200 questions take about `200 * (150 / X + prefill)` seconds. Write the estimate; Phase 2 compares it with reality.
    7.  Write `reports/phase0.md` from the template below. Commit. Push. Confirm CI is green.
*   **Acceptance check:** see the Definition of done below.
*   **Common pitfalls:** timing the first call after loading (includes load time); comparing OpenAI-compatible wall-clock tokens/sec with Ollama's decode-only number as if equal; measuring on battery with the laptop hot and not saying so.

---

## Experiments to run and record

Phase 0 has two small measurement experiments (not run through the Phase 2 harness, which does not exist yet). Log results in `reports/phase0.md`; MLflow is used from Phase 1 on.

| # | Experiment | What changes | What stays fixed | Metric | Decision rule |
|---|---|---|---|---|---|
| E1 | Thinking-off (step 9) | request option (A to F) | model, prompt, temperature 0, seed 0, context 8192, Ollama version | completion tokens for a trivial prompt; reasoning text present in raw JSON (yes/no) | choose the first variant with no reasoning text and tokens near answer length on both prompts; if none, use the pulled model; if none, strip-only and record the cost |
| E2 | Throughput (step 17) | cold vs warm; decode vs wall-clock | model, prompt length, power | tokens/sec for answer model (decode and wall-clock); embedder texts/sec and tokens/sec | no pass/fail; the numbers feed the Phase 2 time budget; flag a drop above 20% between cold and warm as thermal throttling |
| E3 (optional) | Corpus selection quality (step 15) | topic paragraph or keyword list (one change per rebuild) | the 150 count, 40-page filter, embedder | titles read by you: on-topic count out of 20 sampled, spread of scores, number of near-duplicate pairs | keep the variant with more on-topic titles; maximum three rebuilds; record each |

---

## Checkpoint quiz

Ask these one at a time. Do not show the answers until the learner has answered.

1.  What does `uv.lock` contain that `pyproject.toml` does not, and why does CI install with `--frozen`?
2.  Why pin Python to 3.12 when your system Python is 3.15?
3.  You set `LLM_CONTEXT_LENGTH=banana`. What happens, and where in the code is that guaranteed?
4.  Why are model names kept out of `.env` and in the config files?
5.  Two YAML configs are identical except for key order. Do they have the same `config_hash`? Which line of your function guarantees it?
6.  You change `retriever.k` from 20 to 30. Which hash changes, which does not, and what does that save you?
7.  Code reading: `hashlib.sha256(json.dumps(cfg.model_dump()).encode()).hexdigest()[:10]`. Name two ways this could give different hashes for the same experiment on two machines.
8.  `a = (3, 4)`, `b = (4, 3)`. What is cosine similarity? What is the dot product after normalising both?
9.  What happens to retrieval if `search_query: ` is forgotten on queries? Would anything raise an error?
10. What does `/v1/chat/completions` have in common between Ollama and vLLM, and what is the one setting you change to move between them?
11. In your thinking experiment, why was `completion_tokens` a better signal than looking at the reply text?
12. A batch job crashed while writing line 57 of the output. On restart, what exactly does your runner do with that line?
13. The file has `{"key":"a","ok":true}` followed later by `{"key":"a","ok":false}`. Is item `a` re-run? Why is that the right rule?
14. You switch the judge model and re-run grading into the same output file. Which keys change, and what happens to the old lines?
15. What does the lock file pin, and why would pinning the paper id without the version not be enough?

### Answers (tutor only)

1.  The exact resolved version and file hash of every package including transitive ones; `pyproject.toml` has only allowed ranges. `--frozen` installs exactly the lock without re-resolving, so CI equals your Mac. (`--locked` additionally fails if the lock is stale.)
2.  PyTorch, MLX and many ML packages do not support 3.15 yet; uv downloads its own 3.12. `requires-python = ">=3.12,<3.13"` enforces it.
3.  Startup fails with a validation error naming `LLM_CONTEXT_LENGTH`. Guaranteed by the typed `int` field in `Settings` plus the `get_settings()` accessor (and a test).
4.  The config hash names every output; if the model name were only in `.env`, two runs with different models could share a hash and be mistaken for each other. `.env` holds machine-specific values only.
5.  Yes. `sort_keys=True` in `json.dumps` over `model_dump()` (and hashing the parsed config, not the YAML text).
6.  `config_hash` changes (it names the run), `chunk_config_hash` does not (it covers only the chunker section and `PARSER_VERSION`). The chunks file and the document embeddings can be reused instead of recomputed.
7.  Examples: no `sort_keys` (key order), non-JSON values such as `Path` or `datetime` serialising differently or raising (use `mode="json"`), absolute paths in config, floats formatted differently, a different default separator or encoding, and Python's randomised `hash()` if used.
8.  Cosine = 24/25 = 0.96; after normalising, (0.6, 0.8) and (0.8, 0.6) give 0.48 + 0.48 = 0.96. Same value.
9.  Query vectors are not placed where the model expects them, so ranking quality drops. No error: a silent failure, which is why a test pins the prefixes.
10. Both serve the OpenAI request and response shapes, so the `openai` client works unchanged. `LLM_BASE_URL` changes (plus model names in configs).
11. Reasoning may sit in a separate field or be hidden, so the visible reply can look clean; a five-word answer using hundreds of completion tokens reveals the thinking.
12. It is an invalid or incomplete final line: ignored with a warning, the key is not considered done, and the item is re-run and appended again.
13. Yes; the last line per key wins, and it says not ok, so the item is retried. This means the most recent state of an item is always the truth.
14. Grade keys include the judge model and prompt version, so all keys change, all items run again, and the old lines are orphans that trigger a warning (they are not deleted).
15. The paper's exact version and the PDF's SHA-256 (and the selection itself). A paper can be revised (`v2`), changing text and page numbers, which would invalidate evidence quotes and citations; the hash detects even a silent byte change.

---

## Reading list

| Item | What to look for | Supports |
|---|---|---|
| uv documentation: "Projects" and "Locking and syncing" (docs.astral.sh/uv) | How the lock is resolved; `--frozen` vs `--locked` | Step 2, 3 |
| pydantic-settings documentation (docs.pydantic.dev, "Settings Management") | Source priority, `.env` support, validation errors | Step 6 |
| Ollama docs: FAQ ("How do I configure Ollama server?"), "OpenAI compatibility", "Thinking" (docs.ollama.com) | Env variables on macOS; supported request fields; `reasoning_effort` and the native `think` field | Steps 4, 9, 10 |
| Qwen3.5 model card on Hugging Face (`Qwen/Qwen3.5-4B`) | How thinking is toggled; recommended sampling; chat template notes (check: exact repo name) | Step 9 |
| `nomic-embed-text-v1.5` model card (Hugging Face `nomic-ai`) | Task prefixes, context length, licence | Steps 5, 11 |
| arXiv API User's Manual (info.arxiv.org/help/api/user-manual.html) | Query syntax, date ranges, rate limits and terms of use | Step 15 |
| OpenAI API reference: chat completions and embeddings | The request and response fields your client sends and reads | Steps 9, 10 |
| Ollama blog or docs on structured outputs (check: docs.ollama.com) | How `response_format` and JSON schema are passed (used in Phase 2) | Step 10 |
| Kleppmann, "Designing Data-Intensive Applications", Ch. 3 (append-only logs) | Why appending to a log is crash-safe | Step 12 |

---

## Interview prep

1.  **"How do you make an ML project reproducible?"**
    *   Python pinned to 3.12 with uv; `uv.lock` committed; CI installs `--frozen` on Ubuntu so Mac-only breakage is caught.
    *   Data pinned too: 150 arXiv papers by version and SHA-256 in `papers.lock.jsonl`; `rag download` fails on a mismatch.
    *   Experiments named by a config hash that includes every model name; cite the lock-build date and that results trace to a hash.
2.  **"What is a lockfile and why commit it?"**
    *   Exact resolved versions plus hashes of all transitive dependencies; ranges alone drift over time.
    *   Cite a concrete case from your project if you hit one (a CI-only failure caused by a version difference).
3.  **"Why use the OpenAI-compatible API for local models?"**
    *   Same client for Ollama, vLLM and others; moving to vLLM in Phase 10 changes `LLM_BASE_URL` and model names.
    *   Trade-off: server-specific features (Ollama's `think`) need care; you tested which option worked and wrote a test pinning it.
4.  **"How did you handle Qwen3.5's thinking output?"**
    *   Measured variants with completion tokens as the signal; name the variant that worked on your Ollama version and your numbers (tokens for the trivial prompt before and after).
    *   Defence in depth: disabled in the request, stripped in code, smoke test fails on leakage.
5.  **"Why normalise embeddings?"**
    *   Cosine becomes a dot product, so search is one matrix product; avoids length effects; owned by the Embedder in one place.
    *   Mention the nomic prefixes and the silent-failure risk.
6.  **"How do you design a job that can be interrupted and resumed?"**
    *   Append-only JSONL with `ok` flag, flush per item, last line wins, ignore a truncated last line, keys include everything that changes the result, orphan warning.
    *   Mention your Ctrl-C test and the exit code 130.
7.  **"What goes in config versus environment variables?"**
    *   Environment holds machine-specific values (address, paths); config holds everything that changes results (models, sizes, prompts), and its hash names outputs.
    *   Example of the bug this prevents.
8.  **"How would you pin a corpus that comes from a changing external source?"**
    *   Version in the id, SHA-256 per file, a committed lock file, a verify step, the date range ending on the build day.
    *   Mention how many candidates were rejected (too long, withdrawn) from your run.
9.  **"How do you size a long job on limited hardware?"**
    *   Measured tokens/sec for the answer model (decode vs wall-clock) and embedder, cold and warm; estimate hours; give your numbers and any throttling you saw.
    *   One model loaded at a time, `OLLAMA_KEEP_ALIVE=2m`, `caffeinate -i`, `taskpolicy -b`.
10. **"What would you do if CI passes locally but fails on Ubuntu?"**
    *   Likely causes (paths, case sensitivity, missing network assets, tools only on macOS); the tokenizer file is committed for exactly this reason.
11. **"How do you test code that calls an LLM?"**
    *   Fakes (`FakeLLM`, `FakeEmbedder` seeded from SHA-256), mocked HTTP transport, a thin `ChatClient` protocol; what the fakes cannot verify and which smoke test covers it.

---

## Phase report template

Copy to `reports/phase0.md`.

```markdown
# Phase 0 report: Setup

Date completed: YYYY-MM-DD       Git commit: <hash>       CI run: <link>

## Environment
- Mac: MacBook Air M5, 16 GB, macOS <version>; Python 3.12.x via uv; uv <version>
- Ollama version: <ver>       Settings: MAX_LOADED_MODELS=1, KEEP_ALIVE=2m, CONTEXT_LENGTH=8192
- Answer model: qwen3.5-4b (imported from OpenWhispr GGUF | pulled qwen3.5:4b). Reason if pulled: <...>
- Embedder: nomic-embed-text (dimension <n>)

## Thinking-off experiment (E1)
| Id | Option | Completion tokens ("5 words") | Completion tokens (17x23) | Reasoning text present |
|---|---|---|---|---|
| A | none | | | |
| B | reasoning_effort="none" | | | |
| C | extra_body think false | | | |
| D | extra_body reasoning.effort | | | |
| E | native /api/chat think false | | | |
| F | /no_think in prompt | | | |
Chosen: <id>. Evidence: <...>. Capabilities from /api/show: <...>.

## Throughput (E2)
| Model | Measure | Cold | Warm (after N min) | Notes (power, temperature) |
|---|---|---|---|---|
| qwen3.5-4b | decode tokens/sec (Ollama eval rate) | | | |
| qwen3.5-4b | prefill tokens/sec | | | |
| qwen3.5-4b | wall-clock tokens/sec (rag chat) | | | |
| nomic-embed-text | texts/sec (64 abstracts) | | | |
| nomic-embed-text | tokens/sec | | | |
Planning estimate for 200 answers: <hours>. (Phase 2 will compare.)

## Corpus
- Lock built on: YYYY-MM-DD (date range 2026-09-01 to that day)
- Candidates fetched: <n>; rejected (withdrawn / over 40 pages / no PDF): <n / n / n>
- Final: 150 papers. Pages: min/median/max <..>. Score range: <top> to <bottom>.
- Rebuilds and what changed each time: <...>
- Reproducibility check (delete PDFs, re-run `rag download`; flipped-byte check): <result>
- Titles sampled (20): on-topic <n>/20. Notable gaps or surprises: <...>

## Decisions and deviations from the design
- <e.g. `--locked` instead of `--frozen`; hash rule for adding config fields; anything changed>

## What surprised me
- <...>

## Open issues / risks for Phase 1
- <e.g. nomic context length limit; any parse-risk papers noticed>

## Test and CI status
- Tests: <n> passing; coverage <x>%; CI green on Ubuntu: yes/no
```

---

## Definition of done

*   [ ] Public GitHub repo exists; `main` has all Phase 0 code; CI (ruff check, ruff format check, pytest with coverage at least 80%) is green on Ubuntu.
*   [ ] `uv sync --frozen` works from a fresh clone; Python is 3.12; `uv.lock` is committed.
*   [ ] Pre-commit hooks installed and blocking `.env` and files over 5 MB.
*   [ ] Ollama installed; `make ollama-env` applies and `launchctl getenv` shows the three settings; you know to re-run it after a reboot.
*   [ ] `qwen3.5-4b` (imported or pulled) and `nomic-embed-text` listed by `ollama list`; tokenizer file committed at `assets/tokenizers/nomic-embed-text-v1.5.json`.
*   [ ] `config_hash` and `chunk_config_hash` written by you, with tests passing, including the pinned-value test.
*   [ ] `batch.py` written by you, all six or seven tests passing, and a live Ctrl-C and resume demonstration done.
*   [ ] `uv run rag chat "Say hello in five words."` replies with no thinking text, exits 0, and prints tokens/sec.
*   [ ] `corpus/topic.txt` and `corpus/papers.lock.jsonl` committed; `wc -l` is 150; `uv run rag download` verifies all 150 SHA-256 hashes; the lock-build date is recorded.
*   [ ] `reports/phase0.md` filled in, including the thinking experiment table and tokens/sec for **both the answer model and the embedder**.
*   [ ] `docs/setup-mac.md`, `README.md`, `Makefile` committed; the setup doc was followed top to bottom once.
*   [ ] Quiz done; you can explain every line of `config.py`'s hash, `batch.py`, and `llm.py` aloud.

---

## Handoff

Phase 1 needs from Phase 0:

*   **Pinned corpus:** `corpus/papers.lock.jsonl` (150 versioned ids with SHA-256) and `data/raw/<id>v<N>.pdf` verified by `rag download`. Do not rebuild the lock.
*   **Environment:** Python 3.12 via uv, `uv.lock`, the `rag` console script, green CI.
*   **Models:** the exact answer-model name that works (`qwen3.5-4b` or `qwen3.5:4b`; put it in `configs/baseline_*.yaml`), `nomic-embed-text` and its dimension, `assets/tokenizers/nomic-embed-text-v1.5.json`.
*   **Interfaces to build on:** `Settings`/`get_settings`, the `types.py` models, `PipelineConfig`/`config_hash`/`chunk_config_hash`, `LLMClient.chat/embed` with the working thinking-off option, `Embedder` (`embed_documents`, `embed_queries`, normalised), `run_batch`, the Typer `app` in `cli.py`, test fakes in `tests/conftest.py`.
*   **Numbers and decisions** (from `reports/phase0.md`): tokens/sec (decode and wall-clock) for the answer model; embedder throughput; which thinking-off variant worked and on which Ollama version; the nomic context-length behaviour you observed; any config-hash rules you set; and the lock-build date.
*   **Habits:** run `make ollama-env` after every reboot; heavy jobs under `caffeinate -i` (overnight) or `taskpolicy -b` (daytime).
