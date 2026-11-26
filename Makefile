# Task runner. Mac-only targets (ollama-*) are not used in CI.

OLLAMA_BIN = $(shell brew --prefix)/opt/ollama/bin/ollama
OLLAMA_LABEL = com.rag.ollama
OLLAMA_PLIST = $(HOME)/Library/LaunchAgents/$(OLLAMA_LABEL).plist
OLLAMA_LOG = $(HOME)/Library/Logs/ollama-rag.log
USER_ID = $(shell id -u)

.PHONY: setup ollama-env ollama-status ollama-import lint test

## Install the locked environment and the git hooks
setup:
	uv sync --locked
	uv run pre-commit install

## Install/refresh the Ollama LaunchAgent with the project settings and restart the server
ollama-env:
	-brew services stop ollama 2>/dev/null
	mkdir -p $(dir $(OLLAMA_PLIST)) $(dir $(OLLAMA_LOG))
	sed -e 's|@OLLAMA_BIN@|$(OLLAMA_BIN)|' -e 's|@LOG_PATH@|$(OLLAMA_LOG)|' \
	    docs/ollama/$(OLLAMA_LABEL).plist.template > $(OLLAMA_PLIST)
	plutil -lint $(OLLAMA_PLIST)
	-launchctl bootout gui/$(USER_ID)/$(OLLAMA_LABEL) 2>/dev/null; sleep 1
	launchctl bootstrap gui/$(USER_ID) $(OLLAMA_PLIST)
	curl -s --retry 10 --retry-delay 1 --retry-connrefused http://localhost:11434/; echo

## Show the running server's settings and loaded models
ollama-status:
	@launchctl print gui/$(USER_ID)/$(OLLAMA_LABEL) | grep -E 'state =|pid =|OLLAMA_'
	@ollama ps

## Import a local GGUF as the answer model: make ollama-import GGUF=$$HOME/path/to/model.gguf
ollama-import:
	@test -n "$(GGUF)" || { echo 'Usage: make ollama-import GGUF=/absolute/path/to/model.gguf'; exit 1; }
	@test -f "$(GGUF)" || { echo 'GGUF not found: $(GGUF)'; exit 1; }
	sed 's|{{GGUF_PATH}}|$(abspath $(GGUF))|' docs/Modelfile.qwen4b.template > docs/Modelfile.qwen4b
	ollama create qwen3.5-4b -f docs/Modelfile.qwen4b

lint:
	uv run ruff check
	uv run ruff format --check

test:
	uv run pytest --cov=src/rag --cov-fail-under=80
