# Shortcuts. Every target runs at $0: no paid provider is called.
.PHONY: demo demo-fast test lint check export

# Extra flags for scripts/demo_local.py, e.g. make demo DEMO_ARGS=--once
DEMO_ARGS ?=

demo:        ## Full local demo (Ollama if available, else scripted model) + HTTP API; Ctrl+C stops it
	uv run python scripts/demo_local.py $(DEMO_ARGS)

demo-fast:   ## Same demo with the scripted fake model (no Ollama, instant)
	uv run python scripts/demo_local.py --fake $(DEMO_ARGS)

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check . && uv run pyright

check: lint test

export:
	uv run forge demo export
