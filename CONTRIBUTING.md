# Contributing

> If the repository lives in a cloud-synced folder (Google Drive, OneDrive, Dropbox), keep
> the virtual environment outside it: set `UV_PROJECT_ENVIRONMENT` to a local path (for
> example `~/.venvs/agent-forge`) before any `uv` command, or `uv` recreates `.venv` here.

1. `uv sync --all-extras`
2. Make the change with tests. Tests never call paid APIs: mock the provider or use the
   `fake` adapter.
3. Before opening a PR:
   ```bash
   uv run ruff check . && uv run ruff format --check .
   uv run pyright
   uv run pytest
   ```
4. Changing the spec models? Regenerate the schema:
   `uv run forge schema --out schemas/agent.schema.json`.
5. Adding a price to `src/agent_forge/cost/prices.yaml`? Include `source` (URL) and
   `checked` (date), and `verified: false` unless it comes from the provider's own page.

Good first issues: a new `prices.yaml` entry, a template, an example adapter, docs in
other languages.
