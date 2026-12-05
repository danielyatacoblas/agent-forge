# Local demo ($0)

One command runs the whole demo on your machine. No paid provider is called.

```bash
make demo          # or: uv run python scripts/demo_local.py
```

It uses a local Ollama model when one is available (`DEMO_MODEL`, default `qwen3:4b`) and
the scripted `fake` model otherwise. `make demo-fast` (or `--fake`) skips Ollama and runs
in about 20 seconds.

## Before you start

1. `uv sync --all-extras` once.
2. Optional, for a real model: install [Ollama](https://ollama.com), then
   `ollama pull qwen3:4b`. On a CPU, the run step takes several minutes; with Ollama busy
   with other jobs it can take more than 10.
3. Free port: the API picks a free local port by itself (`--port N` to force one).

## What it shows, in order

| Step | Command it runs | What to point out live |
|---|---|---|
| 1. Validate | `forge validate examples/basic.yaml examples/tienda-mcp.yaml`, then a spec Ollama cannot run | Errors name the field: `model.cache: provider 'ollama' does not support prompt caching` |
| 2. Run | `forge run examples/tienda-mcp.yaml --provider <ollama or fake> -i "¿Tienen martillos? ¿Cuántos quedan?"` | With Ollama the model calls `buscar_producto` and `stock` on the local MCP server and answers 14 units at S/ 32.90 |
| 3. Trace | reads `.forge/demo/trace.json` | Each model and tool call, timed; `source` says `ollama:<model>` or `synthetic` |
| 4. Evals | `forge eval examples/basic-evals.yaml --provider fake --judge-provider fake` | Checks, judge, gate and calibration; the exit code fails CI under the gate |
| 5. Cost | `forge cost --ledger .forge/demo/ledger.sqlite` | One ledger row per model call, $0 locally |
| 6. Export | `forge demo export` | The files the portfolio site reads (`demo/export/`) |
| 7. API | `forge serve` on copies of the agents switched to the local model | `GET /v1/agents`, then a real `POST /v1/agents/tienda-mcp/run` |

After step 7 the API keeps running and prints a ready-to-paste `curl` with a one-time
token, for example:

```bash
curl -s -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"input": "Tienen martillos?"}' http://127.0.0.1:<port>/v1/agents/tienda-mcp/run
```

The API serves only local copies of the agents (provider switched to Ollama or fake), so
nobody can trigger a paid call through it. The token is random for each run.

## Stop it

Press **Ctrl+C** in the terminal running `make demo`: the API process is stopped and the
port is released. To run the steps without the API: `uv run python scripts/demo_local.py
--no-serve`; to serve a single request and exit: `--once` (with make: `make demo DEMO_ARGS=--once`).

## Docker alternative

`docker compose -f infra/docker-compose.yml --profile ollama up --build` runs the API and
Ollama in containers (see [infra/README.md](../infra/README.md)). It needs Docker Desktop
running and pulls the `python` and `ollama/ollama` images the first time.

## Files it writes

`.forge/demo/` (trace, ledger, agent copies; git-ignored) and `demo/export/` (regenerated).

## Tested

2026-12-04 on Windows 11, Python 3.12, Ollama 0.40.20:

- `make demo-fast`: every step passed; `GET /v1/agents` and `POST .../run` returned 200;
  the printed `curl` worked; stopping released the port.
- `make demo` with `qwen3:4b`: the run called `buscar_producto` and `stock` and answered
  14 units of MART-16; the API run answered the Saturday hours from the `horario` tool;
  a request without the token got 401; stopping released the port. The run step took
  about 14 minutes on a shared CPU.
