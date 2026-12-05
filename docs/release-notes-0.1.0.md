# Agent Forge 0.1.0

First release. One `agent.yaml`, any provider, cost visible per call.

## Highlights

- **Portable spec:** `agent.yaml` with a generated JSON Schema; `forge validate` checks
  structure, provider capabilities and the data policy.
- **Five adapters:** Claude (API and Vertex), Gemini on Vertex, DeepSeek on Vertex MaaS,
  Ollama, and `fake` for tests.
- **Agent loop with tools:** MCP client (stdio and streamable HTTP), `max_steps`,
  `max_usd_per_run`, human approval, memory (window, summary, SQLite sessions).
- **Evals as a command:** deterministic checks, LLM judge with calibration, gate with exit code.
- **Cost and traces:** per-call ledger, dated `prices.yaml` with sources, OpenTelemetry
  spans, traces with an honest `source`.
- **`forge serve`:** FastAPI with token auth and SSE.
- **Infrastructure templates:** Dockerfile and docker-compose (local), Cloud Run and
  Terraform (documented, not applied).

## Verified

- 330 tests, 93 % line coverage, ruff and pyright (strict) clean; CI uses mocks only.
- Real local runs on `qwen3:4b` (Ollama): the agent called the right MCP tools in all three
  tool scenarios and ignored a prompt injection in tool output.

## Not yet verified

- Live runs on Claude, Gemini and DeepSeek on Vertex (pending budget). Their adapters are
  tested against SDK types and mocks.
- Gemini 3.8 Flash and DeepSeek-Vertex prices come from secondary sources.

## Demo

`demo.mp4` (attached, 70 s): `forge new` → edit `agent.yaml` → `forge validate` →
`forge run` on a local model with MCP tools → trace → `forge eval` (qwen3:4b judged by
llama3.2:3b, recorded as is: 2/3) → `forge cost`. CPU-only laptop, no GPU.
