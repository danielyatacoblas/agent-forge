# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: SemVer.

## [0.1.0] - 2026-12-04

### Added
- `agent.yaml` spec v1 with generated JSON Schema and `forge validate` (structure,
  provider capabilities, data policy).
- Adapters: Claude (first-party and Vertex), Gemini on Vertex, DeepSeek on Vertex MaaS,
  Ollama, and `fake` for tests. Paid adapters are tested with mocks only.
- Agent loop with tool calling, step and USD caps, human approval, memory (window,
  summary), output guardrails, host allowlist.
- MCP client (stdio and streamable HTTP) and a demo MCP server.
- Cost ledger (SQLite) and dated `prices.yaml` with sources.
- Evals: deterministic checks, LLM judge with calibration, gate with exit code.
- OpenTelemetry spans (console/OTLP) and demo-contract traces.
- CLI: `new`, `validate`, `run`, `chat`, `eval`, `serve`, `cost`, `schema`, `demo export|record`.
- `forge serve` (FastAPI): run and SSE chat endpoints with token auth.
- Real local traces recorded with `qwen3:4b` on Ollama; `forge demo record --scenario`;
  `OLLAMA_TIMEOUT`; export warnings for failed, empty or tool-less real runs.
- `make demo`: full local demo at $0 (docs/LOCAL-DEMO.md); `infra/` with Dockerfile,
  docker-compose and Cloud Run / Terraform templates (not applied).
- Demo video script (`scripts/record-demo.py`), architecture docs and ADRs, GitHub
  issue and PR templates.
