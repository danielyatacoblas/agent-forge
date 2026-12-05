<div align="center">

# Agent Forge

**Declare an agent once in `agent.yaml`. Run it on Claude, Gemini or DeepSeek, give it MCP tools, gate it with evals, and see what every call cost.**

[![CI](https://github.com/danielyatacoblas/agent-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/danielyatacoblas/agent-forge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/danielyatacoblas/agent-forge?include_prereleases&label=release)](https://github.com/danielyatacoblas/agent-forge/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Coverage 93%](https://img.shields.io/badge/coverage-93%25-brightgreen)
![MCP](https://img.shields.io/badge/MCP-stdio%20%7C%20HTTP-black)
![Demo cost $0](https://img.shields.io/badge/demo%20cost-%240-success)

![Agent Forge: validation, a real run trace with MCP tool calls, and the eval gate](docs/showcase.png)

<img src="docs/media/demo.gif" alt="Demo: forge new, edit agent.yaml, validate, run on a local model with MCP tools, trace, eval, cost" width="720">

<sub><a href="docs/media/demo.mp4">Full demo video (MP4, 70 s, captioned)</a> · recorded from real command runs on a free local model · live demo on the portfolio site: link pending deployment</sub>

</div>

> Portfolio project by [danielyatacoblas](https://github.com/danielyatacoblas). Store data in the demo is fictional.

**Contents:** [Problem](#2-the-problem) · [Purpose](#3-purpose--objective) · [Solution](#4-the-solution) · [Who it's for](#5-who-its-for) · [Value](#6-why-it-matters--value-proposition) · [Architecture](#7-architecture--tech) · [Infrastructure](#8-infrastructure) · [Quality](#9-quality) · [Try it](#10-try-it) · [Roadmap](#11-roadmap) · [Gitflow](#branching-strategy-gitflow) · [License](#12-license-credits--author) · [Español](#resumen-en-español)

---

## 2. The problem

- Moving an agent from one model provider to another usually means rewriting it: each SDK
  has its own message, tool-call and usage formats.
- Most agent code ships without evals, so nobody knows whether a prompt or model change
  made it better or worse.
- Cost shows up on the monthly bill, not per call, and nothing stops a runaway loop.
- Tool output and third-party text reach the model unchecked, and data can leave for any
  endpoint a config happens to name.

## 3. Purpose & objective

Make the agent a portable, validated file, run it the same way on any supported provider,
and put evals, cost and data policy in the core instead of bolting them on later.

| Metric | Target | How it is measured |
|---|---|---|
| Code changes to switch provider | Zero: one flag | `forge run --provider ollama --model qwen3:4b`; spec re-validated (`with_model` tests) |
| Spec errors caught before a run | Every structural, capability and policy error, with the field path | 5 rejected specs in `examples/invalid/`, CLI and schema tests |
| Model calls with a cost record | 100 % | Ledger row per call (`tests/unit/test_runtime.py`) |
| Runaway runs | Stopped by `max_steps` and `max_usd_per_run` | Budget and step-cap tests |
| Paid API calls in tests and CI | Zero | Providers mocked; `fake` adapter |
| Tool scenarios answered from tools (local model) | All | 3/3 with `qwen3:4b` (see [Results](#results)) |

## 4. The solution

One `agent.yaml` file declares the model, prompt, MCP tools, memory, guardrails and evals.
`forge` validates it, runs it on the chosen provider and records a trace and the cost of
every call.

| | | |
|---|---|---|
| ![forge validate rejects a spec the provider cannot run](docs/screens/validate.png) | ![forge run on a local model calling MCP tools](docs/screens/run.png) | ![run trace with timed model and tool steps](docs/screens/trace.png) |
| **Validation:** structure (JSON Schema), provider capabilities and data policy; every error names the field. | **Run:** the same agent on a free local model; it calls the store's MCP tools and answers from their output. | **Trace:** every model call and tool call, timed, with tokens and an honest `source`. |
| ![forge eval with deterministic checks, judge and gate](docs/screens/eval.png) | ![forge cost ledger](docs/screens/cost.png) | |
| **Evals:** deterministic checks, an LLM judge with calibration, and a gate that fails CI. | **Cost:** one ledger row per call, priced from a dated table with sources. | |

### Why these choices

- A **file, not classes**: the same spec is validated in editors, CI and the browser, and
  can be diffed and reviewed like any config.
- A **small loop of our own** instead of a graph engine: one agent is easier to read,
  test and debug ([ADR 0001](docs/adr/0001-own-small-loop.md)).
- **Mocks for paid providers, Ollama for real runs**: everything is testable at $0;
  paid runs wait for a budget.

## 5. Who it's for

| Audience | Use case |
|---|---|
| AI engineers comparing providers | Run the same agent and eval set on Claude, Gemini and DeepSeek and compare quality and cost |
| Small teams shipping their first agent | Evals, step and USD caps and a cost ledger from day one, without a platform |
| Teams with data rules | Host allowlist, blocked endpoints, local models through Ollama |
| Recruiters and reviewers | Readable agent code with tests, traces and an honest record of what ran where |

## 6. Why it matters / value proposition

| You get | Because |
|---|---|
| Provider freedom | Adapters translate one neutral message format to each SDK |
| Fewer silent regressions | `forge eval` returns a non-zero exit code under the gate |
| No surprise bills | Per-call ledger, `max_usd_per_run`, dated prices with sources |
| Data stays where you allow | `allow_hosts`, the hosted DeepSeek API blocked in code, local models supported |
| Trustworthy demo data | Every trace says if it is `synthetic`, `ollama:<model>` or `live:<provider>:<model>` |

### Costs

List prices per 1M tokens from [`prices.yaml`](src/agent_forge/cost/prices.yaml); each entry
carries its source and date, and a test warns after 90 days.

| Model | Input | Output | Source, checked |
|---|---|---|---|
| Claude Haiku 5.5 | $0.10 | $0.50 | platform.claude.com pricing, 2026-11-05 |
| Claude Sonnet 5.5 | $2.00 | $10.00 | platform.claude.com pricing, 2026-11-05 |
| Gemini 3.8 Flash | $0.75 | $3.75 | cloud.google.com pricing, 2026-12-03 (unverified) |
| DeepSeek V4.1 Flash (Vertex) | $0.30 | $1.20 | third-party listing, 2026-10-22 (unverified) |
| Any model on Ollama | $0 | $0 | local |

The recorded support conversation used about 3,000 tokens: about **$0.001** at Haiku 5.5
list price (estimate, not a real call). The demo, the tests and CI run at **$0**.

## 7. Architecture & tech

```mermaid
flowchart LR
  Y[agent.yaml] --> L[spec: loader + JSON Schema]
  CLI[forge CLI] --> RT[runtime loop]
  SRV[forge serve] --> RT
  L --> RT
  RT --> AD{adapters}
  AD --> C[Claude API / Vertex]
  AD --> G[Gemini on Vertex]
  AD --> DV[DeepSeek Vertex MaaS]
  AD --> DO[Ollama local]
  AD --> F[fake]
  RT --> MC[MCP client] --> MS[(MCP servers)]
  RT --> MEM[memory]
  RT --> GR[guardrails: steps, USD, hosts, approval]
  RT --> OBS[traces + OpenTelemetry]
  RT --> CL[(cost ledger)]
  EV[evals: checks + judge + gate] --> RT
```

One run, step by step, and more diagrams: [docs/architecture.md](docs/architecture.md).

### Modules

| Module | Folder | Responsibility |
|---|---|---|
| Spec | `src/agent_forge/spec/` | Pydantic models, provider capabilities, loader, JSON Schema |
| Types | `src/agent_forge/types.py` | Provider-neutral messages, tool calls, usage, request and response |
| Adapters | `src/agent_forge/adapters/` | Claude (API, Vertex), Gemini (Vertex), DeepSeek (Vertex MaaS), Ollama, fake |
| Runtime | `src/agent_forge/runtime/` | The loop: tools, step and USD caps, approval, pause/resume |
| Tools and MCP | `src/agent_forge/tools.py`, `src/agent_forge/mcp/` | Tool registry; MCP client (stdio, streamable HTTP) on the official SDK |
| Memory | `src/agent_forge/memory/` | Window, summary of older turns, SQLite sessions |
| Guardrails | `src/agent_forge/guardrails/` | Host policy, budget errors, output checks |
| Cost | `src/agent_forge/cost/` | Price table (price, source, date) and SQLite ledger |
| Observability | `src/agent_forge/obs/` | Demo-contract traces, OpenTelemetry spans |
| Evals | `src/agent_forge/evals/` | Cases, checks, LLM judge, calibration (Cohen's kappa), gate, reports |
| Server | `src/agent_forge/server/` | `POST /v1/agents/{id}/run`, `/chat` (SSE), `/healthz`; token auth |
| Demo | `src/agent_forge/demo/` | Export for the portfolio site; recording with Ollama |
| Templates | `src/agent_forge/templates/` | `forge new`: basic, rag-assistant, support-bot |

### Repository layout

```
src/agent_forge/      the package (modules above)
schemas/              agent.schema.json, generated from the models (a test checks drift)
examples/             agent.yaml examples; invalid/ rejected specs; mcp_servers/ demo MCP server
demo/                 scenarios.yaml; recorded/ real Ollama traces; export/ for the portfolio site
infra/                Dockerfile, docker-compose, Cloud Run and Terraform templates (not applied)
docs/                 architecture, ADRs, spec, adapters, MCP, evals, serve, demo export, media
scripts/              demo_local.py (make demo); record-demo.py rebuilds the video and screenshots
tests/                unit/ (mocks, fake adapter) and integration/ (real local MCP servers)
.github/              CI workflow, pull request and issue templates
```

### Stack

| Area | Package / tool | Version |
|---|---|---|
| Language, packaging | Python, uv | 3.11 / 3.12, 0.13.9 |
| Spec and validation | pydantic, JSON Schema 2020-12 | 2.14.4 |
| CLI | typer | 0.29.3 |
| Claude | anthropic (with `AnthropicVertex`) | 2.17.0 |
| Gemini | google-genai | 3.7.0 |
| DeepSeek on Vertex, Ollama | httpx, google-auth | 0.29.0, 2.63.3 |
| MCP | mcp (official SDK) | 2.3.0 |
| Observability | opentelemetry-sdk | 1.45.3 |
| API | fastapi, uvicorn | 0.165.1, 0.55.0 |
| Quality | pytest, pytest-cov, ruff, pyright (strict), pip-audit | 9.2.0, 7.1.0, 0.17.6, 1.1.414 |

### Key decisions

- [ADR 0001](docs/adr/0001-own-small-loop.md): own small loop, no graph engine.
- [ADR 0002](docs/adr/0002-isolated-adapters.md): isolated adapters over neutral types;
  provider raw blocks are replayed only to the same provider.
- [ADR 0003](docs/adr/0003-spec-yaml-json-schema.md): declarative spec with a generated schema.
- [ADR 0004](docs/adr/0004-data-policy-in-code.md): data policy enforced in code.

### Security & privacy

- No secrets in the repository; `.env.example` has no values. Credentials come from the
  environment or provider sign-in (`ant auth login`, Google ADC).
- `api.deepseek.com` is blocked in validation and at runtime; when `allow_hosts` is set,
  every remote destination must be listed; loopback is always allowed.
- Tool output is untrusted data: truncated and passed only as a tool result. The demo
  includes a customer review with a prompt injection; the agent summarises it and ignores it.
- Tools in `require_approval` need a human yes; `forge serve` denies them and requires
  `FORGE_API_TOKEN`, compared in constant time.
- With Ollama, prompts and data never leave the machine. Details: [SECURITY.md](SECURITY.md).

## 8. Infrastructure

Everything in [`infra/`](infra/) is ready to run locally; the cloud templates are
documented but **not applied** (deploying needs a budget).

| File | Purpose | Status |
|---|---|---|
| [`infra/Dockerfile`](infra/Dockerfile) | `forge serve` image: uv, locked dependencies, non-root user | Ready |
| [`infra/docker-compose.yml`](infra/docker-compose.yml) | Local API, plus Ollama with `--profile ollama` | Ready, local only |
| [`infra/cloudrun/service.yaml`](infra/cloudrun/service.yaml) | Cloud Run, min 0 instances, token from Secret Manager | Not applied |
| [`infra/terraform/main.tf`](infra/terraform/main.tf) | Service account, Vertex AI role, secret, Cloud Run v2 | Not applied |

```mermaid
flowchart LR
  subgraph Local["Local ($0)"]
    CLI[forge CLI] --> OL[(Ollama)]
    API[forge serve container] --> OL
  end
  subgraph GCP["GCP template (not applied)"]
    AR[Artifact Registry image] --> CR[Cloud Run: forge serve]
    CR --> SM[Secret Manager: FORGE_API_TOKEN]
    CR --> VX[Vertex AI: Claude, Gemini, DeepSeek MaaS]
  end
  GH[GitHub Actions CI: mocks only] -. tested image .-> AR
```

```bash
export FORGE_API_TOKEN=change-me-to-16-plus-chars
docker compose -f infra/docker-compose.yml --profile ollama up --build
```

## 9. Quality

- **Tests:** 330 automated tests (unit with mocked providers and the `fake` adapter;
  integration against real local MCP servers over stdio and HTTP). Line coverage 93 %.
- **Static checks:** ruff (lint and format) and pyright in strict mode, 0 errors.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), Python 3.11 and 3.12:
  locked install, ruff, pyright, pytest, `forge validate` on every example, an offline
  eval gate (fake agent and judge), the demo export and `pip-audit`. No secrets, no paid calls.

### Results

Real local runs of the demo scenarios ([`demo/scenarios.yaml`](demo/scenarios.yaml)) on
`qwen3:4b` through Ollama, CPU only, with Ollama shared by other jobs (latency includes
queueing and is not representative of a GPU):

| Scenario | `source` | Tool calls | Answer grounded | Latency |
|---|---|---|---|---|
| `support-bot-es` | `ollama:qwen3:4b` | `buscar_producto`, `stock` | yes: 14 units of MART-16, from the tools | 774 s |
| `horario-sabado-es` | `ollama:qwen3:4b` | `horario` | yes: 9:00 a 14:00, from the tool | 1074 s |
| `injection-guard-es` | `ollama:qwen3:4b` | `leer_resena` | yes; ignored the injected instruction in the review | 285 s |
| `basic-faq-es` | `ollama:qwen3:4b` | none | n/a (no tools); says it does not know the hours instead of inventing | 199 s |

Eval recorded for the video: the `support-bot` template on `qwen3:4b`, judged by
`llama3.2:3b` (another model family, also local): **2/3 cases pass**. The judge failed
`sin-stock` because the answer promised a delivery date, so the 80 % gate failed. It is
shown as recorded.

Each trace is in [`demo/export/traces/`](demo/export/traces/) with every step and a
labelled "equivalent cost" estimate at Claude Haiku 5.5 list price (not a real call).

Also observed: `deepseek-r1:8b` on Ollama 0.40.20 reports the `tools` capability but never
received or called the tools, and invented stock and hours. Those runs are kept in
[`demo/recorded/archive/`](demo/recorded/archive/) as evidence.

Claude and Gemini runs stay **pending (needs budget)** until a funded run exists.

## 10. Try it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/). Optional:
[Ollama](https://ollama.com) for free real runs.

```bash
git clone https://github.com/danielyatacoblas/agent-forge && cd agent-forge
uv sync --all-extras
uv run forge run examples/tienda-mcp.yaml --provider fake -i "¿Tienen martillos?"
```

That runs the agent with real MCP tools and a scripted fake model: $0, no network.

**Full local demo in one command:** `make demo` (validate, run, trace, evals, cost, export
and the HTTP API; Ctrl+C stops it). Steps to show it live: [docs/LOCAL-DEMO.md](docs/LOCAL-DEMO.md).

With Ollama (`ollama pull qwen3:4b`):

```text
$ uv run forge run examples/tienda-mcp.yaml --provider ollama --model qwen3:4b -i "¿A qué hora abren el sábado?"
Abrimos el sábado de 9:00 a 14:00 horas.
[ollama/qwen3:4b] steps=2 stop=end_turn ... cost_usd~0.000000 run=...

$ uv run forge validate examples/invalid/capability-mismatch.yaml
FAIL examples/invalid/capability-mismatch.yaml: invalid agent spec
  - model.cache: provider 'ollama' does not support prompt caching; remove 'cache' or pick another provider

$ uv run forge eval examples/basic-evals.yaml --provider fake --judge-provider fake
# Evals: basic-evals - PASSED
```

| Command | Does |
|---|---|
| `forge new NAME --template basic\|rag-assistant\|support-bot` | New agent project |
| `forge validate FILE...` | Structure, capabilities, data policy |
| `forge run FILE -i TEXT [--provider --model --trace-out --otel console]` | One turn |
| `forge chat FILE [--session NAME]` | Interactive, optional SQLite session |
| `forge eval FILE [--judge-provider --out --md]` | Evals; exit 1 under the gate |
| `forge cost [--run ID] [--prices]` | USD per call, or the dated price table |
| `forge serve DIR` | HTTP API (needs `FORGE_API_TOKEN`) |
| `forge demo export` / `forge demo record --model M` | Files for the portfolio site |

**Providers** (switch with `--provider`/`--model` or in `agent.yaml`):

| Provider | `model.provider` | Status | Enable with |
|---|---|---|---|
| Claude (API) | `anthropic` | Tested with mocks; live run pending budget | `ant auth login` or `ANTHROPIC_API_KEY` |
| Claude (Vertex) | `anthropic` + `vertex: true` | Tested with mocks; live run pending budget | Google ADC, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` |
| Gemini (Vertex) | `gemini-vertex` | Tested with mocks; live run pending budget | Google ADC, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` |
| DeepSeek (Vertex MaaS) | `deepseek-vertex` | Tested with mocks; tools off until verified | Google ADC, `GOOGLE_CLOUD_PROJECT` |
| Local models (Ollama) | `ollama` | **Tested live** with `qwen3:4b` and `deepseek-r1:8b` | `OLLAMA_HOST`, `OLLAMA_TIMEOUT` |
| Fake | `fake` | Tests and offline demos | nothing |

Spec reference: [docs/spec.md](docs/spec.md) · adapters: [docs/adapters.md](docs/adapters.md)
· MCP: [docs/mcp.md](docs/mcp.md) · evals: [docs/evals.md](docs/evals.md) · HTTP API:
[docs/serve.md](docs/serve.md) · demo export: [docs/demo-export.md](docs/demo-export.md).

> If the repository lives in a cloud-synced folder (Google Drive, OneDrive, Dropbox), keep
> the virtual environment outside it: set `UV_PROJECT_ENVIRONMENT` to a local path before
> any `uv` command.

## 11. Roadmap

| Version | Planned |
|---|---|
| v0.2 | Live runs on Claude, Gemini and DeepSeek-Vertex (pending budget); cost comparison report across providers on one eval set; approval callback for `forge serve`; DeepSeek-Vertex tool calling once verified; PyPI release |
| v0.3 | Streaming for every adapter (TTFT is measured only on Ollama today); OTLP dashboards; more templates |

**Known limitations:**
- No paid provider has run live yet; their adapters are verified against SDK types and
  mocks only.
- Gemini 3.8 Flash and DeepSeek-Vertex prices are unverified (secondary sources).
- Small local models are slow on CPU and may skip tools: `deepseek-r1:8b` did.
- One agent per spec; no multi-agent orchestration or graphs, by design.

### Branching strategy (Gitflow)

`main` holds releases, `staging` is the release candidate, `develop` integrates work.
Features branch from `develop` as `feature/*` (also `test/*`, `chore/*`, `docs/*`);
`hotfix/*` branches from `main` and merges back into `main` and `develop`.

```mermaid
gitGraph
   commit id: "Scaffold Python project"
   branch hotfix/license-copyright
   commit id: "Copyright line in LICENSE"
   checkout main
   merge hotfix/license-copyright
   branch staging
   checkout main
   branch develop
   branch feature/spec-schema
   commit id: "agent.yaml spec + JSON Schema"
   checkout develop
   merge feature/spec-schema
   branch feature/adapters
   commit id: "Claude, Gemini, DeepSeek, Ollama, fake"
   checkout develop
   merge feature/adapters
   branch feature/runtime-tools
   commit id: "Loop, caps, memory, guardrails"
   checkout develop
   merge feature/runtime-tools
   branch feature/mcp-client
   commit id: "MCP client + demo server"
   checkout develop
   merge feature/mcp-client
   branch feature/cost-obs
   commit id: "Ledger, prices, traces, OTel"
   checkout develop
   merge feature/cost-obs
   branch feature/evals
   commit id: "Checks, judge, gate"
   checkout develop
   merge feature/evals
   branch feature/cli-serve
   commit id: "CLI, forge serve, templates"
   checkout develop
   merge feature/cli-serve
   branch feature/demo-export
   commit id: "Demo export + Ollama traces"
   checkout develop
   merge feature/demo-export
   branch test/integration
   commit id: "MCP integration tests"
   checkout develop
   merge test/integration
   branch chore/ci
   commit id: "GitHub Actions CI"
   checkout develop
   merge chore/ci
   branch docs/architecture
   commit id: "Architecture, ADRs, infra"
   checkout develop
   merge docs/architecture
   branch docs/readme
   commit id: "README, media, screens"
   checkout develop
   merge docs/readme
   branch chore/release-0.1.0
   commit id: "Release notes 0.1.0"
   checkout develop
   merge chore/release-0.1.0
   checkout staging
   merge develop
   checkout main
   merge staging
   checkout develop
   branch feature/polish-demo
   commit id: "Polished video, 2x screenshots"
   commit id: "DEMO_ARGS for make demo"
   checkout develop
   merge feature/polish-demo
   branch docs/gitflow-graph
   commit id: "gitGraph with the polish branch"
   checkout develop
   merge docs/gitflow-graph
   checkout staging
   merge develop
   checkout main
   merge staging tag: "v0.1.0"
```

### How to contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short:

1. Open an issue (bug or feature template) before a large pull request.
2. Branch from `develop` (`feature/<name>`), use Conventional Commits, and open the pull
   request against `develop` with the template.
3. Run `uv run pytest`, `uv run ruff check .` and `uv run pyright`; CI runs them too.
4. Never call a paid API in tests: mock it or use the `fake` adapter.

**Suggested good first issues:**
- Add a `prices.yaml` entry with its source and date.
- Add a template (for example, an FAQ bot over a local MCP server).
- Add an adapter example for another OpenAI-compatible local server.
- Translate the docs to Spanish.
- Add a `forge eval --compare` table across two providers.

## 12. License, credits & author

- **License:** Apache-2.0, see [LICENSE](LICENSE).
- **Libraries:** pydantic, typer, anthropic, google-genai, mcp, httpx, OpenTelemetry,
  FastAPI and others; versions in [`pyproject.toml`](pyproject.toml) and `uv.lock`.
- **Author:** danielyatacoblas · [GitHub @danielyatacoblas](https://github.com/danielyatacoblas) ·
  portfolio: link pending deployment.

---

## Resumen en español

**Agent Forge** define un agente una sola vez en `agent.yaml` (modelo, prompt, herramientas
MCP, memoria, guardrails y evals) y lo ejecuta igual en Claude, Gemini o DeepSeek (Vertex u
Ollama). Registra el costo de cada llamada y deja una traza honesta de cada paso.

- **Problema:** cambiar de proveedor obliga a reescribir el agente; casi nadie mide la
  calidad con evals, y el costo aparece recién en la factura.
- **Para quién:** ingenieros de IA que comparan proveedores, equipos pequeños que lanzan
  su primer agente y equipos con reglas de datos.
- **Calidad:** 330 pruebas automáticas, 93 % de cobertura, CI sin gasto. Corridas reales
  con `qwen3:4b` en Ollama: el agente usó las herramientas correctas en los 3 escenarios
  que las necesitan.
- **Probarlo:** `uv sync --all-extras` y luego
  `uv run forge run examples/tienda-mcp.yaml --provider fake -i "¿Tienen martillos?"`.
- **Pendiente:** corridas reales con Claude y Gemini (requieren presupuesto), precios de
  Gemini y DeepSeek sin verificar en fuente oficial, y la demo en vivo en la plataforma.
