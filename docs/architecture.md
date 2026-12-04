# Architecture

## Components

```mermaid
flowchart LR
  subgraph Inputs
    Y[agent.yaml]
    EV[eval cases]
  end
  subgraph Core
    L[spec loader + JSON Schema]
    RT[runtime loop]
    GR[guardrails]
    MEM[memory]
    TL[tool registry]
  end
  subgraph Providers
    AD{adapters}
    C[Claude API / Vertex]
    G[Gemini on Vertex]
    DV[DeepSeek Vertex MaaS]
    DO[Ollama local]
    F[fake]
  end
  subgraph Tools
    MC[MCP client] --> MS[(MCP servers)]
  end
  subgraph Outputs
    OBS[traces + OTel spans]
    CL[(cost ledger)]
    REP[eval report]
    EXP[demo export]
  end
  CLI[forge CLI] --> RT
  SRV[forge serve] --> RT
  Y --> L --> RT
  EV --> E[evals runner] --> RT
  RT --> AD --> C & G & DV & DO & F
  RT --> TL --> MC
  RT --> GR
  RT --> MEM
  RT --> OBS
  RT --> CL
  E --> REP
  OBS --> EXP
```

## One run

```mermaid
sequenceDiagram
  participant U as User / CLI
  participant R as Runtime
  participant A as Adapter
  participant T as MCP tool
  participant L as Ledger
  U->>R: run(agent, input)
  R->>R: check hosts, price for USD cap, memory window
  loop until answer or cap
    R->>A: complete(request with tools)
    A-->>R: message, usage, stop_reason
    R->>L: record usage + USD (price source, date)
    alt stop_reason = tool_use
      R->>R: approval if required
      R->>T: call(arguments)
      T-->>R: output (untrusted, truncated)
    end
  end
  R-->>U: output, usage, cost, violations, trace
```

## Modules

| Path | Responsibility |
|---|---|
| `src/agent_forge/spec/` | Pydantic models, capabilities, loader, JSON Schema |
| `src/agent_forge/types.py` | Neutral messages, tool calls, usage, request/response |
| `src/agent_forge/adapters/` | One adapter per provider; `fake` for tests |
| `src/agent_forge/runtime/` | The loop: tools, caps, approval, pause/resume |
| `src/agent_forge/tools.py` | Tool protocol, registry, local function tools |
| `src/agent_forge/mcp/` | MCP client (stdio, streamable HTTP) on the official SDK |
| `src/agent_forge/memory/` | Window, summary of older turns, SQLite sessions |
| `src/agent_forge/guardrails/` | Host policy, budget errors, output checks |
| `src/agent_forge/cost/` | `prices.yaml` (price, source, date), SQLite ledger |
| `src/agent_forge/obs/` | Demo-contract traces, OpenTelemetry spans |
| `src/agent_forge/evals/` | Cases, checks, LLM judge, calibration, gate, reports |
| `src/agent_forge/server/` | FastAPI: run, SSE chat, health; token auth |
| `src/agent_forge/demo/` | Demo export and Ollama recording |
| `src/agent_forge/templates/` | `forge new` templates |

## Decisions

- [ADR 0001](adr/0001-own-small-loop.md): own small loop, no graph engine.
- [ADR 0002](adr/0002-isolated-adapters.md): isolated adapters over neutral types.
- [ADR 0003](adr/0003-spec-yaml-json-schema.md): declarative spec with generated schema.
- [ADR 0004](adr/0004-data-policy-in-code.md): data policy enforced in code.
