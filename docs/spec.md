# agent.yaml spec (version 1)

Schema: [`schemas/agent.schema.json`](../schemas/agent.schema.json), generated from the
pydantic models in `src/agent_forge/spec/models.py`. Unknown fields are errors.

| Field | Type | Default | Notes |
|---|---|---|---|
| `version` | `1` | required | |
| `name` | string | required | `^[a-z0-9][a-z0-9-]{0,62}$` |
| `description` | string | | |
| `model.provider` | `anthropic` \| `gemini-vertex` \| `deepseek-vertex` \| `ollama` \| `fake` | required | |
| `model.id` | string | required | provider's model id |
| `model.max_tokens` | int 1..128000 | 1024 | |
| `model.cache.system` | `5m` \| `1h` | | only providers with caching |
| `model.vertex` | bool | false | `anthropic` only: Claude through Vertex AI |
| `prompt.system` | string | required | text, or a file path starting with `./` or `../` |
| `tools[].mcp` | `{command, args, env}` or `{url}` | `[]` | MCP servers (stdio or streamable HTTP) |
| `memory.type` | `none` \| `window` \| `summary` | `window` | |
| `memory.max_turns` | int | 10 | user/assistant pairs kept verbatim |
| `guardrails.max_steps` | int 1..100 | 8 | model calls per run |
| `guardrails.max_usd_per_run` | number | | needs a price in `prices.yaml` |
| `guardrails.allow_hosts` | list | `[]` | empty = any non-blocked host |
| `guardrails.require_approval` | list | `[]` | tool names |
| `guardrails.tool_output_max_chars` | int | 20000 | longer tool output is truncated |
| `guardrails.max_output_chars` | int | | reported as a violation |
| `guardrails.deny_patterns` | list of regex | `[]` | reported as a violation |
| `evals.cases` | path | | see [evals.md](evals.md) |
| `evals.judge` | `{provider, id}` | | LLM judge |
| `evals.gate` | `{pass_rate, max_usd}` | `{1.0}` | `forge eval` exit code |

## Validation layers

1. Structure: the JSON Schema (editors, the portfolio site) and pydantic.
2. Semantics, only in `forge validate`: provider capabilities (tools, caching),
   `vertex` with a non-anthropic provider, regexes compile, and the data policy
   (`api.deepseek.com` is blocked in `allow_hosts` and MCP URLs).

## Switching provider

`forge run agent.yaml --provider ollama --model deepseek-r1:8b` re-validates the spec for
the new provider. Provider-specific settings (`cache`) are dropped when switching.
