# Demo export

`forge demo export` writes the files the portfolio site reads. It writes only inside
`demo/export/` (recreated on every run):

```
demo/export/
  manifest.json        project, version, generated_at, repo_url, items, pending_live_runs
  schema.json          JSON Schema of agent.yaml (same as schemas/agent.schema.json)
  agents/<id>.yaml     examples/*.yaml with file prompts inlined; examples/invalid/* as invalid-<id>
  traces/<id>.json     one trace per scenario in demo/scenarios.yaml
```

## Where traces come from

| `source` | Meaning | How it is made |
|---|---|---|
| `synthetic` | Model turns are scripted (fake adapter). Tool calls run for real against the demo MCP server. | `forge demo export`, when no recording exists |
| `ollama:<model>` | Real output of a local model. Cost 0; `metrics.equivalent_cost` shows a labelled estimate at Claude Haiku 5.5 list price. | `forge demo record --model deepseek-r1:8b` (needs Ollama), then export |
| `live:<provider>:<model>` | Real paid call. | Not produced yet: **pendiente: requiere gasto** |

Export refuses a trace whose `source` does not match the providers in its steps.

A recorded run cannot stand in for its scenario when it failed, gave an empty answer, or
(for a scenario that needs tools) never called a tool. Export then keeps the synthetic
trace as `<id>` and adds the real run as `<id>-ollama`, with `warnings` in the trace and
in its manifest item.

Models tried on 2026-12-04 (Ollama 0.40.20, CPU, Ollama shared with other jobs):

- `qwen3:4b`: called the right tools in every tool scenario and answered from their
  output; ignored the prompt injection in the review. Latency 3-18 min per scenario
  (queueing included). These are the exported traces.
- `deepseek-r1:8b`: reports the `tools` capability, but tools were not injected into its
  prompt (`prompt_eval_count` 41 with a tool defined) and it never returned `tool_calls`.
  It invented stock, hours and review text. Kept in `demo/recorded/archive/` as evidence,
  not exported.

`forge demo record --model M [--scenario ID ...]` re-records some or all scenarios.
`OLLAMA_TIMEOUT` (seconds, default 300) raises the wait for slow local inference.

## Trace format

Contract fields (`id`, `title`, `source`, `input`, `steps[]`, `output`, `metrics`).
Each step: `type` (`llm`, `tool_call`, `tool_result`, `judge`), `provider`, `model`,
`started_ms`, `duration_ms`, `tokens_in`, `tokens_out`, `cost_usd_estimated`,
`price_source` (`{url, checked, verified}` or null), `content`, `data`.

`metrics`: `latency_ms`, `ttft_ms` (null unless the adapter streams, e.g. Ollama),
`tokens_total`, `cost_usd_estimated`, and for local runs `equivalent_cost`
(`label: "estimate"`).

Extras beyond the shared contract: manifest items of kind `agent` carry `valid`;
the manifest carries `pending_live_runs`; a failed run carries `error`.

## Commands

```bash
uv run forge demo export                         # synthetic + any recordings
uv run forge demo record --model deepseek-r1:8b  # free, local Ollama
```
