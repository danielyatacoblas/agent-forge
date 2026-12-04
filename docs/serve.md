# forge serve: HTTP contract

`forge serve` exposes the agents of a directory over HTTP. It needs the `serve` extra
(`uv sync --extra serve`). The app is `agent_forge.server.create_app`; agents come from
`load_agents_dir(path)` (every `*.yaml` / `*.yml` directly in the folder, id = spec
`name`, duplicate names are an error).

## Auth

Every `/v1/*` request needs `Authorization: Bearer <token>`. The token is compared in
constant time (`hmac.compare_digest`).

- `forge serve` reads the token from the `FORGE_API_TOKEN` environment variable and
  refuses to start without it. Never put the token in a file in the repo or in an
  agent spec.
- The token must have at least 16 characters.
- `create_app(token=None)` raises unless the caller passes `allow_no_auth=True`. Use
  that only when the server binds to localhost.
- No header or a non-Bearer header: `401` (with `WWW-Authenticate: Bearer`). Wrong
  token: `403`.

`/healthz` needs no token. Interactive docs and `/openapi.json` are disabled.

## Endpoints

| Method | Path | Auth | Returns |
|---|---|---|---|
| GET | `/healthz` | no | `{"status": "ok"}` |
| GET | `/v1/agents` | yes | `{"agents": [{"id", "provider", "model", "description", "tools"}]}` |
| POST | `/v1/agents/{id}/run` | yes | one JSON result (below) |
| POST | `/v1/agents/{id}/chat` | yes | `text/event-stream` (below) |

Request body for `run` and `chat`:

```json
{"input": "¿abren el domingo?", "session": "cliente-42"}
```

- `input`: required, 1 to 100 000 characters.
- `session`: optional, `^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`. The server loads that
  session's history before the run and appends the new turn after it. Sessions are
  stored per agent (`<agent id>:<session>`), so two agents never share history. Runs on
  the same session are serialized. Needs a server started with a session store;
  otherwise `400 sessions_disabled`.
- Unknown fields are rejected (`422`).

### Run result

```json
{
  "run_id": "9f1c…",
  "agent": "basic",
  "session": "cliente-42",
  "output": "Sí, de 9 a 13 h.",
  "stop_reason": "end_turn",
  "steps": 1,
  "usage": {"input_tokens": 812, "output_tokens": 24,
            "cache_write_tokens": 0, "cache_read_tokens": 0},
  "cost_usd": 0.000932,
  "violations": [],
  "trace": {"id": "9f1c…", "title": "basic", "source": "live:anthropic:claude-haiku-5-5",
            "input": "…", "steps": [], "output": "…", "metrics": {}}
}
```

`trace` is `TraceRecorder.to_trace` (`agent_forge.obs.trace`). Its `source` is honest:
`synthetic` for the fake adapter, `ollama:<model>` for local runs, `live:<provider>:<model>`
for paid calls. `violations` lists output guardrail hits; the answer is still returned.

### Chat stream (SSE)

The run happens in a worker thread. Each step is sent as soon as it is recorded:

```
event: step
data: {"index": 0, "type": "llm", "provider": "fake", "model": "fake-1", ...}

event: step
data: {"index": 1, "type": "tool_call", "content": "stock", ...}

event: done
data: {<same object as the run result>}
```

- `step`: one per trace step (`llm`, `tool_call`, `tool_result`), with its `index`.
- `done`: the full run result. Last event.
- `error`: `{"error": code, "status": http_status, "detail": message}`. Last event.

Errors found before the run starts (auth, unknown agent, bad body, tools unavailable,
sessions disabled) are normal HTTP errors, not events. Once the stream has started the
status is `200` and a failure arrives as an `error` event. If the client disconnects,
the run still finishes (and is still saved to its session).

## Tools and approval

If an agent declares `tools`, the server opens them for each run through the
`tools_factory(agent)` context manager (the CLI wires `agent_forge.mcp.open_tools`).
Without a factory, such an agent answers `501 tools_unavailable`.

There is no human behind an HTTP request, so every tool listed in
`guardrails.require_approval` is denied: it does not run, and the model gets an error
result saying a human did not approve it. The trace shows `"approved": false`.

## Errors

Error body: `{"error": "<code>", "status": <http status>, "detail": "<message>"}`.
Body validation errors (`422`) keep FastAPI's shape: `{"detail": [...]}`.

| Status | `error` | When |
|---|---|---|
| 400 | `spec_error` | `SpecError` during the run |
| 400 | `policy_error` | `PolicyError`: a host not allowed by `guardrails.allow_hosts` or blocked by data policy |
| 400 | `sessions_disabled` | `session` sent to a server without a session store |
| 401 | `unauthorized` | missing or non-Bearer `Authorization` header |
| 402 | `budget_exceeded` | `BudgetExceeded`: the run passed `guardrails.max_usd_per_run` |
| 403 | `forbidden` | wrong token |
| 404 | `agent_not_found` | unknown agent id |
| 409 | `run_error` | other `RunError`, e.g. `max_steps` reached without an answer |
| 422 | (FastAPI) | invalid body |
| 501 | `tools_unavailable` | agent declares tools, server has no tools factory |
| 501 | `provider_unavailable` | unknown provider or its extra is not installed |
| 502 | `provider_error` | `ProviderError` from the model provider |
| 500 | `forge_error` / `internal_error` | anything else (internal details are not returned) |

Why `402` for the budget: the request is valid, but running it would spend more than the
agent may spend per run. Retrying the same request will not help; raise the cap or
shorten the input. A run that trips the budget has already spent up to that point.

## Examples

```bash
export FORGE_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
forge serve examples/ --host 127.0.0.1 --port 8000

curl -s localhost:8000/healthz

curl -s -H "Authorization: Bearer $FORGE_API_TOKEN" localhost:8000/v1/agents

curl -s -H "Authorization: Bearer $FORGE_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"input": "¿abren el domingo?", "session": "demo-1"}' \
  localhost:8000/v1/agents/basic/run

curl -N -H "Authorization: Bearer $FORGE_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"input": "¿abren el domingo?"}' \
  localhost:8000/v1/agents/basic/chat
```

The flags of `forge serve` are defined by the CLI; the lines above show the intended use.
