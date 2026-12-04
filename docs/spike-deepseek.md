# Spike: DeepSeek on Vertex AI MaaS

Date: 2026-12-03. Method: public documentation only. No real API call was made (zero-spend rule), so nothing below has been tested against a live endpoint.

Data policy: the hosted DeepSeek API (`api.deepseek.com`) is never used. DeepSeek runs only on Vertex AI MaaS (`deepseek-vertex`) or on a local Ollama (`ollama`). The adapter refuses any base URL whose host is `api.deepseek.com`.

## How the adapter calls it

```
POST https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi/chat/completions
Authorization: Bearer <ADC access token, scope https://www.googleapis.com/auth/cloud-platform>
Content-Type: application/json

{"model": "deepseek-ai/deepseek-v4.1-flash-maas",
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
 "max_tokens": 1024, "stream": false}
```

- Client: plain `httpx`. Token: `google.auth.default(scopes=[cloud-platform])` then `refresh()`. No OpenAI SDK.
- Regional locations use `https://{LOCATION}-aiplatform.googleapis.com/...` with `locations/{LOCATION}`.
- Response read as an OpenAI chat completion: `choices[0].message.content`, `finish_reason`, `usage.prompt_tokens`, `usage.completion_tokens`, cached tokens from `usage.prompt_tokens_details.cached_tokens` (or DeepSeek's `prompt_cache_hit_tokens`), reasoning from `message.reasoning_content` when present.

## Verified (in the docs, 2026-12-03)

| Fact | Source |
|---|---|
| Model ids `deepseek-v4.1-flash-maas` and `deepseek-v4.1-flash-1017-maas` exist on Vertex MaaS | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/deepseek |
| Both models list only the `global` region | same page |
| Context window up to 1M tokens; text and image input | same page |
| OpenAI-compatible endpoint `https://aiplatform.googleapis.com/v1/projects/PROJECT_ID/locations/global/endpoints/openapi/chat/completions` | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/call-open-model-apis |
| Auth is a Google access token in a `Bearer` header (ADC in the Python samples) | same page |
| `"stream": true` returns server-sent events | same page |
| MaaS function calling uses the OpenAI `tools` format (`type: "function"`, `tool_choice: "auto"`) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/capabilities/function-calling |
| The function-calling page warns that DeepSeek models do worse at function calling when a system prompt is used | same page |

## Not verified

- **Model string in the body.** The docs show `publisher/model` for other models (for example `openai/gpt-oss-120b-maas`), and the DeepSeek model cards live under `publishers/deepseek-ai/`. The adapter sends `deepseek-ai/deepseek-v4.1-flash-maas`. Not verified for DeepSeek.
- **Tool calling on `deepseek-v4.1-flash-maas`.** The function-calling page does not name a specific DeepSeek model. Capability stays `tools=False`; the adapter refuses tools.
- **Reasoning field.** Whether the response carries `reasoning_content` (as the native DeepSeek API does) is not documented. The adapter reads it if present and puts it in `metadata["thinking"]`.
- **Cached-token field and prompt caching.** Not documented for DeepSeek MaaS. Capability stays `caching=False`.
- **Error body shape.** The adapter accepts `{"error": {...}}` and `[{"error": {...}}]` (the usual Vertex shapes). Not checked for this endpoint.
- **Regional endpoints for these models.** Only `global` is listed.
- **Pricing.** Not checked in this spike.

## Next step to close the spike

One paid call (needs Daniel's OK): a single chat request with `max_tokens` small, then one request with one tool. Record the raw response as a fixture under `tests/fixtures/deepseek/` and flip `tools` in `spec/capabilities.py` only if the tool call comes back in `choices[0].message.tool_calls`.
