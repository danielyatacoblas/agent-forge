# Adapters

One `agent.yaml`, five providers. `build_adapter(spec.model)` picks the adapter; SDKs load only for the chosen one. Credentials and endpoints come from the environment, never from the spec. Clients are created on the first call, so building an adapter never asks for credentials.

| Provider | Install | Auth and environment | Tools | Caching | Thinking | Endpoint host |
|---|---|---|---|---|---|---|
| `anthropic` | base | `ANTHROPIC_API_KEY` or `ant auth login`; optional `ANTHROPIC_BASE_URL` | yes | yes | yes | `api.anthropic.com` |
| `anthropic` + `vertex: true` | `uv sync --extra vertex` | ADC (`gcloud auth application-default login`); `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `global`); optional `ANTHROPIC_VERTEX_BASE_URL` | yes | yes | yes | `aiplatform.googleapis.com` (global), `{region}-aiplatform.googleapis.com`, `aiplatform.{us,eu}.rep.googleapis.com` |
| `gemini-vertex` | `uv sync --extra gemini` | ADC; `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `global`); optional `GOOGLE_VERTEX_BASE_URL` | yes | implicit only | yes | same rule as above |
| `deepseek-vertex` | `uv sync --extra vertex` | ADC; `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `global`); optional `DEEPSEEK_VERTEX_BASE_URL` (never `api.deepseek.com`) | no (pending spike) | no | reasoning read if returned | `aiplatform.googleapis.com` (global), `{region}-aiplatform.googleapis.com` |
| `ollama` | base | none; `OLLAMA_HOST` (default `http://localhost:11434`) | yes | no | yes | host of `OLLAMA_HOST` |
| `fake` | base | none | yes | yes | no | none (offline) |

Notes:

- **Usage.** `input_tokens` is always the uncached part of the prompt. Gemini and DeepSeek report cached tokens inside the prompt count; the adapters subtract them and put them in `cache_read_tokens`. Gemini thought tokens count as output.
- **Gemini caching.** `cache.system` is not mapped to an explicit cache. Vertex caches repeated prefixes implicitly and reports hits, which show up as `cache_read_tokens`.
- **Replay.** Claude and Gemini keep the provider's raw content blocks (thinking blocks, thought signatures) in `Message.raw` and send them back unchanged on the next turn of the same provider.
- **Reasoning.** Text the model marks as reasoning goes to `response.metadata["thinking"]`, never to the answer text (Gemini thought parts, Ollama `thinking` field or `<think>` tags, DeepSeek `reasoning_content`).
- **Ollama timing.** `metadata["ttft_ms"]` is time to first streamed token; `metadata["total_ms"]` is the full call.
- DeepSeek details and what is still unverified: [spike-deepseek.md](spike-deepseek.md).
