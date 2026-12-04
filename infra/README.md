# Infrastructure

Everything here is a template. The demo runs locally at **$0**; nothing has been deployed.
Applying the cloud templates creates billable resources and needs explicit approval.

| File | Purpose | Status |
|---|---|---|
| `Dockerfile` | Image for `forge serve` (non-root, uv, locked deps) | Ready |
| `docker-compose.yml` | Local API, plus Ollama with `--profile ollama` | Ready, local only |
| `cloudrun/service.yaml` | Cloud Run service, min 0 instances, token from Secret Manager | Not applied |
| `terraform/main.tf` | Service account, Vertex AI role, secret, Cloud Run v2 | Not applied |

```mermaid
flowchart LR
  subgraph Local["Local ($0)"]
    CLI[forge CLI] --> OL[(Ollama)]
    API[forge serve container] --> OL
  end
  subgraph GCP["GCP template (not applied)"]
    CR[Cloud Run: forge serve] --> SM[Secret Manager: FORGE_API_TOKEN]
    CR --> VX[Vertex AI: Claude, Gemini, DeepSeek MaaS]
    AR[Artifact Registry image] --> CR
  end
  GH[GitHub Actions CI: mocks only] -. builds and tests .-> AR
```

## Run locally

```bash
export FORGE_API_TOKEN=change-me-to-16-plus-chars
docker compose -f infra/docker-compose.yml --profile ollama up --build
curl -s localhost:8000/healthz
```

With the `ollama` profile, pull a model inside the container once:
`docker compose -f infra/docker-compose.yml exec ollama ollama pull qwen3:4b`.

## Cloud cost notes

Cloud Run with `min-instances=0` bills only while serving; tokens on Vertex AI are billed
per call at list price (see `src/agent_forge/cost/prices.yaml`). Set a budget alert and a
low `guardrails.max_usd_per_run` before any deployment.
