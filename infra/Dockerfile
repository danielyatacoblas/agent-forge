# Agent Forge API (`forge serve`) image. Build from the repository root:
#   docker build -f infra/Dockerfile -t agent-forge .
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra serve --extra gemini --extra vertex

# Agents served by default: the examples (override with a volume on /app/agents).
COPY examples ./agents

RUN useradd --create-home --uid 10001 forge && chown -R forge /app
USER forge

EXPOSE 8000
# FORGE_API_TOKEN must be set at runtime (Secret Manager on Cloud Run, .env locally).
CMD ["forge", "serve", "/app/agents", "--host", "0.0.0.0", "--port", "8000"]
