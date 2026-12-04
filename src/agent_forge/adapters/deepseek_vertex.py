"""DeepSeek on Vertex AI Model-as-a-Service, through Vertex's OpenAI-compatible endpoint.

Plain `httpx` plus an Application Default Credentials token (google-auth, scope
cloud-platform). No OpenAI SDK. The hosted DeepSeek API (api.deepseek.com) is blocked by
data policy: any base URL pointing there is refused.

Chat only: tool calling stays off until the spike confirms it (see docs/spike-deepseek.md).

Environment: GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION (default "global"), and
optionally DEEPSEEK_VERTEX_BASE_URL to point at a proxy.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, cast
from urllib.parse import urlparse

import httpx

from agent_forge.errors import ProviderError
from agent_forge.spec.capabilities import BLOCKED_HOSTS, CAPABILITIES, Capabilities
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    StopReason,
    TextPart,
    ToolResult,
    Usage,
)

PROVIDER = "deepseek-vertex"
DEFAULT_LOCATION = "global"
PUBLISHER = "deepseek-ai"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}

TokenFn = Callable[[], str]


def vertex_host(location: str) -> str:
    """Vertex AI host for a location (global endpoint or a regional one)."""
    return (
        "aiplatform.googleapis.com"
        if location == "global"
        else f"{location}-aiplatform.googleapis.com"
    )


def vertex_base_url(project: str, location: str) -> str:
    """OpenAI-compatible base URL of Vertex MaaS (chat completions live under it)."""
    return (
        f"https://{vertex_host(location)}/v1/projects/{project}"
        f"/locations/{location}/endpoints/openapi"
    )


def check_base_url(url: str) -> str:
    """Refuse the hosted DeepSeek API. Returns the URL without a trailing slash."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        raise ProviderError(PROVIDER, f"invalid base URL '{url}'")
    if host in BLOCKED_HOSTS or any(host.endswith("." + b) for b in BLOCKED_HOSTS):
        raise ProviderError(
            PROVIDER,
            f"base URL host '{host}' is blocked by data policy "
            "(hosted DeepSeek API; use Vertex MaaS or ollama)",
        )
    return url.rstrip("/")


def adc_token() -> str:
    """Mint an access token from Application Default Credentials (needs google-auth)."""
    try:
        import google.auth
        import google.auth.exceptions
        from google.auth.transport.requests import Request
    except ImportError as err:  # pragma: no cover - depends on installed extras
        raise ProviderError(
            PROVIDER, "google-auth is not installed (run `uv sync --extra vertex`)"
        ) from err
    try:
        default = cast(Callable[..., Any], google.auth.default)  # pyright: ignore[reportUnknownMemberType]
        found = default(scopes=[CLOUD_PLATFORM_SCOPE])
        credentials: Any = found[0]
        credentials.refresh(Request())
    except google.auth.exceptions.GoogleAuthError as err:
        raise ProviderError(
            PROVIDER,
            f"no Google credentials: {err} (run `gcloud auth application-default login`)",
        ) from err
    token: Any = credentials.token
    if not isinstance(token, str) or not token:
        raise ProviderError(PROVIDER, "Google credentials returned no access token")
    return token


class DeepSeekVertexAdapter:
    """DeepSeek MaaS on Vertex. `client` and `token` are injectable for tests."""

    provider = PROVIDER

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        token: TokenFn | None = None,
        project: str | None = None,
        location: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._client = client
        self._token = token
        self._project = project
        self._location = location
        self._timeout = timeout
        explicit = base_url or os.environ.get("DEEPSEEK_VERTEX_BASE_URL")
        # Checked at construction so a blocked host fails before any prompt is built.
        self._base_url = check_base_url(explicit) if explicit else None

    @property
    def location(self) -> str:
        return self._location or os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION

    def base_url(self) -> str:
        if self._base_url is not None:
            return self._base_url
        project = self._project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ProviderError(PROVIDER, "set GOOGLE_CLOUD_PROJECT to your Vertex AI project")
        return vertex_base_url(project, self.location)

    @property
    def endpoint_host(self) -> str | None:
        if self._base_url is not None:
            return urlparse(self._base_url).hostname or None
        return vertex_host(self.location)

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES[PROVIDER]

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        """Translate a neutral request into an OpenAI-style chat completions body."""
        if request.tools:
            raise ProviderError(
                PROVIDER, "tool calling is not enabled for deepseek-vertex (pending the spike)"
            )
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.extend(_message(m) for m in request.messages)
        model = request.model if "/" in request.model else f"{PUBLISHER}/{request.model}"
        return {
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        body = self.build_body(request)
        url = f"{self.base_url()}/chat/completions"
        token = (self._token or adc_token)()
        try:
            resp = self._http().post(url, json=body, headers={"Authorization": f"Bearer {token}"})
        except httpx.TransportError as err:
            raise ProviderError(PROVIDER, f"connection failed: {err}", retryable=True) from err
        if resp.status_code >= 400:
            raise ProviderError(
                PROVIDER,
                _error_text(resp),
                status=resp.status_code,
                retryable=resp.status_code == 429 or resp.status_code >= 500,
            )
        try:
            data: dict[str, Any] = resp.json()
        except ValueError as err:
            raise ProviderError(PROVIDER, f"invalid JSON response: {err}") from err
        return parse_response(data, model=request.model)


def _error_text(resp: httpx.Response) -> str:
    try:
        data: Any = resp.json()
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    # Vertex wraps errors as [{"error": {...}}] or {"error": {...}}.
    if isinstance(data, list) and data:
        data = cast(list[Any], data)[0]
    if isinstance(data, dict):
        err: Any = cast(dict[str, Any], data).get("error")
        if isinstance(err, dict) and "message" in err:
            return str(cast(dict[str, Any], err)["message"])
        if err is not None:
            return f"{err}"
    return resp.text


def _message(message: Message) -> dict[str, Any]:
    if any(isinstance(p, ToolResult) for p in message.parts) or message.tool_calls:
        raise ProviderError(PROVIDER, "tool calls and results are not supported (chat only)")
    return {"role": message.role, "content": message.text}


def parse_response(data: dict[str, Any], *, model: str = "") -> CompletionResponse:
    """Translate an OpenAI-style chat completion into the neutral response type."""
    choices: list[dict[str, Any]] = data.get("choices") or []
    if not choices:
        raise ProviderError(PROVIDER, "response has no choices")
    choice = choices[0]
    msg: dict[str, Any] = choice.get("message") or {}
    text = str(msg.get("content") or "")
    metadata: dict[str, Any] = {}
    reasoning = msg.get("reasoning_content")
    if reasoning:
        metadata["thinking"] = str(reasoning)

    u: dict[str, Any] = data.get("usage") or {}
    details: dict[str, Any] = u.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
    prompt = int(u.get("prompt_tokens") or 0)
    raw_stop: str | None = choice.get("finish_reason")
    return CompletionResponse(
        message=Message(role="assistant", parts=(TextPart(text),) if text else ()),
        usage=Usage(
            input_tokens=max(prompt - cached, 0),
            output_tokens=int(u.get("completion_tokens") or 0),
            cache_read_tokens=cached,
        ),
        stop_reason=_STOP_REASONS.get(raw_stop or "", "other"),
        provider=PROVIDER,
        model=str(data.get("model") or model),
        raw_stop_reason=raw_stop,
        request_id=data.get("id"),
        metadata=metadata,
    )
