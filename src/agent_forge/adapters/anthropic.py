"""Claude adapter over the official `anthropic` SDK (Messages API).

Credentials are resolved by the SDK itself (ANTHROPIC_API_KEY, or an `ant auth login`
profile). This module never reads or stores a key.

With `vertex=True` the same Messages API runs through Vertex AI (`AnthropicVertex`):
project and region come from GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION (default
"global"), auth from Application Default Credentials. The client is created on the first
call, so building the adapter never asks for credentials.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import anthropic
from anthropic.lib import vertex as vertex_module
from anthropic.lib.vertex import AnthropicVertex
from anthropic.types import Message as SdkMessage

from agent_forge.errors import ProviderError
from agent_forge.spec.capabilities import CAPABILITIES, Capabilities
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    Part,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)

PROVIDER = "anthropic"
DEFAULT_VERTEX_REGION = "global"

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "tool_use": "tool_use",
    "refusal": "refusal",
    "pause_turn": "pause",
}

CreateFn = Callable[..., SdkMessage]


def vertex_host(region: str) -> str:
    """Host `AnthropicVertex` calls for a region (anthropic SDK 2.17, lib/vertex/_client.py)."""
    if region == "global":
        return "aiplatform.googleapis.com"
    if region in {"us", "eu"}:
        return f"aiplatform.{region}.rep.googleapis.com"
    return f"{region}-aiplatform.googleapis.com"


def _is_google_auth_error(err: Exception) -> bool:
    return type(err).__module__.startswith("google.auth")


class AnthropicAdapter:
    """Claude via the first-party API or Vertex AI. `create` is injectable for tests."""

    provider = PROVIDER

    def __init__(
        self,
        create: CreateFn | None = None,
        *,
        vertex: bool = False,
        project: str | None = None,
        region: str | None = None,
    ) -> None:
        self._create = create
        self.vertex = vertex
        self._project = project
        self._region = region

    @property
    def region(self) -> str:
        return self._region or os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_VERTEX_REGION

    @property
    def endpoint_host(self) -> str | None:
        if self.vertex:
            base = os.environ.get("ANTHROPIC_VERTEX_BASE_URL")
            return (urlparse(base).hostname or None) if base else vertex_host(self.region)
        base = os.environ.get("ANTHROPIC_BASE_URL")
        return (urlparse(base).hostname or None) if base else "api.anthropic.com"

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES[PROVIDER]

    def _create_fn(self) -> CreateFn:
        if self._create is None and self.vertex:
            self._create = self._vertex_client().messages.create
        if self._create is None:
            try:
                self._create = anthropic.Anthropic().messages.create
            except anthropic.AnthropicError as err:
                raise ProviderError(
                    PROVIDER,
                    f"cannot create client: {err} (run `ant auth login` or set ANTHROPIC_API_KEY)",
                ) from err
        return self._create

    def _vertex_client(self) -> AnthropicVertex:
        project = (
            self._project
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
        )
        if not project:
            raise ProviderError(
                PROVIDER, "vertex: set GOOGLE_CLOUD_PROJECT to your Vertex AI project"
            )
        try:
            # Builds the URL only; ADC is loaded on the first request.
            return vertex_module.AnthropicVertex(project_id=project, region=self.region)
        except (anthropic.AnthropicError, ValueError) as err:
            raise ProviderError(PROVIDER, f"vertex: cannot create client: {err}") from err

    def build_params(self, request: CompletionRequest) -> dict[str, Any]:
        """Translate a neutral request into `messages.create` keyword arguments."""
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": _system_param(request),
            "messages": [_message_param(m) for m in request.messages],
        }
        if request.tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in request.tools
            ]
        return params

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        params = self.build_params(request)
        try:
            sdk_message = self._create_fn()(**params)
        except anthropic.APIConnectionError as err:  # includes APITimeoutError
            raise ProviderError(PROVIDER, f"connection failed: {err}", retryable=True) from err
        except anthropic.RateLimitError as err:
            raise ProviderError(
                PROVIDER, "rate limited after SDK retries", status=429, retryable=True
            ) from err
        except anthropic.APIStatusError as err:
            raise ProviderError(
                PROVIDER, err.message, status=err.status_code, retryable=err.status_code >= 500
            ) from err
        except anthropic.AnthropicError as err:  # e.g. missing credentials
            raise ProviderError(PROVIDER, str(err)) from err
        except Exception as err:
            if self.vertex and _is_google_auth_error(err):
                raise ProviderError(
                    PROVIDER,
                    f"vertex: no Google credentials: {err} "
                    "(run `gcloud auth application-default login`)",
                ) from err
            raise
        return parse_response(sdk_message)


def _system_param(request: CompletionRequest) -> str | list[dict[str, Any]]:
    if request.cache_system is None:
        return request.system
    cache_control: dict[str, str] = {"type": "ephemeral"}
    if request.cache_system == "1h":
        cache_control["ttl"] = "1h"
    return [{"type": "text", "text": request.system, "cache_control": cache_control}]


def _part_param(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ToolCall):
        return {"type": "tool_use", "id": part.id, "name": part.name, "input": part.arguments}
    return {
        "type": "tool_result",
        "tool_use_id": part.call_id,
        "content": part.content,
        "is_error": part.is_error,
    }


def _message_param(message: Message) -> dict[str, Any]:
    if message.role == "assistant" and message.raw is not None and message.raw_provider == PROVIDER:
        # Replay Claude's own blocks unchanged (thinking blocks must not be edited).
        return {"role": "assistant", "content": [dict(b) for b in message.raw]}
    parts = list(message.parts)
    if message.role == "user":
        # The API wants tool results before any text in a user turn.
        parts.sort(key=lambda p: 0 if isinstance(p, ToolResult) else 1)
    return {"role": message.role, "content": [_part_param(p) for p in parts]}


def parse_response(sdk_message: SdkMessage) -> CompletionResponse:
    """Translate an SDK `Message` into the neutral response type."""
    parts: list[Part] = []
    raw: list[dict[str, Any]] = []
    for block in sdk_message.content:
        raw.append(block.to_dict())
        if block.type == "text":
            parts.append(TextPart(block.text))
        elif block.type == "tool_use":
            parts.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        # thinking and server-tool blocks stay in `raw` only.

    u = sdk_message.usage
    usage = Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_write_tokens=u.cache_creation_input_tokens or 0,
        cache_read_tokens=u.cache_read_input_tokens or 0,
    )
    raw_stop = sdk_message.stop_reason
    metadata: dict[str, Any] = {}
    if sdk_message.stop_details is not None:
        metadata["stop_details"] = sdk_message.stop_details.to_dict()
    return CompletionResponse(
        message=Message(
            role="assistant", parts=tuple(parts), raw=tuple(raw), raw_provider=PROVIDER
        ),
        usage=usage,
        stop_reason=_STOP_REASONS.get(raw_stop or "", "other"),
        provider=PROVIDER,
        model=sdk_message.model,
        raw_stop_reason=raw_stop,
        request_id=getattr(sdk_message, "_request_id", None),
        metadata=metadata,
    )
