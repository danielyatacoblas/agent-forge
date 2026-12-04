"""Gemini adapter over Vertex AI with the official `google-genai` SDK.

Auth is Application Default Credentials (`gcloud auth application-default login` or a
service account); project and location come from GOOGLE_CLOUD_PROJECT and
GOOGLE_CLOUD_LOCATION (default "global"). The client is created on the first call, so
building the adapter never touches credentials.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, cast
from urllib.parse import urlparse

import httpx2
from google.genai import errors as genai_errors
from google.genai import types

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
    Usage,
)

PROVIDER = "gemini-vertex"
DEFAULT_LOCATION = "global"

# Vertex may return function calls without an id. The adapter then makes one up with this
# prefix and never sends it back to the API (only the function name is matched).
SYNTHETIC_ID_PREFIX = "gemini-call-"

_STOP_REASONS: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "RECITATION": "refusal",
    "BLOCKLIST": "refusal",
    "PROHIBITED_CONTENT": "refusal",
    "SPII": "refusal",
    "IMAGE_SAFETY": "refusal",
    "IMAGE_PROHIBITED_CONTENT": "refusal",
}

# Same rule as `google.genai._api_client.BaseApiClient.__init__` (google-genai 3.7.0).
_MULTI_REGIONAL_LOCATIONS = frozenset({"us", "eu"})

GenerateFn = Callable[..., types.GenerateContentResponse]


def vertex_host(location: str) -> str:
    """Host the google-genai SDK calls for a Vertex location."""
    if location == "global":
        return "aiplatform.googleapis.com"
    if location in _MULTI_REGIONAL_LOCATIONS:
        return f"aiplatform.{location}.rep.googleapis.com"
    return f"{location}-aiplatform.googleapis.com"


class GeminiVertexAdapter:
    """Gemini on Vertex AI. `generate` (like `models.generate_content`) is injectable."""

    provider = PROVIDER

    def __init__(
        self,
        generate: GenerateFn | None = None,
        *,
        project: str | None = None,
        location: str | None = None,
    ) -> None:
        self._generate = generate
        self._project = project
        self._location = location

    @property
    def location(self) -> str:
        return self._location or os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION

    @property
    def endpoint_host(self) -> str | None:
        base = os.environ.get("GOOGLE_VERTEX_BASE_URL")
        if base:
            return urlparse(base).hostname or None
        return vertex_host(self.location)

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES[PROVIDER]

    def _generate_fn(self) -> GenerateFn:
        if self._generate is None:
            from google import genai

            try:
                client = genai.Client(
                    vertexai=True,
                    project=self._project or os.environ.get("GOOGLE_CLOUD_PROJECT"),
                    location=self.location,
                )
            except Exception as err:  # ValueError, google.auth DefaultCredentialsError
                raise ProviderError(
                    PROVIDER,
                    f"cannot create client: {err} (set GOOGLE_CLOUD_PROJECT and run "
                    "`gcloud auth application-default login`)",
                ) from err
            models: Any = client.models
            self._generate = cast(GenerateFn, models.generate_content)
        return self._generate

    def build_params(self, request: CompletionRequest) -> dict[str, Any]:
        """Translate a neutral request into `models.generate_content` keyword arguments."""
        config = types.GenerateContentConfig(
            system_instruction=request.system or None,
            max_output_tokens=request.max_tokens,
            # Tools are declarations only; the runtime runs them, never the SDK.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if request.tools:
            config.tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.input_schema,
                        )
                        for t in request.tools
                    ]
                )
            ]
        # `cache_system` is not mapped: Vertex caches repeated prefixes implicitly and
        # reports hits in `cached_content_token_count`. Explicit caches need `caches.create`.
        names = _tool_names(request.messages)
        return {
            "model": request.model,
            "contents": [_content(m, names) for m in request.messages],
            "config": config,
        }

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        params = self.build_params(request)
        generate = self._generate_fn()
        try:
            response = generate(**params)
        except genai_errors.APIError as err:
            code = err.code
            raise ProviderError(
                PROVIDER,
                err.message or str(err),
                status=code,
                retryable=code == 429 or code >= 500,
            ) from err
        except httpx2.TransportError as err:
            raise ProviderError(PROVIDER, f"connection failed: {err}", retryable=True) from err
        return parse_response(response, model=request.model)


def _tool_names(messages: tuple[Message, ...]) -> dict[str, str]:
    """call id -> function name, so tool results can name their function."""
    return {c.id: c.name for m in messages for c in m.tool_calls}


def _part(part: Part, names: dict[str, str]) -> types.Part:
    if isinstance(part, TextPart):
        return types.Part(text=part.text)
    real_id = None
    if isinstance(part, ToolCall):
        real_id = None if part.id.startswith(SYNTHETIC_ID_PREFIX) else part.id
        return types.Part(
            function_call=types.FunctionCall(id=real_id, name=part.name, args=part.arguments)
        )
    if not part.call_id.startswith(SYNTHETIC_ID_PREFIX):
        real_id = part.call_id
    name = names.get(part.call_id)
    if name is None:
        raise ProviderError(
            PROVIDER, f"tool result '{part.call_id}' has no matching tool call in the history"
        )
    key = "error" if part.is_error else "output"
    return types.Part(
        function_response=types.FunctionResponse(
            id=real_id, name=name, response={key: part.content}
        )
    )


def _content(message: Message, names: dict[str, str]) -> types.Content:
    if message.role == "assistant" and message.raw is not None and message.raw_provider == PROVIDER:
        # Replay Gemini's own parts unchanged: thought signatures must come back as sent.
        return types.Content(
            role="model", parts=[types.Part.model_validate(dict(p)) for p in message.raw]
        )
    role = "model" if message.role == "assistant" else "user"
    return types.Content(role=role, parts=[_part(p, names) for p in message.parts])


def parse_response(
    response: types.GenerateContentResponse, *, model: str = ""
) -> CompletionResponse:
    """Translate an SDK `GenerateContentResponse` into the neutral response type."""
    parts: list[Part] = []
    raw: list[dict[str, Any]] = []
    thoughts: list[str] = []
    metadata: dict[str, Any] = {}

    candidate = response.candidates[0] if response.candidates else None
    content = candidate.content if candidate is not None else None
    for i, p in enumerate((content.parts if content is not None else None) or []):
        raw.append(p.model_dump(mode="json", exclude_none=True))
        if p.thought:
            if p.text:
                thoughts.append(p.text)
        elif p.function_call is not None:
            fc = p.function_call
            name = fc.name or ""
            parts.append(
                ToolCall(
                    id=fc.id or f"{SYNTHETIC_ID_PREFIX}{i}-{name}",
                    name=name,
                    arguments=dict(fc.args or {}),
                )
            )
        elif p.text is not None:
            parts.append(TextPart(p.text))
    if thoughts:
        metadata["thinking"] = "".join(thoughts)

    raw_stop: str | None = None
    if candidate is not None and candidate.finish_reason is not None:
        raw_stop = candidate.finish_reason.value
        if candidate.finish_message:
            metadata["finish_message"] = candidate.finish_message
    feedback = response.prompt_feedback
    if candidate is None and feedback is not None and feedback.block_reason is not None:
        raw_stop = feedback.block_reason.value
        metadata["block_reason"] = raw_stop
        stop: StopReason = "refusal"
    elif any(isinstance(p, ToolCall) for p in parts):
        stop = "tool_use"
    else:
        stop = _STOP_REASONS.get(raw_stop or "", "other")

    return CompletionResponse(
        message=Message(
            role="assistant", parts=tuple(parts), raw=tuple(raw), raw_provider=PROVIDER
        ),
        usage=_usage(response.usage_metadata),
        stop_reason=stop,
        provider=PROVIDER,
        model=response.model_version or model,
        raw_stop_reason=raw_stop,
        request_id=response.response_id,
        metadata=metadata,
    )


def _usage(u: types.GenerateContentResponseUsageMetadata | None) -> Usage:
    """Gemini counts cached tokens inside `prompt_token_count` and bills thoughts as output.

    The neutral `input_tokens` is the uncached part only (same meaning as Claude's).
    """
    if u is None:
        return Usage()
    cached = u.cached_content_token_count or 0
    prompt = (u.prompt_token_count or 0) + (u.tool_use_prompt_token_count or 0)
    return Usage(
        input_tokens=max(prompt - cached, 0),
        output_tokens=(u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
        cache_read_tokens=cached,
    )
